#!/usr/bin/env python
import argparse
import inspect
from copy import deepcopy
from pathlib import Path
from typing import Iterable, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import OmegaConf

from ode_solver import DDIMSolver
from utils.common_utils import (
    append_dims,
    get_predicted_noise,
    get_predicted_original_sample,
    guidance_scale_embedding,
    scalings_for_boundary_conditions,
)
from utils.lora import save_lora_weight
from utils.lora_handler import LoraHandler
from wan2_consistency.data.local_video_dataset import LocalVideoDataset
from wan2_consistency.modeling.wan22_adapter import Wan22Adapter


def parse_args():
    parser = argparse.ArgumentParser(description="Consistency distillation for Wan2.2 (dual LoRA experts).")
    parser.add_argument(
        "--config",
        type=str,
        default="wan2_consistency/config/lcd_wan22.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Override base model id/path for Wan2.2.",
    )
    parser.add_argument(
        "--train_csv",
        type=str,
        default=None,
        help="Override training CSV.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional model revision.",
    )
    return parser.parse_args()


def load_config(args) -> OmegaConf:
    cfg = OmegaConf.load(args.config)
    if args.base_model is not None:
        cfg.base_model = args.base_model
    if args.train_csv is not None:
        cfg.train_csv = args.train_csv
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.revision is not None:
        cfg.revision = args.revision
    return cfg


def _flatten_params(param_groups: Iterable[Iterable[torch.nn.Parameter]]) -> List[torch.nn.Parameter]:
    params = []
    for group in param_groups:
        params.extend(list(group))
    return params


def _maybe_add_timestep_cond(backbone, kwargs, embedding):
    # Some DiT/UNet variants accept guidance-scale embeddings via `timestep_cond`
    if "timestep_cond" in inspect.signature(backbone.forward).parameters:
        kwargs["timestep_cond"] = embedding
    return kwargs


def _maybe_add_conditioning(backbone, kwargs, cond_latents):
    """
    Route conditioning latents to the argument name expected by the backbone.
    Extend this if your Wan2.2 variant uses a different kwarg.
    """
    if cond_latents is None:
        return kwargs
    params = inspect.signature(backbone.forward).parameters
    if "image_latents" in params:
        kwargs["image_latents"] = cond_latents
    elif "conditioning_frames" in params:
        kwargs["conditioning_frames"] = cond_latents
    elif "cond_image" in params:
        kwargs["cond_image"] = cond_latents
    return kwargs


def sample_ddim_timesteps(ddim_timesteps: torch.Tensor, low: int, high: int, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Samples indices and corresponding timesteps within an inclusive range from the solver's DDIM timesteps.
    Returns (indices, timesteps).
    """
    mask = (ddim_timesteps >= low) & (ddim_timesteps <= high)
    valid = ddim_timesteps[mask]
    if len(valid) == 0:
        raise ValueError(f"No timesteps within range [{low}, {high}] for DDIM schedule.")
    idx = torch.randint(0, len(valid), (batch_size,), device=ddim_timesteps.device)
    timesteps = valid[idx]
    # Map sampled timesteps back to their indices in the full ddim_timesteps tensor
    # (needed by DDIMSolver.ddim_step)
    index_lookup = {int(t.item()): i for i, t in enumerate(ddim_timesteps.tolist())}
    indices = torch.tensor([index_lookup[int(t.item())] for t in timesteps.tolist()], device=ddim_timesteps.device, dtype=torch.long)
    return indices, timesteps


def run_lcd_loss(
    student_backbone,
    teacher_backbone,
    latents,
    noise,
    prompt_embeds,
    cond_latents,
    solver,
    noise_scheduler,
    alpha_schedule,
    sigma_schedule,
    timestep_scaling_factor: float,
    distill_topk: int,
    w_min: float,
    w_max: float,
    noise_range: Tuple[int, int],
    time_cond_dim: int = 256,
):
    """
    Classic LCD step: match a student DiT/UNet prediction to a teacher-guided DDIM target at a lower timestep.
    """
    bsz = latents.shape[0]
    device = latents.device
    dtype = latents.dtype

    # 1) Sample DDIM timesteps within the specified range
    indices, start_timesteps = sample_ddim_timesteps(
        solver.ddim_timesteps.to(device),
        low=noise_range[0],
        high=noise_range[1],
        batch_size=bsz,
    )
    timesteps = start_timesteps - distill_topk
    timesteps = torch.clamp(timesteps, min=0)

    # 2) Prepare scalings
    c_skip_start, c_out_start = scalings_for_boundary_conditions(
        start_timesteps, timestep_scaling=timestep_scaling_factor
    )
    c_skip_start, c_out_start = [
        append_dims(x.to(device=device, dtype=dtype), latents.ndim) for x in [c_skip_start, c_out_start]
    ]
    c_skip, c_out = scalings_for_boundary_conditions(timesteps, timestep_scaling=timestep_scaling_factor)
    c_skip, c_out = [append_dims(x.to(device=device, dtype=dtype), latents.ndim) for x in [c_skip, c_out]]

    # 3) Add noise
    noisy_model_input = noise_scheduler.add_noise(latents, noise, start_timesteps)

    # 4) Guidance sampling and embeddings
    w = (w_max - w_min) * torch.rand((bsz,), device=device) + w_min
    w_embedding = guidance_scale_embedding(w, embedding_dim=time_cond_dim, dtype=dtype).to(device=device, dtype=dtype)

    # 5) Student prediction at start timestep
    student_kwargs = {"encoder_hidden_states": prompt_embeds}
    student_kwargs = _maybe_add_conditioning(student_backbone, student_kwargs, cond_latents)
    student_kwargs = _maybe_add_timestep_cond(student_backbone, student_kwargs, w_embedding)
    student_noise_pred = student_backbone(noisy_model_input, start_timesteps, **student_kwargs)
    student_pred_x0 = get_predicted_original_sample(
        student_noise_pred, start_timesteps, noisy_model_input, noise_scheduler.config.prediction_type, alpha_schedule, sigma_schedule
    )
    student_pred = c_skip_start * noisy_model_input + c_out_start * student_pred_x0

    # 6) Teacher CFG-free prediction to produce x_prev
    with torch.no_grad():
        teacher_kwargs = {"encoder_hidden_states": prompt_embeds.to(device=device, dtype=dtype)}
        teacher_kwargs = _maybe_add_conditioning(teacher_backbone, teacher_kwargs, cond_latents)
        teacher_noise_pred = teacher_backbone(noisy_model_input.to(dtype), start_timesteps, **teacher_kwargs)
        teacher_pred_x0 = get_predicted_original_sample(
            teacher_noise_pred, start_timesteps, noisy_model_input, noise_scheduler.config.prediction_type, alpha_schedule, sigma_schedule
        )
        teacher_pred_noise = get_predicted_noise(
            teacher_noise_pred, start_timesteps, noisy_model_input, noise_scheduler.config.prediction_type, alpha_schedule, sigma_schedule
        )
        x_prev = solver.ddim_step(teacher_pred_x0, teacher_pred_noise, indices)

    # 7) Student target prediction at t_{n}
    with torch.no_grad():
        target_kwargs = {"encoder_hidden_states": prompt_embeds}
        target_kwargs = _maybe_add_conditioning(student_backbone, target_kwargs, cond_latents)
        target_kwargs = _maybe_add_timestep_cond(student_backbone, target_kwargs, w_embedding)
        target_noise_pred = student_backbone(x_prev.to(dtype), timesteps, **target_kwargs)
        target_pred_x0 = get_predicted_original_sample(
            target_noise_pred, timesteps, x_prev, noise_scheduler.config.prediction_type, alpha_schedule, sigma_schedule
        )
        target = c_skip * x_prev + c_out * target_pred_x0

    loss = F.mse_loss(student_pred.float(), target.float(), reduction="mean")
    return loss


def set_lora_scale(model: torch.nn.Module, scale: float):
    from utils.lora import LoraInjectedConv2d, LoraInjectedConv3d, LoraInjectedLinear

    for module in model.modules():
        if isinstance(module, (LoraInjectedConv2d, LoraInjectedConv3d, LoraInjectedLinear)):
            module.scale = scale


def main():
    args = parse_args()
    cfg = load_config(args)

    accelerator = Accelerator(mixed_precision=cfg.mixed_precision, gradient_accumulation_steps=cfg.gradient_accumulation_steps)
    set_seed(int(cfg.seed))

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Model + components
    dtype_map = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    weight_dtype = dtype_map.get(cfg.mixed_precision, torch.float32)

    # Load Wan2.2 pipeline and extract its DiT backbone + scheduler components
    adapter = Wan22Adapter(cfg.base_model, revision=cfg.get("revision", None), torch_dtype=weight_dtype).to(accelerator.device, weight_dtype)
    components = adapter.components
    if components.scheduler is None:
        raise ValueError("Wan2.2 pipeline did not expose a scheduler; please add one or adjust the adapter.")
    noise_scheduler = deepcopy(components.scheduler)
    if hasattr(noise_scheduler, "set_format"):
        noise_scheduler.set_format("pt")
    # Ensure prediction type and train timesteps align with config
    pred_type = cfg.get("prediction_type", getattr(noise_scheduler.config, "prediction_type", "epsilon"))
    noise_scheduler.config.prediction_type = pred_type
    if hasattr(noise_scheduler.config, "num_train_timesteps"):
        noise_scheduler.config.num_train_timesteps = int(cfg.num_train_timesteps)

    # Teacher (frozen backbone) and two student backbones (each with its own LoRA head)
    teacher_backbone = deepcopy(components.unet).to(accelerator.device, dtype=weight_dtype)
    teacher_backbone.eval()

    student_high = deepcopy(components.unet)
    student_low = deepcopy(components.unet)

    # Inject trainable LoRAs into both student backbones; config `unet_replace_modules`
    # should list the DiT block class names to target.
    lora_handler = LoraHandler(
        version="cloneofsimo",
        use_unet_lora=True,
        unet_replace_modules=list(cfg.unet_replace_modules),
    )
    high_lora_params, _ = lora_handler.add_lora_to_model(
        True,
        student_high,
        lora_handler.unet_replace_modules,
        dropout=float(cfg.lora_dropout),
        r=int(cfg.lora_rank),
    )
    low_lora_params, _ = lora_handler.add_lora_to_model(
        True,
        student_low,
        lora_handler.unet_replace_modules,
        dropout=float(cfg.lora_dropout),
        r=int(cfg.lora_rank),
    )

    lora_scale = float(cfg.lora_alpha) / float(cfg.lora_rank) if float(cfg.lora_rank) > 0 else 1.0
    set_lora_scale(student_high, lora_scale)
    set_lora_scale(student_low, lora_scale)

    # Optimizer
    optimizer = torch.optim.AdamW(
        [
            {"params": _flatten_params(high_lora_params), "lr": float(cfg.learning_rate), "name": "lora_high"},
            {"params": _flatten_params(low_lora_params), "lr": float(cfg.learning_rate), "name": "lora_low"},
        ],
        lr=float(cfg.learning_rate),
        betas=(float(cfg.adam_beta1), float(cfg.adam_beta2)),
        weight_decay=float(cfg.adam_weight_decay),
        eps=float(cfg.adam_epsilon),
    )

    # Data
    dataset = LocalVideoDataset(
        csv_path=cfg.train_csv,
        sample_fps=int(cfg.sample_fps),
        sample_frames=int(cfg.sample_frames),
        sample_size=cfg.sample_size,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(cfg.train_batch_size),
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    # Prepare for distributed/AMP
    student_high, student_low, optimizer, dataloader = accelerator.prepare(
        student_high, student_low, optimizer, dataloader
    )

    teacher_backbone.to(accelerator.device, dtype=weight_dtype)
    teacher_backbone.requires_grad_(False)
    student_high.train()
    student_low.train()

    # Scheduler / solver utilities
    alphas = noise_scheduler.alphas_cumprod.to(accelerator.device)
    sigmas = (1 - alphas).sqrt()
    # DDIM solver runs the teacher trajectory used to form LCD targets
    solver = DDIMSolver(
        alphas.cpu().numpy(),
        timesteps=noise_scheduler.config.num_train_timesteps,
        ddim_timesteps=int(cfg.num_ddim_timesteps),
        ddim_eta=0.0,
        use_scale=False,
    ).to(accelerator.device, dtype=weight_dtype)

    global_step = 0
    for step, batch in enumerate(dataloader):
        with accelerator.accumulate(student_high), accelerator.accumulate(student_low):
            pixel_values = batch["pixel_values"]  # (B, T, C, H, W)
            prompts = batch["prompt"]
            cond_images = batch["cond_image"]     # (B, C, H, W)

            # Encode text/video/image into latent space expected by the DiT backbone
            prompt_embeds = adapter.encode_prompt(prompts, accelerator.device, weight_dtype)
            latents = adapter.encode_video_latents(pixel_values, accelerator.device, weight_dtype)
            cond_latents = adapter.encode_image_latents(cond_images, accelerator.device, weight_dtype)
            noise = torch.randn_like(latents)

            loss_high = run_lcd_loss(
                student_high,
                teacher_backbone,
                latents,
                noise,
                prompt_embeds,
                cond_latents,
                solver,
                noise_scheduler,
                alphas,
                sigmas,
                timestep_scaling_factor=float(cfg.timestep_scaling_factor),
                distill_topk=int(cfg.distill_topk),
                w_min=float(cfg.w_min),
                w_max=float(cfg.w_max),
                noise_range=tuple(cfg.high_noise_range),
                time_cond_dim=256,
            )

            loss_low = run_lcd_loss(
                student_low,
                teacher_backbone,
                latents,
                noise,
                prompt_embeds,
                cond_latents,
                solver,
                noise_scheduler,
                alphas,
                sigmas,
                timestep_scaling_factor=float(cfg.timestep_scaling_factor),
                distill_topk=int(cfg.distill_topk),
                w_min=float(cfg.w_min),
                w_max=float(cfg.w_max),
                noise_range=tuple(cfg.low_noise_range),
                time_cond_dim=256,
            )

            loss = loss_high + loss_low
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if accelerator.is_main_process and global_step % int(cfg.log_every) == 0:
            accelerator.print(
                f"[step {global_step}] loss={loss.item():.4f} high={loss_high.item():.4f} low={loss_low.item():.4f}"
            )

        global_step += 1
        if accelerator.is_main_process and global_step % int(cfg.checkpoint_every) == 0:
            high_path = output_dir / f"lora_high_noise_step{global_step}.pt"
            low_path = output_dir / f"lora_low_noise_step{global_step}.pt"
            save_lora_weight(
                accelerator.unwrap_model(student_high),
                path=str(high_path),
                target_replace_module=list(cfg.unet_replace_modules),
            )
            save_lora_weight(
                accelerator.unwrap_model(student_low),
                path=str(low_path),
                target_replace_module=list(cfg.unet_replace_modules),
            )
            accelerator.print(f"Saved LoRAs to {high_path} and {low_path}")

        if global_step >= int(cfg.max_train_steps):
            break

    if accelerator.is_main_process:
        final_high = output_dir / "lora_high_noise.pt"
        final_low = output_dir / "lora_low_noise.pt"
        save_lora_weight(
            accelerator.unwrap_model(student_high),
            path=str(final_high),
            target_replace_module=list(cfg.unet_replace_modules),
        )
        save_lora_weight(
            accelerator.unwrap_model(student_low),
            path=str(final_low),
            target_replace_module=list(cfg.unet_replace_modules),
        )
        accelerator.print(f"Final LoRAs saved: {final_high}, {final_low}")


if __name__ == "__main__":
    main()
