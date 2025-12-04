from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from diffusers import DiffusionPipeline


@dataclass
class Wan22Components:
    unet: torch.nn.Module
    vae: torch.nn.Module
    text_encoder: torch.nn.Module
    tokenizer: object
    vae_scale_factor: float
    scheduler: object


class Wan22Adapter:
    """
    Thin wrapper around a Wan2.2 DiffusionPipeline.
    If your Wan2.2 checkpoint uses a custom pipeline or tokenizer layout, adjust the
    loader/encoder methods here.
    """

    def __init__(
        self,
        model_id_or_path: str,
        revision: Optional[str] = None,
        torch_dtype=torch.float16,
    ):
        self.pipe = DiffusionPipeline.from_pretrained(
            model_id_or_path,
            revision=revision,
            torch_dtype=torch_dtype,
        )
        self.pipe.set_progress_bar_config(disable=True)

    def to(self, device: torch.device, dtype: torch.dtype):
        self.pipe.to(device=device, dtype=dtype)
        return self

    @property
    def components(self) -> Wan22Components:
        vae_scale = getattr(self.pipe.vae, "scaling_factor", 0.18215)
        return Wan22Components(
            unet=self.pipe.unet,
            vae=self.pipe.vae,
            text_encoder=self.pipe.text_encoder,
            tokenizer=getattr(self.pipe, "tokenizer", None),
            vae_scale_factor=vae_scale,
            scheduler=getattr(self.pipe, "scheduler", None),
        )

    def encode_prompt(
        self,
        prompts: List[str],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.components.tokenizer is None or self.components.text_encoder is None:
            raise ValueError(
                "Tokenizer or text encoder missing. Please adjust Wan22Adapter for your model."
            )

        tokenizer = self.components.tokenizer
        text_encoder = self.components.text_encoder

        tokens = tokenizer(
            prompts,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(device)
        attention_mask = tokens.attention_mask.to(device)
        with torch.no_grad():
            enc_out = text_encoder(input_ids, attention_mask=attention_mask)
        # Handle encoders that return tuples vs. BaseModelOutput
        hidden_states = enc_out[0] if isinstance(enc_out, (tuple, list)) else enc_out.last_hidden_state
        return hidden_states.to(dtype=dtype)

    def encode_video_latents(
        self,
        videos: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        videos: (B, T, C, H, W) in [-1, 1]
        returns latents shaped for a 3D UNet: (B, C, T, H', W')
        """
        vae = self.components.vae
        vae_scale = self.components.vae_scale_factor
        videos = videos.to(device=device, dtype=dtype)
        b, t, c, h, w = videos.shape
        flat = videos.reshape(b * t, c, h, w)
        with torch.no_grad():
            latents = vae.encode(flat).latent_dist.sample() * vae_scale
        c_latent, h_latent, w_latent = latents.shape[1:]
        latents = latents.view(b, t, c_latent, h_latent, w_latent)
        latents = latents.permute(0, 2, 1, 3, 4).contiguous()
        return latents

    def encode_image_latents(
        self,
        images: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        images: (B, C, H, W) in [-1, 1]
        returns latents: (B, C, H', W')
        """
        vae = self.components.vae
        vae_scale = self.components.vae_scale_factor
        images = images.to(device=device, dtype=dtype)
        with torch.no_grad():
            latents = vae.encode(images).latent_dist.sample() * vae_scale
        return latents
