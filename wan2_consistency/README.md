# Wan2.2 Consistency Distillation

Lightweight project scaffold for training classic consistency-distilled LoRA experts on **Wan2.2** without motion guidance or reward models. The goal is to produce two LoRAs from a single Wan2.2 base checkpoint:
- **High-noise expert**: distills the teacher at the upper timesteps.
- **Low-noise expert**: distills the teacher at the lower timesteps.

## Layout
- `train_lcd_wan22.py`: entrypoint for distillation.
- `config/lcd_wan22.yaml`: editable defaults (paths, noise ranges, LoRA ranks, etc.).
- `data/local_video_dataset.py`: simple local CSV-driven video + conditioning image loader (no S3 deps).
- `modeling/wan22_adapter.py`: helper to load Wan2.2 via `DiffusionPipeline` and to encode prompts/videos.

## Quickstart (skeleton)
```
pip install -r requirements.txt  # make sure diffusers/accelerate/decord/omegaconf/torch are installed

python wan2_consistency/train_lcd_wan22.py \
  --config wan2_consistency/config/lcd_wan22.yaml \
  --base_model Wan-2.2/YourModelIdOrPath \
  --train_csv /path/to/train.csv \
  --output_dir /path/to/output
```

`train.csv` format (minimal):
```
video_path,prompt,image_path
/abs/path/to/video.mp4,"An astronaut riding a horse","/abs/path/to/cond_image.png"
```
`image_path` is optional; if omitted, the first sampled frame from the video is used as the conditioning image.

## Notes
- The current scaffold focuses purely on classic consistency distillation; motion guidance, reward models, and multi-reward mixing are intentionally absent.
- Wan2.2 specifics can vary. If the tokenizer/text encoder or VAE layout differs from a standard Diffusers video pipeline, adjust `Wan22Adapter.encode_prompt`, `encode_video_latents`, and `encode_image_latents` accordingly.
- Two separate LoRA checkpoints are written: `lora_high_noise.pt` and `lora_low_noise.pt`.
