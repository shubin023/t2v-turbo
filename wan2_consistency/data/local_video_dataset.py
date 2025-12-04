import pandas as pd
import torch
import torchvision
from torch.utils.data import Dataset
import torch.nn.functional as F

from utils.common_utils import read_video_to_tensor


class LocalVideoDataset(Dataset):
    """
    Minimal CSV-driven video dataset for local training.

    CSV columns:
      - video_path: absolute or relative path to an .mp4 (or decord-supported) file
      - prompt: text prompt for the clip
      - image_path: optional path to a conditioning image. If missing, the first sampled frame is used.
    """

    def __init__(
        self,
        csv_path: str,
        sample_fps: int = 8,
        sample_frames: int = 16,
        sample_size=(320, 512),
    ):
        self.df = pd.read_csv(csv_path)
        if "video_path" not in self.df or "prompt" not in self.df:
            raise ValueError("CSV must contain 'video_path' and 'prompt' columns.")
        self.sample_fps = sample_fps
        self.sample_frames = sample_frames
        if isinstance(sample_size, int):
            sample_size = (sample_size, sample_size)
        self.sample_size = sample_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_path = row["video_path"]
        prompt = row["prompt"]

        pixel_values = read_video_to_tensor(
            video_path,
            self.sample_fps,
            self.sample_frames,
            uniform_sampling=False,
        )

        # Resize all frames jointly using trilinear interpolate (treat frames as depth)
        pixel_values = pixel_values.unsqueeze(0).permute(0, 2, 1, 3, 4)  # 1, C, T, H, W
        pixel_values = F.interpolate(
            pixel_values,
            size=(self.sample_frames, self.sample_size[0], self.sample_size[1]),
            mode="trilinear",
            align_corners=False,
        )
        pixel_values = pixel_values.squeeze(0).permute(1, 0, 2, 3)  # T, C, H, W

        # Normalize to [-1, 1]
        pixel_values = pixel_values * 2.0 - 1.0

        # Conditioning image: use provided image_path if available, else first frame
        if "image_path" in row and isinstance(row["image_path"], str) and row["image_path"]:
            image_path = row["image_path"]
            try:
                img = torch.clamp(
                    torch.as_tensor(
                        F.interpolate(
                            torchvision.io.read_image(image_path).unsqueeze(0).float() / 255.0,
                            size=self.sample_size,
                            mode="bilinear",
                            align_corners=False,
                        )
                    ),
                    0.0,
                    1.0,
                ).squeeze(0)
                cond_image = img * 2.0 - 1.0
            except Exception:
                cond_image = pixel_values[0]
        else:
            cond_image = pixel_values[0]

        return {
            "pixel_values": pixel_values,  # (T, C, H, W) in [-1, 1]
            "prompt": prompt,
            "cond_image": cond_image,      # (C, H, W) in [-1, 1]
        }
