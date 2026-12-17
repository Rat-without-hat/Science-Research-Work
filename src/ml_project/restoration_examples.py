"""Save aligned restoration examples directly from the evaluated tensors."""

from pathlib import Path

import torch
from PIL import Image
from torch import Tensor

from .utils import write_json


def line_image(line: Tensor) -> Image.Image:
    """Convert a unit-range single-channel tensor to a display image."""
    pixels = (line.detach().cpu().squeeze(0) * 255).round().clamp(0, 255)
    return Image.fromarray(pixels.to(torch.uint8).numpy())


def save_example(root: Path, images: tuple[Tensor, Tensor, Tensor], info: dict) -> None:
    """Write original, degraded and restored images with aligned metadata."""
    root.mkdir(parents=True, exist_ok=False)
    for name, line in zip(("original", "degraded", "restored"), images, strict=True):
        line_image(line).save(root / f"{name}.png")
    write_json(root / "example.json", info)
