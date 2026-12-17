"""Convolutional restoration of variable-width handwriting tensors."""

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cyrillic_data import valid_pixel_mask
from .line_runs import read_checkpoint
from .prepare_cyrillic import HEIGHT

DAE_ARCHITECTURE = "line_dae"


class LineAutoencoder(nn.Module):
    """Encode down to H/4 × W/4 and decode to the original grayscale geometry."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 8, 3, padding=1), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(8, 24, 3, padding=1), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, images: Tensor, widths: Tensor) -> Tensor:
        """Return aligned restored lines with exterior padding forced to white."""
        if (
            images.ndim != 4 or images.shape[1:3] != (1, HEIGHT)
            or images.size(0) < 1 or images.size(-1) < 1
            or widths.shape != (images.size(0),)
            or widths.dtype not in (torch.int32, torch.int64)
            or (widths < 1).any() or (widths > images.size(-1)).any()
        ):
            raise ValueError("Expected images [B,1,32,W] and B valid integer widths")
        mask = valid_pixel_mask(images, widths)
        width = images.size(-1)
        padded = F.pad(images.masked_fill(~mask, 1), (0, -width % 4), value=1)
        restored = self.decoder(self.encoder(padded))[..., :width]
        return restored.masked_fill(~mask, 1)


def squared_error_sums(
    predictions: Tensor, targets: Tensor, widths: Tensor
) -> tuple[Tensor, Tensor]:
    """Return per-line sums of squared errors and valid pixel counts."""
    if predictions.shape != targets.shape:
        raise ValueError("Prediction and target geometry differ")
    mask = valid_pixel_mask(targets, widths)
    errors = predictions.masked_fill(~mask, 0) - targets.masked_fill(~mask, 0)
    return errors.square().sum(dim=(1, 2, 3)), widths * targets.size(2)


def load_dae(path: Path, device: torch.device) -> tuple[LineAutoencoder, dict]:
    """Load an eval-mode DAE, validating its line height and tensor contract."""
    payload = read_checkpoint(path, DAE_ARCHITECTURE)
    if payload.get("height") != HEIGHT or payload.get("white") != 1.0:
        raise ValueError("Incompatible DAE input geometry or polarity")
    model = LineAutoencoder()
    model.load_state_dict(payload["weights"])
    return model.to(device).eval(), payload
