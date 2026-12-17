"""Recognize arbitrary prepared or user-provided handwriting line images."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.transforms.functional import pil_to_tensor

from .autoencoder import LineAutoencoder, load_dae
from .crnn import CRNN
from .cyrillic_data import TextCodec
from .decoding import ctc_greedy_decode
from .line_checkpoints import load_crnn
from .line_runs import run_device
from .prepare_cyrillic import STRIDE, resize_line
from .restoration_examples import line_image
from .validate_cyrillic import on_white_background

Polarity = Literal["auto", "dark-on-light", "light-on-dark"]
DEFAULT_MAX_PIXELS = 20_000_000
DEFAULT_MAX_WIDTH = 2048


def _oriented_grayscale(image: Image.Image, max_pixels: int) -> Image.Image:
    if (
        image.width < 1 or image.height < 1 or max_pixels < 1
        or image.width * image.height > max_pixels
    ):
        raise ValueError(f"Invalid image dimensions or image exceeds {max_pixels} pixels")
    return on_white_background(ImageOps.exif_transpose(image)).convert("L")


def open_grayscale(
    image: Image.Image | Path | str,
    *,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    polarity: Polarity = "auto",
) -> Image.Image:
    """Apply EXIF orientation, composite on white and return dark ink on light."""
    if polarity not in ("auto", "dark-on-light", "light-on-dark"):
        raise ValueError(f"Unknown image polarity: {polarity}")
    if isinstance(image, Image.Image):
        gray = _oriented_grayscale(image, max_pixels)
    else:
        try:
            with Image.open(image) as source:
                if source.format not in ("PNG", "JPEG"):
                    raise ValueError(f"Expected a PNG or JPEG image: {image}")
                gray = _oriented_grayscale(source, max_pixels)
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot read image {image}: {exc}") from exc
    if polarity == "auto":
        values = np.asarray(gray)
        border = np.concatenate((values[0], values[-1], values[:, 0], values[:, -1]))
        if np.median(border) < 64 and np.mean(values < 96) > 0.65:
            polarity = "light-on-dark"
    return ImageOps.invert(gray) if polarity == "light-on-dark" else gray


@dataclass(frozen=True)
class LinePrediction:
    """Plain text and actual model input geometry for one line."""

    text: str
    width: int
    input_length: int
    restored: Image.Image | None = None


class LineRecognizer:
    """Keep the same models and alphabet loaded for all images of a request."""

    def __init__(
        self, model: CRNN, codec: TextCodec, device: torch.device,
        dae: LineAutoencoder | None = None, *,
        max_width: int = DEFAULT_MAX_WIDTH,
    ) -> None:
        if max_width < STRIDE:
            raise ValueError("max_width must admit at least one CRNN step")
        self.model = model.to(device).eval()
        self.codec = codec
        self.device = device
        self.dae = dae.to(device).eval() if dae is not None else None
        self.max_width = max_width

    @classmethod
    def from_checkpoints(
        cls, checkpoint: Path, *,
        dae_checkpoint: Path | None = None, device: str = "auto",
        max_width: int = DEFAULT_MAX_WIDTH,
    ) -> "LineRecognizer":
        """Load one recognizer and an optional restoration model."""
        target = run_device(device)
        model, codec, _ = load_crnn(checkpoint, target)
        dae = load_dae(dae_checkpoint, target)[0] if dae_checkpoint is not None else None
        return cls(model, codec, target, dae, max_width=max_width)

    def recognize(
        self, image: Image.Image | Path | str, *,
        max_pixels: int = DEFAULT_MAX_PIXELS, polarity: Polarity = "auto",
    ) -> LinePrediction:
        """Read user data and recognize it without annotations or injected defects."""
        gray = open_grayscale(image, max_pixels=max_pixels, polarity=polarity)
        return self.predict_crop(gray)

    @torch.inference_mode()
    def predict_crop(self, gray: Image.Image) -> LinePrediction:
        """Recognize one already oriented grayscale crop in the original order."""
        low, high = gray.getextrema()
        if high - low < 8:
            raise ValueError("Line is blank or has insufficient contrast")
        prepared = resize_line(gray, self.max_width)
        width = prepared.width
        if width < STRIDE:
            raise ValueError("Prepared line is too narrow for CRNN")
        images = pil_to_tensor(prepared).unsqueeze(0).to(self.device, torch.float32).div_(255)
        widths = torch.tensor([width], dtype=torch.long)
        lengths = self.model.output_lengths(widths)
        restored = None
        if self.dae is not None:
            images = self.dae(images, widths)
            restored = line_image(images[0])
        texts = ctc_greedy_decode(self.model(images, lengths), lengths, self.codec)
        return LinePrediction(texts[0], width, int(lengths[0]), restored)
