"""Shared glyph preprocessing and labeled datasets."""

import hashlib
import unicodedata
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import to_tensor

from .config import ALPHABET, IMAGE_SIZE, SPLITS, Config


def prepare_image(image: Image.Image) -> Image.Image:
    """Center handwritten ink of either polarity on a square canvas."""
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    white = Image.new("RGB", image.size, "white")
    white.paste(rgba, mask=rgba.getchannel("A"))
    gray = white.convert("L")
    low, high = gray.getextrema()
    if high - low < 16:
        raise ValueError("Empty or low-contrast character image")
    # The border is usually paper, even for thick strokes.
    pixels = np.asarray(gray)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    ink = ImageOps.invert(gray) if np.median(border) > (low + high) / 2 else gray
    ink = ImageOps.autocontrast(ink)
    box = ink.point(lambda p: 255 if p > 80 else 0).getbbox()
    glyph = ink.crop(box)
    scale = (IMAGE_SIZE - 6) / max(glyph.size)
    size = tuple(max(1, round(side * scale)) for side in glyph.size)
    result = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
    offset = tuple((IMAGE_SIZE - side) // 2 for side in size)
    result.paste(glyph.resize(size, Image.Resampling.LANCZOS), offset)
    return result


def _read_images(root: Path) -> Iterator[tuple[str, Image.Image]]:
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        label = unicodedata.normalize("NFC", folder.name).upper()
        if len(label) != 1 or label not in ALPHABET:
            raise ValueError(f"Unknown character directory: {folder}")
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
                with Image.open(path) as image:
                    yield label, image


class Characters(Dataset):
    """Cache normalized PIL crops and apply random transforms only for training."""

    def __init__(self, examples: Iterator[tuple[str, Image.Image]], train: bool):
        self.items = [(prepare_image(im), ALPHABET.index(c)) for c, im in examples]
        missing = set(range(len(ALPHABET))) - {label for _, label in self.items}
        if missing:
            raise ValueError(
                f"Missing classes: {[ALPHABET[i] for i in sorted(missing)]}"
            )
        self.augment = (
            transforms.RandomAffine(
                degrees=9,
                translate=(0.06, 0.06),
                scale=(0.88, 1.08),
                shear=8,
                interpolation=transforms.InterpolationMode.BILINEAR,
            )
            if train
            else None
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image, label = self.items[index]
        if self.augment:
            # Vary stroke width to reduce dependence on pen and input device.
            if np.random.random() < 0.25:
                image = Image.blend(image, image.filter(ImageFilter.MaxFilter(3)), 0.35)
            image = self.augment(image)
        return to_tensor(image), label

    def fingerprint(self) -> str:
        """Hash the ordered labeled inputs before augmentation."""
        digest = hashlib.sha256()
        for image, label in self.items:
            digest.update(bytes([label]) + image.tobytes())
        return digest.hexdigest()


def load_split(config: Config, split: str) -> Characters:
    """Read one split of handwritten characters from labeled folders."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    root = Path(config.data_dir) / split
    if not root.is_dir():
        raise FileNotFoundError(f"Missing {root}. Prepare handwritten crops first.")
    examples = _read_images(root)
    return Characters(examples, train=split == "train")


def load_datasets(config: Config) -> dict[str, Characters]:
    """Reject identical prepared images across handwriting splits."""
    seen_images = set()
    datasets = {}
    for split in SPLITS:
        dataset = load_split(config, split)
        images = {hashlib.sha256(im.tobytes()).digest() for im, _ in dataset.items}
        if images & seen_images:
            raise ValueError(f"Identical crops across data splits in {split}")
        seen_images.update(images)
        datasets[split] = dataset
    return datasets
