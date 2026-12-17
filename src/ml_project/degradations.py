"""Versioned online pairs for the controlled Gaussian/resolution experiment."""

import hashlib
import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import interpolate

from .cyrillic_data import LineBatch, pad_lines
from .prepare_cyrillic import HEIGHT

GENERATOR_VERSION = 1


@dataclass(frozen=True, slots=True)
class Condition:
    """Fixed transformation of a width-preserving prepared line."""

    id: str
    sigma: float = 0.0
    divisor: int = 1


CONDITIONS = (
    Condition("clean"),
    Condition("noise_light", sigma=0.05),
    Condition("noise_medium", sigma=0.15),
    Condition("noise_heavy", sigma=0.25),
    Condition("resolution_half", divisor=2),
    Condition("resolution_quarter", divisor=4),
    Condition("combined_medium", sigma=0.15, divisor=2),
)
TRAIN_WEIGHTS = (12, 14, 14, 14, 21, 21, 24)  # Integer weights totaling 120.


@dataclass(frozen=True, slots=True)
class DegradationRecord:
    """All parameters needed to reproduce one derived image."""

    source_id: str
    split: str
    reference: str
    condition_id: str
    seed: int
    sigma: float
    divisor: int
    reduced_height: int
    reduced_width: int


class DegradedBatch(NamedTuple):
    """Aligned derived tensor and per-source records in original batch order."""

    images: Tensor
    records: list[DegradationRecord]


def protocol() -> dict:
    """Describe the fixed recipe for saved run metadata."""
    return {
        "version": GENERATOR_VERSION,
        "conditions": [asdict(condition) for condition in CONDITIONS],
        "train_weights": dict(zip([c.id for c in CONDITIONS], TRAIN_WEIGHTS, strict=True)),
        "normalization": "float32 [0,1], white=1",
        "resolution_rounding": "floor, minimum 1 pixel per axis",
        "downsampling": "area",
        "upsampling": "bilinear, align_corners=False",
        "noise": "zero-mean CPU Gaussian after resolution change, then clamp [0,1]",
        "seed_derivation": "SHA-256 of version, seed, split, source, purpose, epoch",
    }


def _seed(seed: int, split: str, uid: str, purpose: str, epoch: int | None) -> int:
    key = f"{GENERATOR_VERSION}\0{seed}\0{split}\0{uid}\0{purpose}\0{epoch}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def degrade(line: Tensor, condition: Condition, seed: int) -> Tensor:
    """Apply one fixed condition to an unpadded CPU float32 line."""
    if (
        line.ndim != 3 or line.shape[:2] != (1, HEIGHT) or line.size(-1) < 1
        or line.device.type != "cpu" or line.dtype != torch.float32
        or not torch.isfinite(line).all() or line.min() < 0 or line.max() > 1
    ):
        raise ValueError("Expected a finite CPU float32 line [1,32,W] in [0,1]")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown degradation condition: {condition}")
    if condition.divisor > 1:
        low_size = tuple(max(1, n // condition.divisor) for n in line.shape[-2:])
        low = interpolate(line.unsqueeze(0), size=low_size, mode="area")
        line = interpolate(
            low, size=line.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(0)
    if condition.sigma:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(line.shape, generator=generator, dtype=torch.float32)
        line = (line + condition.sigma * noise).clamp_(0, 1)
    return line


def degrade_batch(
    batch: LineBatch,
    source_ids: Mapping[str, str],
    *,
    split: str,
    seed: int,
    condition: Condition | None = None,
    epoch: int | None = None,
) -> DegradedBatch:
    """Create aligned pairs, using the explicit condition or the train mixture."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")
    if split != "train" and (epoch is not None or condition is None):
        raise ValueError("Validation and test require a fixed condition and no epoch")
    if condition is None and (type(epoch) is not int or epoch < 0):
        raise ValueError("Train mixture requires a zero-based epoch")
    widths = batch.widths.tolist()
    images = []
    records = []
    for image, width, filename, reference in zip(
        batch.images, widths, batch.filenames, batch.texts, strict=True
    ):
        uid = source_ids[filename]
        selected = condition
        if selected is None:
            rng = random.Random(_seed(seed, split, uid, "mixture", epoch))
            selected = rng.choices(CONDITIONS, weights=TRAIN_WEIGHTS, k=1)[0]
        line_seed = _seed(seed, split, uid, selected.id, epoch)
        images.append(degrade(image[..., :width], selected, line_seed))
        records.append(DegradationRecord(
            uid, split, reference, selected.id, line_seed, selected.sigma,
            selected.divisor, max(1, HEIGHT // selected.divisor),
            max(1, width // selected.divisor),
        ))
    return DegradedBatch(pad_lines(images, widths), records)


def count_conditions(records: list[DegradationRecord]) -> Counter[str]:
    """Count the actually generated conditions."""
    return Counter(record.condition_id for record in records)
