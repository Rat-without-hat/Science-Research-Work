"""Experiment settings and the fixed input contract."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

ALPHABET = "0123456789АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
IMAGE_SIZE = 32
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Config:
    """Handwriting experiment settings with pre-split image folders."""

    seed: int
    epochs: int
    batch_size: int
    learning_rate: float
    depths: list[int]
    device: str
    data_dir: str

    def __post_init__(self) -> None:
        for value in (self.epochs, self.batch_size):
            if type(value) is not int or value < 1:
                raise ValueError("epochs and batch_size must be positive integers")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid seed")
        if (
            type(self.learning_rate) not in (int, float)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("Expected a positive learning_rate")
        if not self.depths or any(
            type(d) is not int or d not in (2, 3) for d in self.depths
        ):
            raise ValueError("Use CNN depths 2 or 3")
        if len(set(self.depths)) != len(self.depths):
            raise ValueError("Duplicate depths")
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("Unknown device")
        if not isinstance(self.data_dir, str) or not self.data_dir.strip():
            raise ValueError("Provide data_dir with handwritten character crops")

    @classmethod
    def load(cls, path: Path) -> "Config":
        """Read a JSON experiment configuration."""
        settings = json.loads(path.read_text(encoding="utf-8"))
        if "fonts" in settings:
            raise ValueError(
                "Obsolete configuration: use handwritten crops in data_dir"
            )
        return cls(**settings)
