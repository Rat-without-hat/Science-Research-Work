"""Runtime utilities."""

import json
import random
from pathlib import Path

import numpy as np
import torch


def seed_all(seed: int) -> None:
    """Reset the random generators before each experiment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(name: str) -> torch.device:
    """Choose an available accelerator or fall back to CPU."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    for key, enabled in available.items():
        if enabled and name in ("auto", key):
            return torch.device(key)
    return torch.device("cpu")


def write_json(path: Path, data: object) -> None:
    """Write readable metrics with Unicode class labels."""
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
