"""Load and validate recognizer checkpoints for reuse across line pipelines."""

from pathlib import Path

import torch

from .crnn import CRNN
from .cyrillic_data import TextCodec
from .line_runs import read_checkpoint
from .prepare_cyrillic import HEIGHT, STRIDE

CRNN_ARCHITECTURE = "crnn"


def checkpoint_codec(payload: dict) -> TextCodec:
    """Validate the preprocessing and class axes of a saved CRNN."""
    codec = TextCodec.from_mapping(payload.get("alphabet"))
    if (
        payload.get("height") != HEIGHT
        or payload.get("stride") != STRIDE
        or payload.get("num_classes") != codec.num_classes
    ):
        raise ValueError("Incompatible CRNN geometry or alphabet")
    return codec


def load_crnn(path: Path, device: torch.device) -> tuple[CRNN, TextCodec, dict]:
    """Load a state dict with a self-contained alphabet and return an eval model."""
    payload = read_checkpoint(path, CRNN_ARCHITECTURE)
    codec = checkpoint_codec(payload)
    model = CRNN(codec.num_classes)
    model.load_state_dict(payload["weights"])
    return model.to(device).eval(), codec, payload
