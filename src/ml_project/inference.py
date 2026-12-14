"""Load a trained CNN and recognize a single character."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from .config import ALPHABET, IMAGE_SIZE
from .data import prepare_image
from .models import CharacterCNN

FORMAT_VERSION = 2
TASK = "handwritten_ru_digits"


def load_model(path: Path, device: torch.device) -> CharacterCNN:
    """Restore a trusted checkpoint and verify the input and label contract."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("task") != TASK
        or checkpoint.get("format_version") != FORMAT_VERSION
        or checkpoint.get("alphabet") != ALPHABET
        or checkpoint.get("image_size") != IMAGE_SIZE
    ):
        raise ValueError(
            "Incompatible checkpoint: expected a handwritten character model (v2)"
        )
    model = CharacterCNN(checkpoint["depth"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def predict(
    model: CharacterCNN, image: Image.Image, top_k: int = 3, *, kind: str = "all"
) -> list[dict]:
    """Rank handwritten symbols by softmax within the allowed character set."""
    ranges = {"all": ALPHABET, "digit": ALPHABET[:10], "letter": ALPHABET[10:]}
    if kind not in ranges:
        raise ValueError("kind must be all, digit or letter")
    candidates = ranges[kind]
    if not 1 <= top_k <= len(candidates):
        raise ValueError(f"top_k must be between 1 and {len(candidates)}")
    model.eval()
    inputs = to_tensor(prepare_image(image)).unsqueeze(0)
    logits = model(inputs.to(next(model.parameters()).device))
    start = ALPHABET.index(candidates[0])
    scores, indices = (
        logits[0, start : start + len(candidates)].softmax(dim=0).topk(top_k)
    )
    return [
        {"character": candidates[i], "score": p}
        for i, p in zip(indices.tolist(), scores.tolist())
    ]
