"""Metrics for classification of individual characters."""

import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from .config import ALPHABET


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, detailed: bool = False
) -> dict:
    """Compute sample-weighted loss, accuracy, macro-F1 and optional error counts."""
    model.eval()
    targets, predictions = [], []
    total_loss = 0.0
    for images, labels in loader:
        logits = model(images.to(device))
        total_loss += nn.functional.cross_entropy(
            logits, labels.to(device), reduction="sum"
        ).item()
        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).tolist())
    if not targets:
        raise ValueError("Empty evaluation split")
    indices = list(range(len(ALPHABET)))
    scores = {
        "loss": total_loss / len(targets),
        "accuracy": sum(a == b for a, b in zip(targets, predictions)) / len(targets),
        "macro_f1": float(
            f1_score(
                targets, predictions, labels=indices, average="macro", zero_division=0
            )
        ),
    }
    if detailed:
        scores["alphabet"] = ALPHABET
        scores["confusion_matrix"] = confusion_matrix(
            targets, predictions, labels=indices
        ).tolist()
    return scores
