"""Greedy CTC decoding of time-major CRNN logits."""

from itertools import groupby

import torch
from torch import Tensor

from .cyrillic_data import TextCodec


def ctc_greedy_decode(
    logits: Tensor, input_lengths: Tensor, codec: TextCodec
) -> list[str]:
    """Decode [T, B, C] logits, rejecting non-finite values in valid steps only."""
    if (
        logits.ndim != 3
        or logits.size(0) == 0
        or logits.size(1) == 0
        or logits.size(2) != codec.num_classes
    ):
        raise ValueError("Expected nonempty logits [T, B, codec.num_classes]")
    if input_lengths.shape != (logits.size(1),) or input_lengths.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("Expected one integer input length per image")
    lengths = input_lengths.tolist()
    if any(length < 1 or length > logits.size(0) for length in lengths):
        raise ValueError("Input lengths must be between 1 and T")

    steps = torch.arange(logits.size(0), device=logits.device)
    valid = steps[:, None] < input_lengths.to(logits.device, non_blocking=True)
    invalid = valid & ~torch.isfinite(logits).all(dim=2)
    if invalid.any():
        step, index = invalid.cpu().nonzero()[0].tolist()
        raise ValueError(f"Non-finite logits at batch index {index}, time step {step}")

    # Transfer only the best paths to Python, without per-step device sync.
    paths = logits.argmax(dim=2).transpose(0, 1).tolist()
    predictions = []
    for path, length in zip(paths, lengths, strict=True):
        # A blank ends a run even when the next label repeats the previous one.
        runs = groupby(path[:length])
        predictions.append(codec.decode(k for k, _ in runs if k != codec.blank))
    return predictions
