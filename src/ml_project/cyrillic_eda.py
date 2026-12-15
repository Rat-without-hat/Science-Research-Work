"""Read-only measurements for Cyrillic handwriting and CTC alignment."""

import csv
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image


def text_counts(text: str) -> tuple[int, int, int]:
    """Count code points, whitespace-delimited tokens and equal adjacent pairs."""
    return len(text), len(text.split()), sum(a == b for a, b in pairwise(text))


def read_split(folder: Path) -> dict[str, np.ndarray]:
    """Join one TSV to PNG sizes in file order, preserving the original text."""
    names = {path.name for path in folder.glob("*.png")}
    rows = []
    with folder.with_suffix(".tsv").open(encoding="utf-8-sig", newline="") as file:
        for line, row in enumerate(csv.reader(file, delimiter="\t", strict=True), 1):
            if len(row) != 2 or not row[1].strip():
                raise ValueError(f"{folder.name}:{line}: invalid annotation")
            name, text = row
            if name not in names:
                raise ValueError(f"{folder.name}:{line}: missing or duplicate {name}")
            names.remove(name)
            with Image.open(folder / name) as image:
                rows.append((name, text, *image.size, *text_counts(text)))
    if not rows or names:
        raise ValueError(f"{folder.name}: empty TSV or unannotated PNGs")
    keys = ("filename", "text", "width", "height", "chars", "words", "repeats")
    data = dict(zip(keys, map(np.asarray, zip(*rows)), strict=True))
    data["ctc_min"] = data["chars"] + data["repeats"]
    return data


def describe(values: np.ndarray) -> dict[str, float]:
    """Summarize the full split using population variance and linear quantiles."""
    levels = (1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9)
    stats = {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "variance": float(values.var()),
        "std": float(values.std()),
    }
    for level, value in zip(levels, np.percentile(values, levels)):
        stats["median" if level == 50 else f"p{level}"] = float(value)
    return stats


def outlier_flags(values: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Return Tukey fences and a strict flag, including the zero-IQR case."""
    q1, q3 = np.percentile(values, (25, 75))
    span = 1.5 * (q3 - q1)
    low, high = q1 - span, q3 + span
    return float(low), float(high), (values < low) | (values > high)


def scaled_width(width: np.ndarray, height: np.ndarray, target: int) -> np.ndarray:
    """Preserve aspect ratio, rounding halves up with a one-pixel minimum."""
    if target < 1 or np.any(width < 1) or np.any(height < 1):
        raise ValueError("Image dimensions must be positive")
    return np.maximum(1, (2 * target * width.astype(np.int64) + height) // (2 * height))


def ctc_grid(
    data: dict[str, np.ndarray], heights: tuple[int, ...], strides: tuple[int, ...]
) -> list[dict[str, int | float]]:
    """Audit floor-pooled time steps before padding, without dropping any row."""
    if not heights or not strides or min(strides) < 1:
        raise ValueError("Expected positive heights and strides")
    results = []
    width, height = data["width"], data["height"]
    for target in heights:
        scaled = scaled_width(width, height, target)
        for stride in strides:
            steps = scaled // stride
            margin = steps - data["ctc_min"]
            fails = margin < 0
            results.append(
                {
                    "height": target,
                    "stride": stride,
                    "total": len(steps),
                    "failed": int(fails.sum()),
                    "coverage_pct": float(100 * (~fails).mean()),
                    "repeat_only": int((fails & (steps >= data["chars"])).sum()),
                    "portrait_failed": int((fails & (width < height)).sum()),
                    "zero_steps": int((steps == 0).sum()),
                    "exact": int((margin == 0).sum()),
                    "min_margin": int(margin.min()),
                    "median_margin": float(np.median(margin)),
                    "median_steps": float(np.median(steps)),
                    "max_steps": int(steps.max()),
                }
            )
    return results


def width_profile(
    width: np.ndarray, chars: np.ndarray, bin_size: int = 16
) -> list[dict]:
    """Summarize text lengths in occupied, non-overlapping pixel intervals."""
    if bin_size < 1:
        raise ValueError("Expected a positive bin size")
    starts = width // bin_size * bin_size
    rows = []
    for left in np.unique(starts):
        lengths = chars[starts == left]
        p10, median, p90 = np.percentile(lengths, (10, 50, 90))
        rows.append(
            {
                "from_px": int(left),
                "to_px": int(left + bin_size - 1),
                "count": len(lengths),
                "p10": float(p10),
                "median": float(median),
                "p90": float(p90),
            }
        )
    return rows
