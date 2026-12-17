"""Projection-based line segmentation for single-column handwriting."""

from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class SegmentationConfig:
    """Projection thresholds and scale-relative spacing on the oriented page."""

    threshold: int | None = None
    min_ink_fraction: float = 0.002
    fragment_gap_fraction: float = 0.015
    min_height_fraction: float = 0.012
    padding_fraction: float = 0.012
    smoothing_radius: int = 1

    def __post_init__(self) -> None:
        if self.threshold is not None and (
            type(self.threshold) is not int or not 0 <= self.threshold < 255
        ):
            raise ValueError("threshold must be between 0 and 254")
        if type(self.smoothing_radius) is not int or self.smoothing_radius < 0:
            raise ValueError("smoothing_radius must be a nonnegative integer")
        for value in (
            self.min_ink_fraction, self.fragment_gap_fraction,
            self.min_height_fraction, self.padding_fraction,
        ):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Segmentation fractions must be in [0,1]")


@dataclass(frozen=True)
class LineRegion:
    """Half-open bounds and diagnostics for an oriented grayscale crop."""

    bbox: Box
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PageRegions:
    """Ordered line candidates and page-level diagnostics."""

    lines: list[LineRegion]
    warnings: tuple[str, ...] = ()


def _otsu(pixels: np.ndarray) -> int:
    hist = np.bincount(pixels.ravel(), minlength=256)
    low = hist.cumsum()
    high = pixels.size - low
    sums = (np.arange(256) * hist).cumsum()
    weights = low * high
    numerator = (pixels.size * sums - sums[-1] * low).astype(np.float64) ** 2
    scores = np.divide(numerator, weights, out=np.zeros_like(numerator), where=weights > 0)
    return int(scores.argmax())


def _supported(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1)
    height, width = mask.shape
    neighbors = np.zeros_like(mask)
    for dy, dx in ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
        neighbors |= padded[dy:dy + height, dx:dx + width]
    return mask & neighbors


def segment_page(
    gray: Image.Image, config: SegmentationConfig = SegmentationConfig()
) -> PageRegions:
    """Find non-overlapping line boxes in page coordinates, ordered by y."""
    if gray.mode != "L" or min(gray.size) < 1:
        raise ValueError("Expected a nonempty grayscale page")
    pixels = np.asarray(gray)
    if int(pixels.max()) - int(pixels.min()) < 12:
        return PageRegions([], ("Blank page or insufficient contrast",))

    height, width = pixels.shape
    scale = min(height, width)
    threshold = config.threshold if config.threshold is not None else _otsu(pixels)
    mask = _supported(pixels <= threshold)
    if mask.mean() > 0.55:
        return PageRegions([], ("Most pixels look like ink; check background and polarity",))
    counts = mask.sum(axis=1)
    minimum = max(2, ceil(width * config.min_ink_fraction))
    radius = min(config.smoothing_radius, (height - 1) // 2)
    if radius:
        kernel = np.full(2 * radius + 1, 1 / (2 * radius + 1))
        smooth = np.convolve(counts, kernel, mode="same")
    else:
        smooth = counts
    significant = (counts >= minimum) | ((counts > 0) & (smooth >= minimum))
    edges = np.flatnonzero(np.diff(np.r_[False, significant, False]))
    if not edges.size:
        return PageRegions([], ("No significant handwriting rows found",))

    merge_gap = round(scale * config.fragment_gap_fraction)
    min_height = max(2, ceil(scale * config.min_height_fraction))
    bands: list[tuple[int, int]] = []
    for top, bottom in edges.reshape(-1, 2).tolist():
        if bands:
            old_top, old_bottom = bands[-1]
            shortest = min(bottom - top, old_bottom - old_top)
            longest = max(bottom - top, old_bottom - old_top)
            if top - old_bottom <= merge_gap and 2 * shortest <= longest:
                bands[-1] = old_top, bottom
                continue
        bands.append((top, bottom))

    warnings = []
    accepted = []
    for top, bottom in bands:
        if bottom - top < min_height:
            warnings.append(f"Discarded short ink band at y={top}:{bottom}")
        else:
            accepted.append((top, bottom))
    padding = round(scale * config.padding_fraction)
    regions = []
    for index, (top, bottom) in enumerate(accepted):
        columns = np.flatnonzero(mask[top:bottom].any(axis=0))
        before = accepted[index - 1][1] if index else None
        after = accepted[index + 1][0] if index + 1 < len(accepted) else None
        top_limit = (before + top) // 2 if before is not None else 0
        bottom_limit = (bottom + after) // 2 if after is not None else height
        bbox = (
            max(0, int(columns[0]) - padding), max(top_limit, top - padding),
            min(width, int(columns[-1]) + 1 + padding), min(bottom_limit, bottom + padding),
        )
        notes = []
        if (before is not None and top - before <= merge_gap) or (
            after is not None and after - bottom <= merge_gap
        ):
            notes.append("Small gap between neighboring line candidates")
        if top == 0 or bottom == height:
            notes.append("Ink reaches a page edge")
        regions.append(LineRegion(bbox, tuple(notes)))
    return PageRegions(regions, tuple(warnings))
