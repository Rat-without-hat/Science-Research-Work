"""Measure full CPU loader passes without a model or CTC in the timed loop."""

from collections.abc import Iterator
from time import perf_counter

from torch.utils.data import DataLoader

from .cyrillic_data import LineBatch, make_loaders
from .prepare_cyrillic import HEIGHT


def measure(loader: DataLoader[LineBatch]) -> dict:
    """Count actual image tensor elements and unpadded pixels across a split."""
    useful = pixels = count = 0
    start = perf_counter()
    for batch in loader:
        pixels += batch.images.numel()
        useful += HEIGHT * int(batch.widths.sum())
        count += len(batch.filenames)
    seconds = perf_counter() - start
    if count != len(loader.dataset) or not pixels:
        raise ValueError("Empty or incomplete loader pass")
    return dict(
        rows=count,
        useful_pixels=useful,
        pixels=pixels,
        padding_pct=round(100 * (pixels - useful) / pixels, 4),
        seconds=round(seconds, 4),
    )


def benchmark() -> Iterator[dict]:
    """Repeat the same seeded epoch in opposite orders to limit cache bias."""
    modes = (None, 5, 10, 20, 50, 100)
    for run, order in enumerate((modes, reversed(modes)), 1):
        for multiplier in order:
            options = (
                {"bucketing": False}
                if multiplier is None
                else {"bucket_size_multiplier": multiplier}
            )
            loaders = make_loaders(batch_size=32, seed=42, num_workers=0, **options)
            for split, loader in loaders.items():
                yield dict(
                    run=run,
                    multiplier=multiplier or "plain",
                    split=split,
                    **measure(loader),
                )
