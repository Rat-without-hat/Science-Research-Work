"""Measure full CPU loader passes without a model or CTC in the timed loop."""

from collections.abc import Iterator
from pathlib import Path
from time import perf_counter

from torch.utils.data import DataLoader

from .cyrillic_data import (
    CyrillicDataset,
    LineBatch,
    collate_fn,
    make_line_loader,
    make_loaders,
)
from .paired_data import PairedCyrillicDataset, paired_collate_fn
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


def _validation_pass(root: Path, mode: str, expected: list[str]) -> dict:
    start = perf_counter()
    if mode == "baseline":
        dataset = CyrillicDataset("val")
        init = perf_counter() - start
        widths = (int(r["input_width"]) for r in dataset.rows)
        collate = collate_fn
    else:
        dataset = PairedCyrillicDataset(
            root, "val", mode=mode, corruption_type="gaussian_noise", severity="heavy"
        )
        init = perf_counter() - start
        widths = (r.width for r in dataset.rows)
        collate = paired_collate_fn
    loader = make_line_loader(dataset, widths, "val", collate, batch_size=32, seed=42)
    names = []
    useful = total = 0
    start = perf_counter()
    for i, batch in enumerate(loader):
        if not i:
            first = perf_counter() - start
        names.extend(batch.filenames)
        useful += int(batch.widths.sum())
        total += len(batch.filenames) * int(batch.widths.max())
    seconds = perf_counter() - start
    if names != expected:
        raise ValueError(f"Different Validation sources or order: {mode}")
    count = len(names)
    images = count * (2 if mode == "paired" else 1)
    return dict(
        mode=mode,
        examples=count,
        images=images,
        batches=len(loader),
        init_ms=round(1000 * init, 3),
        first_ms=round(1000 * first, 3),
        batch_ms=round(1000 * seconds / len(loader), 3),
        examples_per_s=round(count / seconds, 2),
        images_per_s=round(images / seconds, 2),
        padding_pct=round(100 * (1 - useful / total), 4),
    )


def benchmark_paired(root: Path) -> Iterator[dict]:
    """Compare equal Validation batches in forward and reverse order twice."""
    rows = CyrillicDataset("val").rows
    expected = [
        r["filename"] for r in sorted(rows, key=lambda r: int(r["input_width"]))
    ]
    modes = ("baseline", "original", "corrupted", "paired")
    for run in range(1, 5):
        for mode in modes if run % 2 else reversed(modes):
            yield dict(run=run, **_validation_pass(root, mode, expected))
