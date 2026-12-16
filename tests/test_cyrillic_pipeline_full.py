"""Opt-in end-to-end verification against the local manifest bundle."""

import os

import pytest
import torch

from ml_project.config import SPLITS
from ml_project.cyrillic_audit import read_csv
from ml_project.cyrillic_data import PROCESSED, WidthBucketBatchSampler, make_loaders
from ml_project.prepare_cyrillic import HEIGHT, STRIDE


@pytest.mark.skipif(
    os.environ.get("RUN_CYRILLIC_FULL") != "1",
    reason="Set RUN_CYRILLIC_FULL=1 to replay all local images",
)
@torch.inference_mode()
def test_full_cyrillic_pipeline() -> None:
    loaders = make_loaders(batch_size=32, seed=42)
    generator = torch.Generator().manual_seed(42)
    for split in SPLITS:
        loader = loaders[split]
        assert isinstance(loader.batch_sampler, WidthBucketBatchSampler)
        loader.batch_sampler.set_epoch(0)
        codec = loader.dataset.codec
        rows = {r["filename"]: r for r in read_csv(PROCESSED / f"{split}.csv")}
        assert len(rows) == len(loader.dataset)
        criterion = torch.nn.CTCLoss(
            blank=codec.blank, reduction="none", zero_infinity=False
        )
        max_width = 0
        count = 0
        pixels = useful = 0
        memberships = set()
        previous_width = 0
        for batch in loader:
            records = [rows.pop(name) for name in batch.filenames]
            size = len(records)
            widths = [int(r["input_width"]) for r in records]
            width = max(widths)
            assert batch.widths.tolist() == widths
            assert widths == sorted(widths)
            if split != "train":
                assert previous_width <= widths[0]
                previous_width = width
            memberships.add(frozenset(batch.filenames))
            assert batch.images.shape == (size, 1, HEIGHT, width)
            pixels += batch.images.numel()
            useful += HEIGHT * sum(widths)
            assert batch.images.dtype == torch.float32
            assert 0 <= batch.images.min() <= batch.images.max() <= 1
            padding = torch.arange(width) >= batch.widths[:, None]
            assert (batch.images[:, 0].transpose(1, 2)[padding] == 1).all()
            assert batch.input_lengths.tolist() == [int(r["steps"]) for r in records]
            lengths = [int(r["chars"]) for r in records]
            assert batch.target_lengths.tolist() == lengths
            assert batch.targets.shape == (sum(lengths),)
            for tensor in (batch.input_lengths, batch.target_lengths, batch.targets):
                assert tensor.dtype == torch.long
            assert batch.texts == [r["text"] for r in records]
            targets = batch.targets.split(lengths)
            assert [codec.decode(t) for t in targets] == batch.texts

            logits = torch.randn(
                width // STRIDE, size, codec.num_classes, generator=generator
            )
            losses = criterion(
                logits.log_softmax(2),
                batch.targets,
                batch.input_lengths,
                batch.target_lengths,
            )
            assert losses.shape == (size,)
            assert torch.isfinite(losses).all(), batch.filenames
            count += size
            max_width = max(max_width, width)
        assert not rows
        assert len(memberships) == len(loader)
        assert loader.batch_sampler.epoch == 0
        loader.batch_sampler.set_epoch(1)
        next_epoch = {
            frozenset(loader.dataset.rows[i]["filename"] for i in indices)
            for indices in loader.batch_sampler
        }
        if split == "train":
            assert memberships != next_epoch
        else:
            assert memberships == next_epoch
        print(
            f"{split}: {count} lines, {len(loader)} batches, max width {max_width}, "
            f"{pixels} pixels, padding {1 - useful / pixels:.4%}"
        )
