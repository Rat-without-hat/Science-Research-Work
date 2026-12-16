"""Opt-in full Validation comparison using an existing Corruptor run."""

import hashlib
import json
import os
from itertools import product
from pathlib import Path

import pytest
import torch

from ml_project.crnn import CRNN
from ml_project.cyrillic_data import CyrillicDataset
from ml_project.paired_data import PairedCyrillicDataset, make_paired_loader
from ml_project.prepare_cyrillic import HEIGHT


def pixel_digest(image):
    return hashlib.sha256((image * 255).round().byte().numpy().tobytes()).hexdigest()


@pytest.mark.skipif(
    not os.getenv("CORRUPTOR_VAL_FULL"), reason="Set CORRUPTOR_VAL_FULL"
)
@torch.inference_mode()
def test_full_validation_pairs():
    root = Path(os.environ["CORRUPTOR_VAL_FULL"])
    config = json.loads((root / "config.json").read_text())
    assert config["mode"] == "full" and config["filenames"] is None
    variants = set(product(config["levels"], ("light", "medium", "heavy")))
    baseline = CyrillicDataset("val")
    indices = {r["input_sha256"]: i for i, r in enumerate(baseline.rows)}
    original = PairedCyrillicDataset(root, "val", mode="original")
    assert len(indices) == len(baseline) == len(original)
    assert {r.source_id for r in original.rows} == indices.keys()
    for sample in original:
        ref = baseline[indices[sample.source_id]]
        assert sample.filename == ref.filename and sample.text == ref.text
        assert torch.equal(sample.target, ref.target)
        assert torch.equal(sample.original, ref.image)
        assert sample.corrupted is None

    for kind, severity in sorted(variants):
        selection = PairedCyrillicDataset(
            root, "val", mode="corrupted", corruption_type=kind, severity=severity
        )
        assert len(selection) == len(indices)
        assert {r.source_id for r in selection.rows} == indices.keys()
        assert {(r.corruption_type, r.severity) for r in selection.rows} == {
            (kind, severity)
        }

    corrupted = PairedCyrillicDataset(root, "val", mode="corrupted")
    pending = {
        (r.source_id, r.corruption_type, r.severity): r.corrupted_sha256
        for r in corrupted.rows
    }
    loader = make_paired_loader(root, "val", batch_size=32, seed=42)
    assert (
        len(loader.dataset)
        == len(corrupted)
        == len(pending)
        == len(indices) * len(variants)
    )
    torch.manual_seed(42)
    codec = baseline.codec
    model = CRNN(codec.num_classes).eval()
    criterion = torch.nn.CTCLoss(
        blank=codec.blank, reduction="none", zero_infinity=False
    )
    checks = {
        0,
        len(loader) // 4,
        len(loader) // 2,
        3 * len(loader) // 4,
        len(loader) - 1,
    }
    count = 0
    shapes = []
    for index, batch in enumerate(loader):
        b = len(batch.source_ids)
        width = int(batch.widths.max())
        mask = batch.valid_mask()
        assert torch.equal(model.output_lengths(batch.widths), batch.input_lengths)
        targets = batch.targets.split(batch.target_lengths.tolist())
        sides = (batch.original_images, batch.corrupted_images)
        for images in sides:
            assert images.shape == (b, 1, HEIGHT, width)
            assert (
                images.dtype == torch.float32 and 0 <= images.min() <= images.max() <= 1
            )
            assert (images[~mask] == 1).all()
        for i, uid in enumerate(batch.source_ids):
            ref = baseline.rows[indices[uid]]
            assert batch.filenames[i] == ref["filename"]
            assert codec.decode(targets[i]) == batch.texts[i] == ref["text"]
            assert batch.input_lengths[i] == int(ref["steps"]) >= int(ref["ctc_min"])
            w = int(ref["input_width"])
            assert batch.widths[i] == w
            key = uid, batch.corruption_types[i], batch.severities[i]
            assert pixel_digest(batch.original_images[i, ..., :w]) == uid
            assert pixel_digest(batch.corrupted_images[i, ..., :w]) == pending.pop(key)
            count += 1
        if index in checks:
            for images in sides:
                logits = model(images, batch.input_lengths)
                assert logits.shape == (
                    int(batch.input_lengths.max()),
                    b,
                    codec.num_classes,
                )
                assert torch.isfinite(logits).all()
                losses = criterion(
                    logits.log_softmax(2),
                    batch.targets,
                    batch.input_lengths,
                    batch.target_lengths,
                )
                assert losses.shape == (b,) and torch.isfinite(losses).all()
            shapes.append(tuple(logits.shape))
    assert not pending and count == len(loader.dataset)
    print(
        f"val: {len(original)} originals, {len(variants)} variants, {count} pairs, "
        f"{len(loader)} batches, logits on each side: {shapes}"
    )
