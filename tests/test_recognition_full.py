"""Opt-in recognition checks on Validation only, with no training."""

import os
from pathlib import Path

import pytest
import torch

from ml_project.crnn import CRNN
from ml_project.cyrillic_data import (
    CyrillicDataset,
    WidthBucketBatchSampler,
    collate_fn,
    make_line_loader,
)
from ml_project.decoding import ctc_greedy_decode
from ml_project.metrics import MetricAccumulator
from ml_project.paired_data import make_paired_loader
from ml_project.paired_manifest import VARIANTS
from ml_project.recognition import GroupedMetrics, recognition_records, source_index


def perfect_logits(batch, codec):
    # Build a minimum-length path, then use blank for remaining valid steps.
    labels = torch.full((int(batch.input_lengths.max()), len(batch.texts)), codec.blank)
    for i, target in enumerate(batch.targets.split(batch.target_lengths.tolist())):
        path = []
        for label in target.tolist():
            if path and path[-1] == label:
                path.append(codec.blank)
            path.append(label)
        assert len(path) <= batch.input_lengths[i]
        labels[: len(path), i] = torch.tensor(path)
    return torch.nn.functional.one_hot(labels, codec.num_classes).float()


def check_decode(logits, batch, codec):
    lengths = batch.input_lengths
    assert logits.shape == (int(lengths.max()), len(batch.texts), codec.num_classes)
    predictions = ctc_greedy_decode(logits, lengths, codec)
    assert len(predictions) == len(batch.texts)
    # Force two distinct non-blank labels even after the longest line.
    extended = torch.nn.functional.pad(logits, (0, 0, 0, 0, 0, 2))
    t = torch.arange(len(extended))[:, None]
    padding = t >= lengths
    extended[padding] = 0
    extended[..., 1][padding & (t % 2 == 0)] = 10
    extended[..., 2][padding & (t % 2 == 1)] = 10
    assert ctc_greedy_decode(extended, lengths, codec) == predictions
    return predictions


@pytest.mark.skipif(
    not os.getenv("CORRUPTOR_VAL_FULL"), reason="Set CORRUPTOR_VAL_FULL"
)
@torch.inference_mode()
def test_validation_recognition():
    torch.manual_seed(42)
    source = CyrillicDataset("val")
    codec = source.codec
    model = CRNN(codec.num_classes).eval()
    ids = source_index(source)
    rows = {r["input_sha256"]: r for r in source.rows}
    loader = make_line_loader(
        source,
        (int(r["input_width"]) for r in source.rows),
        "val",
        collate_fn,
        batch_size=32,
    )
    assert isinstance(loader.batch_sampler, WidthBucketBatchSampler)
    perfect = MetricAccumulator()
    originals = GroupedMetrics()
    seen = set()
    for batch in loader:
        predicted = check_decode(model(batch.images, batch.input_lengths), batch, codec)
        records = recognition_records(batch, predicted, source_ids=ids)
        for record in records:
            row = rows[record.source_id]
            assert (record.filename, record.reference) == (row["filename"], row["text"])
            assert record.source_id not in seen
            seen.add(record.source_id)
        originals.update_batch(records)

        decoded = check_decode(perfect_logits(batch, codec), batch, codec)
        assert decoded == batch.texts
        perfect.update_batch(batch.texts, decoded)

    repeats = sum(int(r["repeats"]) > 0 for r in source.rows)
    assert repeats > 0 and seen == rows.keys()
    exact = perfect.compute()
    assert exact.num_samples == exact.exact_matches == len(source)
    assert exact.cer == exact.wer == 0 and exact.exact_match_accuracy == 1
    clean = originals.compute()
    assert clean.overall == clean.original
    assert clean.original.num_samples == len(source)
    print(
        f"val: {len(source)} originals, {repeats} with repeats, perfect paths: {exact}"
    )

    pairs = make_paired_loader(
        Path(os.environ["CORRUPTOR_VAL_FULL"]), "val", batch_size=32
    )
    assert isinstance(pairs.batch_sampler, WidthBucketBatchSampler)
    copies = GroupedMetrics()
    expected = {(uid, kind, level) for uid in rows for kind, level in VARIANTS}
    checks = {0, len(pairs) // 4, len(pairs) // 2, 3 * len(pairs) // 4, len(pairs) - 1}
    widths = []
    for i, batch in enumerate(pairs):
        predicted = check_decode(
            model(batch.corrupted_images, batch.input_lengths), batch, codec
        )
        records = recognition_records(batch, predicted, side="corrupted")
        for record in records:
            row = rows[record.source_id]
            assert (record.filename, record.reference) == (row["filename"], row["text"])
            expected.remove((record.source_id, record.corruption_type, record.severity))
        copies.update_batch(records)
        if i in checks:
            widths.append(int(batch.widths.max()))
            predicted = check_decode(
                model(batch.original_images, batch.input_lengths), batch, codec
            )
            aligned = recognition_records(batch, predicted, side="original")
            for original, copy in zip(aligned, records, strict=True):
                assert original.source_id == copy.source_id
                assert original.reference == copy.reference
                assert original.corruption_type is original.severity is None

    assert not expected and len(set(widths)) > 1
    result = copies.compute()
    assert result.original.num_samples == 0
    assert set(result.by_type) == {kind for kind, _ in VARIANTS}
    assert set(result.by_severity) == {level for _, level in VARIANTS}
    assert set(result.by_variant) == set(VARIANTS)
    assert result.overall.num_samples == len(source) * len(VARIANTS)
    for group in result.by_variant.values():
        assert group.num_samples == len(source)
        assert group.reference_chars == exact.reference_chars
        assert group.reference_words == exact.reference_words
    for groups in (result.by_type, result.by_severity, result.by_variant):
        for field in (
            "num_samples",
            "char_errors",
            "word_errors",
            "reference_chars",
            "reference_words",
            "exact_matches",
        ):
            assert sum(getattr(g, field) for g in groups.values()) == getattr(
                result.overall, field
            )
    print(
        f"val-full: {result.overall.num_samples} copies, "
        f"{len(result.by_variant)} variants, both sides at widths {widths}"
    )
