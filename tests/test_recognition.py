"""Offline batch alignment, grouped metrics and JSONL export."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from ml_project.cyrillic_data import LineSample, collate_fn
from ml_project.metrics import MetricAccumulator, compute_metrics
from ml_project.paired_data import PairedLineSample, paired_collate_fn
from ml_project.paired_manifest import VARIANTS
from ml_project.recognition import (
    GroupedMetrics,
    recognition_records,
    source_index,
    write_jsonl,
)


@pytest.fixture
def paired():
    return paired_collate_fn(
        [
            PairedLineSample(
                torch.ones(1, 32, width),
                torch.zeros(1, 32, width),
                torch.tensor([1, 2, 3]),
                text,
                f"{key}.png",
                key * 64,
                kind,
                level,
            )
            for key, width, text, kind, level in [
                ("b", 20, "кот", "rotation", "light"),
                ("a", 16, " я ", "rotation", "heavy"),
                ("b", 20, "кот", "gaussian_noise", "heavy"),
            ]
        ]
    )


def test_source_index_and_paired_originals(paired):
    rows = [{"filename": f"{key}.png", "input_sha256": key * 64} for key in ("a", "b")]
    index = source_index(SimpleNamespace(rows=rows))
    baseline = collate_fn(
        [
            LineSample(
                paired.original_images[i, :, :, :width],
                torch.tensor([1, 2, 3]),
                paired.texts[i],
                paired.filenames[i],
            )
            for i, width in enumerate([20, 16])
        ]
    )
    predictions = ["кит", " я "]
    clean = recognition_records(baseline, predictions, source_ids=index)
    originals = recognition_records(paired, predictions + ["кит"], side="original")
    assert clean == originals[:2]
    assert [r.source_id for r in clean] == ["b" * 64, "a" * 64]
    assert all(r.corruption_type is r.severity is None for r in originals)
    assert (
        recognition_records(
            paired._replace(
                corrupted_images=None,
                corruption_types=[None] * 3,
                severities=[None] * 3,
            ),
            predictions + ["кит"],
            side="original",
        )
        == originals
    )
    with pytest.raises(ValueError):
        source_index(SimpleNamespace(rows=rows + rows))
    with pytest.raises(ValueError):
        source_index(SimpleNamespace(rows=rows + [dict(rows[0], filename="other.png")]))
    with pytest.raises(ValueError):
        source_index(SimpleNamespace(rows=[dict(rows[0], input_sha256="bad")]))
    with pytest.raises(ValueError):
        recognition_records(baseline, predictions)
    with pytest.raises(KeyError):
        recognition_records(baseline, predictions, source_ids={})


def test_record_export(tmp_path, paired):
    result = recognition_records(
        paired._replace(original_images=None), ["кит", " я ", "а\nб"], side="corrupted"
    )
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, iter(result))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == [asdict(r) for r in result]
    assert rows[0] == dict(
        source_id="b" * 64,
        filename="b.png",
        reference="кот",
        prediction="кит",
        char_errors=1,
        word_errors=1,
        reference_chars=3,
        reference_words=1,
        exact_match=False,
        corruption_type="rotation",
        severity="light",
    )
    assert rows[1]["reference"] == " я " and rows[1]["exact_match"]
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(FileExistsError):
        write_jsonl(path, [])


def test_jsonl_published_only_after_generator_finishes(tmp_path, paired):
    path = tmp_path / "результаты.jsonl"
    records = recognition_records(paired, ['"Ё"\nя', " я ", "а\tб"], side="original")

    def generate():
        for record in records:
            yield record
            assert not path.exists()
            assert len(list(tmp_path.iterdir())) == 1

    write_jsonl(path, generate())
    lines = path.read_text(encoding="utf-8").splitlines()
    assert "Ё" in lines[0]
    assert [json.loads(line) for line in lines] == [asdict(r) for r in records]
    assert list(tmp_path.iterdir()) == [path]


def test_empty_jsonl(tmp_path):
    path = tmp_path / "empty.jsonl"
    write_jsonl(path, [])
    assert path.read_bytes() == b""
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("count", [0, 2])
def test_jsonl_generator_failure(tmp_path, paired, count):
    records = recognition_records(paired, paired.texts, side="original")
    failure = RuntimeError("interrupted inference")

    def generate():
        yield from records[:count]
        raise failure

    with pytest.raises(RuntimeError) as error:
        write_jsonl(tmp_path / "predictions.jsonl", generate())
    assert error.value is failure
    assert not list(tmp_path.iterdir())


def test_jsonl_serialization_failure_stops_iteration(tmp_path, paired):
    record = recognition_records(paired, paired.texts, side="original")[0]

    def generate():
        yield record
        yield replace(record, prediction=object())
        pytest.fail("Generator advanced beyond a malformed record")

    with pytest.raises(TypeError, match="JSON serializable"):
        write_jsonl(tmp_path / "predictions.jsonl", generate())
    assert not list(tmp_path.iterdir())


def test_jsonl_existing_file_rejected_before_iteration(tmp_path):
    path = tmp_path / "existing.jsonl"
    path.write_bytes(b"previous run")

    def generate():
        pytest.fail("Existing results must be detected before consuming records")
        yield

    with pytest.raises(FileExistsError):
        write_jsonl(path, generate())
    assert path.read_bytes() == b"previous run"
    assert list(tmp_path.iterdir()) == [path]


def test_jsonl_competing_writer_keeps_its_file(tmp_path, paired):
    path = tmp_path / "predictions.jsonl"
    records = recognition_records(paired, paired.texts, side="original")

    def generate():
        yield records[0]
        assert not path.exists()
        write_jsonl(path, records[1:])
        yield records[1]

    with pytest.raises(FileExistsError):
        write_jsonl(path, generate())
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [asdict(r) for r in records[1:]]
    assert list(tmp_path.iterdir()) == [path]


def test_wrong_batch_or_side(paired):
    with pytest.raises(ValueError, match="prediction"):
        recognition_records(paired, ["а"], side="original")
    with pytest.raises(ValueError, match="side"):
        recognition_records(paired, paired.texts)
    with pytest.raises(ValueError, match="Missing"):
        recognition_records(
            paired._replace(original_images=None), paired.texts, side="original"
        )
    with pytest.raises(ValueError, match="Missing"):
        recognition_records(
            paired._replace(corrupted_images=None), paired.texts, side="corrupted"
        )
    with pytest.raises(ValueError, match="metadata"):
        recognition_records(
            paired._replace(severities=[None] * 3), paired.texts, side="corrupted"
        )


def test_group_counts_and_reset(paired):
    originals = recognition_records(paired, paired.texts, side="original")[:2]
    copies = recognition_records(paired, ["кит", " я ", ""], side="corrupted")
    grouped = GroupedMetrics()
    grouped.update_batch(originals)
    grouped.update_batch(iter(copies))
    result = grouped.compute()
    assert result.original.num_samples == result.original.exact_matches == 2
    assert result.by_variant["rotation", "light"] == compute_metrics("кот", "кит")
    assert result.by_variant["rotation", "heavy"] == compute_metrics(" я ", " я ")
    assert result.by_variant["gaussian_noise", "heavy"] == compute_metrics("кот", "")
    assert result.by_type["rotation"].cer == 1 / 6
    assert result.by_severity["heavy"].cer == 1 / 2
    expected = MetricAccumulator()
    expected.update_batch(
        ["кот", " я ", "кот", " я ", "кот"], ["кот", " я ", "кит", " я ", ""]
    )
    assert result.overall == expected.compute()
    for groups in (result.by_variant, result.by_type, result.by_severity):
        for name in (
            "num_samples",
            "char_errors",
            "word_errors",
            "reference_chars",
            "reference_words",
            "exact_matches",
        ):
            total = getattr(result.original, name) + sum(
                getattr(g, name) for g in groups.values()
            )
            assert total == getattr(result.overall, name)
    grouped.reset()
    assert grouped.compute() == GroupedMetrics().compute()
    for record in reversed(originals + copies):
        grouped.update(record)
    assert grouped.compute() == result


def test_all_variants_and_extensibility(paired):
    example = recognition_records(paired, paired.texts, side="corrupted")[0]
    grouped = GroupedMetrics()
    variants = [*VARIANTS, ("new_defect", "new_level")]
    for kind, level in variants:
        grouped.update(replace(example, corruption_type=kind, severity=level))
    result = grouped.compute()
    assert result.overall.num_samples == len(variants)
    assert set(result.by_variant) == set(variants)
    assert result.original.num_samples == 0
    assert result.by_severity["medium"].num_samples == 4
    assert result.by_type["perspective"].num_samples == 3
    with pytest.raises(ValueError):
        replace(example, severity=None)
