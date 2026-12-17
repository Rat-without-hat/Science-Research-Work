import pytest
import torch

from ml_project.cyrillic_data import LineSample, collate_fn, make_loaders
from ml_project.degradations import CONDITIONS, degrade, degrade_batch
from ml_project.recognition import source_index


@pytest.mark.parametrize("width", [1, 3, 75])
def test_fixed_conditions_keep_geometry_and_range(width):
    original = torch.linspace(0, 1, 32 * width).reshape(1, 32, width)
    snapshot = original.clone()
    for condition in CONDITIONS:
        output = degrade(original, condition, 42)
        assert output.shape == original.shape
        assert output.dtype == torch.float32
        assert torch.equal(output, degrade(original, condition, 42))
        assert 0 <= output.min() <= output.max() <= 1
    assert torch.equal(degrade(original, CONDITIONS[0], 42), snapshot)
    assert torch.equal(original, snapshot)
    assert not torch.equal(
        degrade(original, CONDITIONS[1], 42), degrade(original, CONDITIONS[1], 43)
    )


def test_pairs_are_stable_under_reordering_and_padding():
    lines = [
        LineSample(torch.full((1, 32, w), 0.4), torch.tensor([1]), "Ё", str(w))
        for w in (3, 31)
    ]
    ids = {"3": "short", "31": "long"}
    for settings in (
        {"split": "val", "condition": CONDITIONS[-1]},
        {"split": "train", "epoch": 2},
    ):
        batch = degrade_batch(collate_fn(lines), ids, seed=42, **settings)
        alone = degrade_batch(collate_fn(lines[:1]), ids, seed=42, **settings)
        reversed_batch = degrade_batch(collate_fn(lines[::-1]), ids, seed=42, **settings)
        assert batch.records[0] == alone.records[0] == reversed_batch.records[1]
        assert batch.records[0].reference == "Ё"
        assert torch.equal(batch.images[0, ..., :3], alone.images[0])
        assert torch.equal(batch.images[0], reversed_batch.images[1])
        assert torch.all(batch.images[0, ..., 3:] == 1)


def test_fixed_condition_does_not_depend_on_loader_workers(line_manifests):
    archive, processed = line_manifests
    results = []
    for workers in (0, 1):
        loader = make_loaders(
            archive=archive, processed=processed, splits=("val",),
            batch_size=2, num_workers=workers,
        )["val"]
        ids = source_index(loader.dataset)
        results.extend(
            degrade_batch(batch, ids, split="val", seed=42, condition=CONDITIONS[-1])
            for batch in loader
        )
    assert results[0].records == results[1].records
    assert torch.equal(results[0].images, results[1].images)
