"""Offline regression tests for annotation, batching and loader contracts."""

import csv
import os
from itertools import islice
from pathlib import Path

import pytest
import torch
from PIL import Image

from ml_project.config import SPLITS
from ml_project.cyrillic_audit import read_csv, save_csv
from ml_project.cyrillic_benchmark import benchmark, measure
from ml_project.cyrillic_data import (
    CyrillicDataset,
    TextCodec,
    WidthBucketBatchSampler,
    collate_fn,
    make_loaders,
)
from ml_project.prepare_cyrillic import REVIEW_FILES, prepare_cyrillic
from ml_project.utils import write_json


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    """Build real manifests with odd widths and an exact CTC boundary."""
    archive, docs, out = (tmp_path / d for d in ("archive", "docs", "processed"))
    for split_id, split in enumerate(SPLITS):
        folder = archive / split
        folder.mkdir(parents=True)
        with folder.with_suffix(".tsv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            for i, text in enumerate(["а" * 9, " Аа,  ё! ", "аа", "ё", "А", "а", "!"]):
                name = f"{i}.png"
                image = Image.new("L", (35 + 3 * i, 32), 128)
                image.putpixel((0, 0), 10 * split_id + i)
                image.putpixel((1, 0), 255)
                image.save(folder / name)
                writer.writerow([name, text])
    for name in REVIEW_FILES:
        save_csv(docs / name, [], ("split",))
    prepare_cyrillic(archive, docs, out)
    return {"archive": archive, "processed": out}


def test_codec_uses_explicit_ids(tmp_path: Path) -> None:
    path = tmp_path / "alphabet.json"
    mapping = {"а": 3, "А": 1, " ": 2, "!": 4}
    write_json(path, dict(source="train", blank=0, char_to_id=mapping))
    codec = TextCodec(path)
    assert codec.blank == 0 and codec.num_classes == 5
    assert codec.encode(" Ааа  ! ") == [2, 1, 3, 3, 2, 2, 4, 2]
    assert codec.decode(codec.encode(" Ааа  ! ")) == " Ааа  ! "
    assert codec.decode(codec.encode("")) == ""
    with pytest.raises(ValueError, match="Unknown character"):
        codec.encode("Ё")
    for seq in ([0], [-1], [5], [1.5], torch.ones(1, 1)):
        with pytest.raises(ValueError):
            codec.decode(seq)


@pytest.mark.parametrize(
    "change",
    [
        {"blank": 1},
        {"blank": False},
        {"source": "val"},
        {"char_to_id": {}},
        {"char_to_id": {"а": 0}},
        {"char_to_id": {"а": 1, "А": 1}},
        {"char_to_id": {"а": 2}},
        {"char_to_id": {"аа": 1}},
    ],
)
def test_invalid_alphabet(tmp_path: Path, change: dict) -> None:
    path = tmp_path / "alphabet.json"
    write_json(path, dict(source="train", blank=0, char_to_id={"а": 1}) | change)
    with pytest.raises(ValueError, match="alphabet"):
        TextCodec(path)


def test_lazy_image_integrity_and_normalization(paths: dict) -> None:
    path = paths["archive"] / "train/1.png"
    path.write_bytes(b"modified")
    dataset = CyrillicDataset("train", **paths)
    assert len(dataset) == 7
    sample = dataset[0]
    assert sample.image.shape == (1, 32, 35)
    assert sample.image.dtype == torch.float32
    assert sample.image[0, 0, :3].tolist() == pytest.approx([0, 1, 128 / 255])
    assert sample.target.dtype == torch.long
    assert dataset.codec.decode(sample.target) == sample.text == "а" * 9
    with pytest.raises(ValueError, match="Source changed"):
        dataset[1]


@pytest.mark.parametrize(
    "change",
    [
        {"split": "test"},
        {"reason": "exact_duplicate"},
        {"input_height": "64"},
        {"steps": "18"},
        {"chars": "8"},
        {"repeats": "7"},
        {"ctc_min": "16"},
        {"input_width": "33", "steps": "16"},
    ],
)
def test_inconsistent_manifest(paths: dict, change: dict) -> None:
    path = paths["processed"] / "train.csv"
    rows = read_csv(path)
    rows[0].update(change)
    save_csv(path, rows)
    with pytest.raises(ValueError, match="Invalid manifest row"):
        CyrillicDataset("train", **paths)


def test_invalid_inputs(paths: dict) -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        CyrillicDataset("excluded", **paths)
    with pytest.raises(ValueError, match="Empty batch"):
        collate_fn([])
    with pytest.raises(ValueError):
        make_loaders(batch_size=0, **paths)
    with pytest.raises(ValueError):
        make_loaders(num_workers=-1, **paths)
    save_csv(paths["processed"] / "val.csv", [], ("split",))
    with pytest.raises(ValueError, match="Empty manifest"):
        CyrillicDataset("val", **paths)


def test_right_padding_and_ctc(paths: dict) -> None:
    dataset = CyrillicDataset("train", **paths)
    first, second = dataset[0], dataset[1]
    batch = collate_fn([first, second])
    assert batch.images.shape == (2, 1, 32, 38)
    assert torch.equal(batch.images[0, :, :, :35], first.image)
    assert (batch.images[0, :, :, 35:] == 1).all()
    assert torch.equal(batch.images[1], second.image)
    assert batch.widths.tolist() == [35, 38]
    assert batch.input_lengths.tolist() == [17, 19]
    assert batch.target_lengths.tolist() == [9, 9]
    assert batch.input_lengths.dtype == batch.target_lengths.dtype == torch.long
    assert batch.texts == ["а" * 9, " Аа,  ё! "]
    assert torch.equal(batch.targets, torch.cat([first.target, second.target]))
    assert batch.targets.min() > dataset.codec.blank
    single = collate_fn([first])
    assert single.images.shape == (1, 1, 32, 35)

    logits = torch.zeros(19, 2, dataset.codec.num_classes, requires_grad=True)
    criterion = torch.nn.CTCLoss(blank=0, reduction="none", zero_infinity=False)
    log_probs = logits.log_softmax(2)
    losses = criterion(
        log_probs, batch.targets, batch.input_lengths, batch.target_lengths
    )
    assert losses.shape == (2,) and torch.isfinite(losses).all()
    losses.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[17:, 0] == 0).all()
    # Nine equal labels need seventeen steps, even in a wider batch.
    short = criterion(
        log_probs, batch.targets, torch.tensor([16, 19]), batch.target_lengths
    )
    assert torch.isinf(short[0]) and torch.isfinite(short[1])


@pytest.mark.parametrize("bucketing", [False, True])
def test_loader_order_and_coverage(paths: dict, bucketing: bool) -> None:
    def order(loader):
        return [name for batch in loader for name in batch.filenames]

    expected = [f"{i}.png" for i in range(7)]
    options = dict(batch_size=3, bucketing=bucketing, **paths)
    loaders = make_loaders(seed=42, **options)
    same = make_loaders(seed=42, **options)
    assert tuple(loaders) == SPLITS
    assert [len(b.texts) for b in loaders["val"]] == [3, 3, 1]
    for split in ("val", "test"):
        assert order(loaders[split]) == order(loaders[split]) == expected
    epoch = order(loaders["train"])
    assert sorted(epoch) == expected
    assert epoch != expected
    assert epoch == order(same["train"])
    if bucketing:
        for train in (loaders["train"], same["train"]):
            assert order(train) == epoch
            train.batch_sampler.set_epoch(1)
    assert epoch != order(loaders["train"]) == order(same["train"])
    assert epoch != order(make_loaders(seed=8, **options)["train"])


def test_diagnostic_reads_do_not_advance_loader(paths: dict) -> None:
    loader = make_loaders(batch_size=2, seed=13, **paths)["train"]
    sampler = loader.batch_sampler
    sampler.set_epoch(8)
    expected = list(sampler)
    assert len(loader) == len(expected)
    active = iter(loader)
    first = next(active)
    assert first.filenames == next(iter(loader)).filenames
    names = [first.filenames] + [batch.filenames for batch in active]
    assert names == [[f"{i}.png" for i in batch] for batch in expected]
    assert [batch.filenames for batch in loader] == names
    assert sampler.epoch == 8


@pytest.mark.parametrize("consumed", [0, 2, 4])
def test_resume_from_checkpoint(paths: dict, tmp_path: Path, consumed: int) -> None:
    config = dict(batch_size=2, bucket_size_multiplier=2, seed=17)
    loader = make_loaders(**paths, **config)["train"]
    loader.batch_sampler.set_epoch(23)
    cursor = iter(loader)
    for _ in range(consumed):
        next(cursor)
    path = tmp_path / "checkpoint.pt"
    torch.save(
        dict(config=config, epoch=loader.batch_sampler.epoch, batches_done=consumed),
        path,
    )
    expected = [batch.filenames for batch in cursor]
    loader.batch_sampler.set_epoch(24)
    following = [batch.filenames for batch in loader]

    state = torch.load(path, weights_only=True)
    restored = make_loaders(**paths, **state["config"])["train"]
    restored.batch_sampler.set_epoch(state["epoch"])
    remaining = islice(restored, state["batches_done"], None)
    assert [batch.filenames for batch in remaining] == expected
    restored.batch_sampler.set_epoch(state["epoch"] + 1)
    assert [batch.filenames for batch in restored] == following


def test_sampler_reads_only_manifest_widths(paths: dict) -> None:
    loaders = make_loaders(
        processed=paths["processed"],
        archive=paths["archive"] / "missing",
        batch_size=3,
        bucket_size_multiplier=2,
    )
    for loader in loaders.values():
        sampler = loader.batch_sampler
        assert isinstance(sampler, WidthBucketBatchSampler)
        assert sampler.widths == (35, 38, 41, 44, 47, 50, 53)
        assert sampler.bucket_size == 6
        assert len(list(sampler)) == len(loader) == 3


def test_benchmark_runs_both_orders(paths: dict, monkeypatch: pytest.MonkeyPatch):
    def synthetic_loaders(**kwargs):
        return make_loaders(**paths, **kwargs)

    monkeypatch.setattr("ml_project.cyrillic_benchmark.make_loaders", synthetic_loaders)
    results = list(benchmark())
    modes = ["plain", 5, 10, 20, 50, 100]
    assert [r["multiplier"] for r in results if r["split"] == "train"] == (
        modes + modes[::-1]
    )
    assert [r["split"] for r in results] == list(SPLITS) * 12
    assert all(r["seconds"] >= 0 and r["rows"] == 7 for r in results)


@pytest.mark.parametrize("split", ["val", "test"])
def test_restore_manifest_order_and_measure_padding(paths: dict, split: str) -> None:
    path = paths["processed"] / f"{split}.csv"
    rows = read_csv(path)
    mixed = [rows[i] for i in (0, 6, 1, 5, 2, 4, 3)]
    save_csv(path, mixed)
    plain = make_loaders(batch_size=2, bucketing=False, **paths)[split]
    grouped = make_loaders(batch_size=2, **paths)[split]
    assert [name for b in plain for name in b.filenames] == [
        r["filename"] for r in mixed
    ]
    results = {}
    for batch in grouped:
        targets = batch.targets.split(batch.target_lengths.tolist())
        for name, ids in zip(batch.filenames, targets, strict=True):
            results[name] = grouped.dataset.codec.decode(ids)
    assert list(results) == [r["filename"] for r in rows]
    assert [results[r["filename"]] for r in mixed] == [r["text"] for r in mixed]
    before, after = measure(plain), measure(grouped)
    assert before["rows"] == after["rows"] == len(rows)
    assert before["useful_pixels"] == after["useful_pixels"] == 32 * 308
    assert after["pixels"] == 32 * (2 * (38 + 44 + 50) + 53)
    assert after["padding_pct"] == pytest.approx(100 * 9 / 317, abs=0.0001)
    assert after["pixels"] < before["pixels"]


@pytest.mark.skipif(
    os.environ.get("RUN_CYRILLIC_FULL") != "1",
    reason="Worker processes require PyTorch shared memory support",
)
def test_worker_preserves_order(paths: dict) -> None:
    loaders = make_loaders(batch_size=3, num_workers=1, **paths)
    assert loaders["test"].num_workers == 1
    # Fail promptly if the runtime blocks shared memory transfers.
    loaders["test"].timeout = 30
    names = [name for batch in loaders["test"] for name in batch.filenames]
    assert names == [f"{i}.png" for i in range(7)]

    train = loaders["train"]
    train.timeout = 30
    train.batch_sampler.set_epoch(5)
    expected = [[f"{i}.png" for i in batch] for batch in train.batch_sampler]
    assert next(iter(train)).filenames == expected[0]
    assert [batch.filenames for batch in train] == expected
    assert train.batch_sampler.epoch == 5
