"""Offline schema-1 fixtures, integrity checks and paired loader regressions."""

import hashlib
import json
import math
import os
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random

import pytest
import torch
from PIL import Image

from ml_project.cyrillic_audit import read_csv, save_csv
from ml_project.cyrillic_data import WidthBucketBatchSampler
from ml_project.paired_data import (
    PairedCyrillicDataset,
    make_paired_loader,
    paired_collate_fn,
)
from ml_project.utils import write_json

LEVELS = dict(
    rotation=[0.5, 1, 2],
    perspective=[0.01, 0.02, 0.03],
    gaussian_blur=[0.5, 1, 1.5],
    gaussian_noise=[0.02, 0.05, 0.15],
)
SEVERITIES = ("light", "medium", "heavy")
VARIANTS = list(product(LEVELS, SEVERITIES))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local_seed(uid, key):
    return int(digest(f"17:{uid}:{key}".encode())[:16], 16) // 2


def save_image(root, path, width, pixel):
    image = Image.new("L", (width, 32), 128)
    image.putpixel((0, 0), pixel)
    image.putpixel((1, 0), 255)
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    image.save(root / path)
    return digest(image.tobytes())


def build(root, mode="full", split="val", filenames=None):
    """Make distinct pixel markers per source and variant, without a generator."""
    processed = root / "processed"
    processed.mkdir()
    write_json(
        processed / "alphabet.json",
        dict(source="train", blank=0, char_to_id={"а": 1, "Б": 2, ",": 3, " ": 4}),
    )
    sources, rows = [], []
    for i, width in enumerate((35, 40, 37, 46, 41)):
        name = f"{i}.png"
        text = "а" * 9 if not i else " Б, а "
        uid = save_image(root, f"{split}/temp.png", width, i)
        original = f"{split}/original/{uid}.png"
        (root / original).parent.mkdir(exist_ok=True)
        (root / split / "temp.png").rename(root / original)
        ref = dict(
            filename=name,
            text=text,
            line=i + 1,
            rotation="cw",
            split=split,
            input_height=32,
            input_width=width,
            file_sha256=digest(name.encode()),
            input_sha256=uid,
            chars=len(text),
            repeats=0 if i else 8,
            ctc_min=len(text) if i else 17,
            steps=width // 2,
        )
        sources.append(dict(**ref, reason="", check_text=0))
        if filenames and name not in filenames:
            continue
        variants = VARIANTS
        if mode == "single":
            variants = [VARIANTS[-1]]
        elif mode == "random":
            variants = [Random(local_seed(uid, "choice")).choice(VARIANTS)]
        for kind, severity in variants:
            subdir = f"{kind}/{severity}/" if mode == "full" else ""
            path = f"{split}/corrupted/{subdir}{uid}.png"
            pixel = 20 * (i + 1) + VARIANTS.index((kind, severity))
            value = LEVELS[kind][SEVERITIES.index(severity)]
            corners = [[0, 0], [width, 0], [width, 32], [0, 32]]
            geometry = dict(fill=255, interpolation="bilinear")
            parameters = {
                "rotation": dict(**geometry, angle=value, scale=0.98),
                "perspective": dict(**geometry, startpoints=corners, endpoints=corners),
                "gaussian_blur": dict(
                    sigma=value, kernel_size=[2 * math.ceil(3 * value) + 1] * 2
                ),
                "gaussian_noise": dict(sigma=value, mean=0, seed=local_seed(uid, kind)),
            }
            rows.append(
                dict(
                    **ref,
                    source_id=uid,
                    original_path=original,
                    corrupted_path=path,
                    width=width,
                    height=32,
                    corruption_type=kind,
                    severity=severity,
                    seed=local_seed(uid, kind),
                    requested_value=value,
                    limited=0,
                    unchanged=0,
                    parameters=json.dumps(parameters[kind]),
                    original_sha256=uid,
                    corrupted_sha256=save_image(root, path, width, pixel),
                )
            )
    save_csv(processed / f"{split}.csv", sources)
    manifest = root / split / "manifest.csv"
    save_csv(manifest, rows)
    write_json(
        root / "config.json",
        dict(
            schema=1,
            fill=255,
            mode=mode,
            seed=17,
            splits=[split],
            filenames=filenames,
            levels=LEVELS,
            corruption="gaussian_noise" if mode == "single" else None,
            severity="heavy" if mode == "single" else None,
            preprocessing=dict(
                mode="L",
                dtype="uint8",
                height=32,
                stride=2,
                padding=False,
                normalization=False,
            ),
            source_sha256={p.name: digest(p.read_bytes()) for p in processed.iterdir()},
        ),
    )
    count = len(filenames or sources)
    write_json(
        root / "report.json",
        dict(
            status="complete",
            error_count=0,
            errors=[],
            processed=count,
            source_images=count,
            copies=len(rows),
            distribution=Counter(
                f"{split}/{r['corruption_type']}/{r['severity']}" for r in rows
            ),
            manifest_sha256={split: digest(manifest.read_bytes())},
        ),
    )
    return dict(root=root, processed=processed, split=split)


@pytest.fixture
def run(tmp_path):
    return build(tmp_path)


def update(path, **changes):
    write_json(path, json.loads(path.read_text()) | changes)


def rewrite(run, rows):
    root = run["root"]
    path = root / "val/manifest.csv"
    save_csv(path, rows)
    update(root / "report.json", manifest_sha256={"val": digest(path.read_bytes())})


@pytest.mark.parametrize("mode", ["single", "random", "full"])
def test_generation_modes_and_subset(tmp_path, mode):
    options = build(tmp_path, mode, filenames=["0.png", "3.png"])
    data = PairedCyrillicDataset(**options)
    assert len(data) == (24 if mode == "full" else 2)
    assert {r.filename for r in data.rows} == {"0.png", "3.png"}
    for i in range(len(data)):
        s = data[i]
        assert s.original.shape == s.corrupted.shape == (1, 32, data.rows[i].width)
        assert s.original.dtype == s.corrupted.dtype == torch.float32
        assert data.codec.decode(s.target) == s.text
        assert s.target.dtype == torch.long and s.target.min() > data.codec.blank
        assert digest((s.original * 255).byte().numpy().tobytes()) == s.source_id
    assert data[0].original[0, 0, :3].tolist() == pytest.approx([0, 1, 128 / 255])
    assert data[-1].target.tolist() == [4, 2, 3, 4, 1, 4]
    if mode == "single":
        with pytest.raises(ValueError, match="No matching"):
            PairedCyrillicDataset(**options, severity="medium")
    if mode == "random":
        rows = read_csv(tmp_path / "val/manifest.csv")
        rows[0]["severity"] = "medium" if rows[0]["severity"] == "light" else "light"
        rewrite(options, rows)
        with pytest.raises(ValueError, match="unexpected variant"):
            PairedCyrillicDataset(**options)


def test_filters_before_io_and_unique_originals(run, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("PNG was opened during metadata selection")

    monkeypatch.setattr(Image, "open", forbidden)
    data = PairedCyrillicDataset(**run)
    assert len(data) == 60
    assert len(PairedCyrillicDataset(**run, corruption_type="gaussian_noise")) == 15
    assert len(PairedCyrillicDataset(**run, severity="medium")) == 20
    ids = {data.rows[0].source_id, data.rows[-1].source_id}
    filtered = PairedCyrillicDataset(
        **run, corruption_type="gaussian_noise", severity="heavy", source_ids=ids
    )
    assert len(filtered) == 2 and {r.source_id for r in filtered.rows} == ids
    for extra in ({}, {"severity": "heavy"}):
        original = PairedCyrillicDataset(**run, mode="original", **extra)
        assert len(original) == len({r.source_id for r in original.rows}) == 5


@pytest.mark.parametrize(
    "mode,missing", [("original", "corrupted"), ("corrupted", "original")]
)
def test_lazy_independent_sides(run, mode, missing):
    row = read_csv(run["root"] / "val/manifest.csv")[0]
    (run["root"] / row[f"{missing}_path"]).unlink()
    loader = make_paired_loader(**run, mode=mode, batch_size=1)
    sample = loader.dataset[0]
    assert getattr(sample, missing) is None
    assert (sample.corruption_type is None) == (mode == "original")
    batch = next(iter(loader))
    assert getattr(batch, f"{missing}_images") is None
    assert torch.equal(getattr(batch, f"{mode}_images")[0], getattr(sample, mode))
    assert batch.valid_mask().all()
    assert batch.source_ids == [sample.source_id]
    paired = PairedCyrillicDataset(**run)
    with pytest.raises(FileNotFoundError, match=missing):
        paired[0]


@pytest.mark.parametrize(
    "bad",
    [
        {"mode": "random"},
        {"severity": "Heavy"},
        {"corruption_type": "noise"},
        {"source_ids": []},
        {"source_ids": ["bad"]},
        {"source_ids": "0" * 64},
        {"source_ids": ["0" * 64]},
        {"split": "excluded"},
    ],
)
def test_bad_filters(run, bad):
    with pytest.raises(ValueError):
        PairedCyrillicDataset(**(run | bad))


@pytest.mark.parametrize("file", ["report.json", "config.json", "val/manifest.csv"])
def test_required_files(run, file):
    (run["root"] / file).unlink()
    with pytest.raises(FileNotFoundError):
        PairedCyrillicDataset(**run)


@pytest.mark.parametrize(
    "file,change",
    [
        ("report.json", dict(status="incomplete")),
        ("report.json", dict(copies=59)),
        ("report.json", dict(manifest_sha256={"val": "0" * 64})),
        ("config.json", dict(schema=2)),
        ("config.json", dict(splits=["train"])),
        ("config.json", dict(levels={})),
        ("config.json", dict(seed=2)),
        ("config.json", dict(source_sha256={"val.csv": "0" * 64})),
        ("config.json", dict(filenames=["unknown.png"])),
    ],
)
def test_run_metadata(run, file, change):
    update(run["root"] / file, **change)
    with pytest.raises(ValueError):
        PairedCyrillicDataset(**run)


@pytest.mark.parametrize(
    "change",
    [
        {"filename": "1.png"},
        {"text": "а"},
        {"split": "test"},
        {"rotation": "keep"},
        {"steps": 15},
        {"repeats": 0},
        {"ctc_min": 12},
        {"input_width": 33},
        {"height": 31},
        {"corruption_type": "other"},
        {"severity": "strong"},
        {"source_id": "0" * 64},
        {"corrupted_sha256": "bad"},
        {"original_sha256": "f" * 64},
        {"file_sha256": "0" * 64},
        {"input_sha256": "0" * 64},
        {"parameters": "["},
        {"requested_value": 0.1},
        {"original_path": "../outside.png"},
        {"corrupted_path": "/tmp/test.png"},
    ],
)
def test_invalid_record_outside_filter(run, change):
    rows = read_csv(run["root"] / "val/manifest.csv")
    rows[0].update(change)
    rewrite(run, rows)
    with pytest.raises(ValueError, match=r"manifest.csv:2"):
        PairedCyrillicDataset(**run, severity="heavy")


@pytest.mark.parametrize("case", ["missing", "duplicate", "column", "source"])
def test_exact_coverage(run, case):
    rows = read_csv(run["root"] / "val/manifest.csv")
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows[-1] = rows[-2]
    elif case == "column":
        for row in rows:
            del row["seed"]
    else:
        rows = rows[12:]
    rewrite(run, rows)
    with pytest.raises(ValueError, match="Missing|Duplicate"):
        PairedCyrillicDataset(**run, mode="original")


@pytest.mark.parametrize("change", [dict(text="ё" * 9), dict(steps=16, input_width=33)])
def test_bad_reference(run, change):
    path = run["processed"] / "val.csv"
    rows = read_csv(path)
    rows[0].update(change)
    save_csv(path, rows)
    update(
        run["root"] / "config.json",
        source_sha256={"val.csv": digest(path.read_bytes())},
    )
    with pytest.raises(ValueError, match="0.png"):
        PairedCyrillicDataset(**run)


@pytest.mark.parametrize("damage", ["bytes", "size", "hash", "mode", "symlink"])
@pytest.mark.parametrize("side", ["original", "corrupted"])
def test_bad_png_on_access(run, damage, side):
    data = PairedCyrillicDataset(**run)
    path = run["root"] / getattr(data.rows[0], f"{side}_path")
    if damage == "bytes":
        path.write_bytes(b"bad")
    elif damage == "symlink":
        target = path.rename(run["root"] / "redirect.png")
        path.symlink_to(target)
    else:
        Image.new(
            "RGB" if damage == "mode" else "L", (34 if damage == "size" else 35, 32)
        ).save(path)
    with pytest.raises(ValueError, match=data.rows[0].source_id):
        data[0]


def test_batch_alignment_padding_ctc_and_mask(run):
    data = PairedCyrillicDataset(**run)
    samples = [data[14], data[0]]
    batch = paired_collate_fn(samples)
    assert batch.widths.tolist() == [40, 35]
    assert batch.input_lengths.tolist() == [20, 17]
    assert batch.target_lengths.tolist() == [6, 9]
    assert torch.equal(batch.targets, torch.cat([s.target for s in samples]))
    assert batch.texts == [" Б, а ", "а" * 9] and batch.filenames == ["1.png", "0.png"]
    assert batch.source_ids == [s.source_id for s in samples]
    assert batch.corruption_types == ["rotation", "rotation"]
    assert batch.severities == ["heavy", "light"]
    valid = batch.valid_mask(device="cpu")
    assert valid.shape == (2, 1, 32, 40) and valid.dtype == torch.bool
    assert valid[0].all() and valid[1, ..., :35].all() and not valid[1, ..., 35:].any()
    for side in ("original", "corrupted"):
        images = getattr(batch, f"{side}_images")
        assert images.shape == valid.shape
        assert (images[~valid] == 1).all()
        for i, sample in enumerate(samples):
            assert torch.equal(images[i, ..., : batch.widths[i]], getattr(sample, side))
    with pytest.raises(ValueError):
        paired_collate_fn([])
    with pytest.raises(ValueError):
        paired_collate_fn([samples[0], samples[1]._replace(original=None)])
    with pytest.raises(ValueError):
        paired_collate_fn([samples[0]._replace(corrupted=samples[1].corrupted)])


@pytest.mark.parametrize("split", ["train", "val", "test"])
@pytest.mark.parametrize("bucketing", [True, False])
def test_epoch_coverage_and_reproducibility(tmp_path, split, bucketing):
    options = dict(
        **build(tmp_path, split=split),
        bucketing=bucketing,
        batch_size=7,
        bucket_size_multiplier=3,
        seed=23,
    )
    loader = make_paired_loader(**options)
    same = make_paired_loader(**options)
    assert isinstance(loader.batch_sampler, WidthBucketBatchSampler) == bucketing
    expected = [
        (r.source_id, r.corruption_type, r.severity) for r in loader.dataset.rows
    ]

    def order(loader):
        keys = []
        sizes = []
        for batch in loader:
            sizes.append(len(batch.texts))
            for i, key in enumerate(
                zip(
                    batch.source_ids,
                    batch.corruption_types,
                    batch.severities,
                    strict=True,
                )
            ):
                source = int(Path(batch.filenames[i]).stem)
                assert round(batch.original_images[i, 0, 0, 0].item() * 255) == source
                marker = 20 * (source + 1) + VARIANTS.index(key[1:])
                assert round(batch.corrupted_images[i, 0, 0, 0].item() * 255) == marker
                keys.append(key)
        assert sorted(sizes) == [4] + [7] * 8
        assert Counter(keys) == Counter(expected)
        return keys

    first = order(loader)
    assert first == order(same)
    if bucketing:
        assert first == order(loader)
        for obj in (loader, same):
            obj.batch_sampler.set_epoch(5)
    elif split != "train":
        assert first == expected
    second = order(loader)
    assert second == order(same)
    assert (first != second) == (split == "train")


@pytest.mark.skipif(
    os.environ.get("RUN_CYRILLIC_FULL") != "1",
    reason="Worker processes require PyTorch shared memory support",
)
def test_paired_worker(run):
    loader = make_paired_loader(**run, batch_size=7, num_workers=1)
    loader.timeout = 30
    for indices, batch in zip(loader.batch_sampler, loader, strict=True):
        expected = paired_collate_fn([loader.dataset[i] for i in indices])
        assert torch.equal(batch.original_images, expected.original_images)
        assert torch.equal(batch.corrupted_images, expected.corrupted_images)
        assert batch.source_ids == expected.source_ids
        assert batch.severities == expected.severities


def test_multi_split_report_uses_local_counts(run):
    root = run["root"]
    config = json.loads((root / "config.json").read_text())
    report = json.loads((root / "report.json").read_text())
    update(
        root / "config.json",
        splits=["train", "val"],
        source_sha256={**config["source_sha256"], "train.csv": "a" * 64},
    )
    distribution = report["distribution"]
    distribution.update({k.replace("val/", "train/"): 10 for k in distribution})
    update(
        root / "report.json",
        source_images=15,
        processed=15,
        copies=180,
        distribution=distribution,
        manifest_sha256={**report["manifest_sha256"], "train": "b" * 64},
    )
    assert len(PairedCyrillicDataset(**run)) == 60


def test_empty_manifest(run):
    path = run["root"] / "val/manifest.csv"
    save_csv(path, [], tuple(read_csv(path)[0]))
    update(
        run["root"] / "report.json", manifest_sha256={"val": digest(path.read_bytes())}
    )
    with pytest.raises(ValueError, match="Missing variant"):
        PairedCyrillicDataset(**run)


def test_paired_benchmark(run, monkeypatch):
    from functools import partial
    from ml_project import cyrillic_benchmark as benchmark
    from ml_project.cyrillic_data import CyrillicDataset

    monkeypatch.setattr(
        benchmark,
        "PairedCyrillicDataset",
        partial(PairedCyrillicDataset, processed=run["processed"]),
    )
    monkeypatch.setattr(
        benchmark,
        "CyrillicDataset",
        partial(CyrillicDataset, processed=run["processed"]),
    )
    sources = read_csv(run["processed"] / "val.csv")

    def fake_archive_read(archive, row):
        return Image.new("L", (int(row["input_width"]), 32))

    monkeypatch.setattr("ml_project.cyrillic_data.load_line", fake_archive_read)
    results = list(benchmark.benchmark_paired(run["root"]))
    assert len(results) == 16
    assert len({r["padding_pct"] for r in results}) == 1
    for result in results:
        assert result["examples"] == len(sources)
        assert result["images"] == len(sources) * (
            2 if result["mode"] == "paired" else 1
        )
        assert result["batches"] == 1
        assert result["examples_per_s"] > 0
