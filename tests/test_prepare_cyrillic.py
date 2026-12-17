"""Synthetic manifest preparation and rejection cases, without external data."""

import csv
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from ml_project.config import SPLITS
from ml_project.cyrillic_audit import read_csv, save_csv
from ml_project.prepare_cyrillic import (
    REVIEW_FILES,
    load_line,
    prepare_cyrillic,
    training_pixels,
)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _add(folder: Path, name: str, text: str, value: int, size=(40, 32)) -> Path:
    path = folder / name
    image = Image.new("L", size, 255)
    image.putpixel((0, 0), value)
    image.save(path)
    with folder.with_suffix(".tsv").open("a", encoding="utf-8", newline="") as file:
        csv.writer(file, delimiter="\t").writerow([name, text])
    return path


def _review(path, rotation, flag=0):
    return dict(
        split=path.parent.name,
        filename=path.name,
        rotation=rotation,
        check_text=flag,
        file_sha256=_sha(path.read_bytes()),
    )


@pytest.fixture
def dataset(tmp_path):
    archive, docs, out = (tmp_path / name for name in ("archive", "docs", "output"))
    for i, split in enumerate(SPLITS):
        folder = archive / split
        folder.mkdir(parents=True)
        _add(folder, "base.png", " Аа ", 10 + i)
    for name in REVIEW_FILES:
        save_csv(docs / name, [], ("split",))
    return archive, docs, out


def test_reproducibility_and_integrity(dataset):
    archive, docs, out = dataset
    before = {p: p.read_bytes() for p in archive.rglob("*") if p.is_file()}
    report = prepare_cyrillic(*dataset)
    assert report == prepare_cyrillic(*dataset, verify=True)
    stats = report["train_pixels"]
    assert stats["pixels"] == 40 * 32
    assert stats["mean_255"] == pytest.approx((1279 * 255 + 10) / 1280)
    assert stats["std_255"] == pytest.approx(245 * 1279**0.5 / 1280)
    with pytest.raises(ValueError, match="training records"):
        training_pixels(archive, out / "val.csv")
    alphabet = json.loads((out / "alphabet.json").read_text(encoding="utf-8"))
    assert alphabet["blank"] == 0 and alphabet["char_to_id"] == {" ": 1, "А": 2, "а": 3}
    assert read_csv(out / "train.csv")[0]["text"] == " Аа "
    assert not read_csv(out / "excluded.csv")
    with pytest.raises(FileExistsError):
        prepare_cyrillic(*dataset)
    with pytest.raises(ValueError, match="outside"):
        prepare_cyrillic(archive, docs, archive / "processed")
    (out / "val.csv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Manifest mismatch"):
        prepare_cyrillic(*dataset, verify=True)
    assert (out / "val.csv").read_bytes() == b"bad"
    assert before == {p: p.read_bytes() for p in archive.rglob("*") if p.is_file()}


def test_duplicates_conflicts_and_explicit_selection(dataset):
    archive, docs, out = dataset
    folder = archive / "train"
    _add(folder, "copy.png", " Аа ", 10)
    _add(folder, "conflict.png", "аа", 51)
    _add(folder, "alternative.png", "аА", 51)
    _add(folder, "other.png", "аа", 52)
    _add(folder, "unknown.png", "АА", 52)
    with Image.open(folder / "conflict.png") as im:
        digest = _sha(im.convert("RGB").tobytes())
    review = dict(
        split="train",
        pixel_sha256=digest,
        file_a="conflict.png",
        text_a="аа",
        file_b="alternative.png",
        text_b="аА",
        keep="alternative.png",
        evidence="Visible case",
    )
    save_csv(docs / REVIEW_FILES[1], [review])
    info = prepare_cyrillic(*dataset)["splits"]["train"]
    assert info["before"]["conflict_groups"] == 2
    assert info["after"]["duplicate_groups"] == 0
    assert info["excluded"] == dict(
        exact_duplicate=1, rejected_label=1, ambiguous_conflict=2
    )
    assert [r["filename"] for r in read_csv(out / "train.csv")] == [
        "base.png",
        "alternative.png",
    ]
    excluded = read_csv(out / "excluded.csv")
    assert [r["representative"] for r in excluded] == [
        "base.png",
        "alternative.png",
        "",
        "",
    ]
    save_csv(docs / REVIEW_FILES[1], [dict(review, text_a="аа ")])
    with pytest.raises(ValueError, match="conflict decision"):
        prepare_cyrillic(*dataset, verify=True)


@pytest.mark.parametrize("rotation,corner", [("cw", (39, 0)), ("ccw", (0, 31))])
def test_review_rotations_and_replay(dataset, rotation, corner):
    archive, docs, out = dataset
    path = _add(archive / "train", "turn.png", "Аа", 55, (32, 40))
    save_csv(docs / REVIEW_FILES[0], [_review(path, rotation)])
    prepare_cyrillic(*dataset)
    row = read_csv(out / "train.csv")[1]
    result = load_line(archive, row)
    assert result.mode == "L" and result.size == (40, 32)
    assert result.getpixel(corner) == 55
    with pytest.raises(ValueError, match="Transformed"):
        load_line(archive, dict(row, input_sha256="bad"))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source changed"):
        load_line(archive, row)


def test_quarantine_and_repeat_boundary(dataset):
    archive, docs, out = dataset
    review = []
    for i, (rotation, flag) in enumerate(
        [("uncertain", 1), ("cw", 1), ("keep", 0), ("keep", 0)]
    ):
        path = _add(
            archive / "train", f"p{i}.png", "аа", 30 + i, (6 if i == 3 else 5, 32)
        )
        review.append(_review(path, rotation, flag))
    save_csv(docs / REVIEW_FILES[0], review)
    prepare_cyrillic(*dataset)
    row = read_csv(out / "train.csv")[1]
    assert row["steps"] == row["ctc_min"] == "3" and row["margin"] == "0"
    excluded = read_csv(out / "excluded.csv")
    assert [r["reason"] for r in excluded] == [
        "uncertain_orientation",
        "suspect_annotation",
        "ctc_short",
    ]
    with pytest.raises(ValueError, match="accepted"):
        load_line(archive, excluded[0])


def test_missing_or_stale_review_fails_closed(dataset):
    archive, docs, out = dataset
    path = _add(archive / "train", "a.png", "а", 5, (15, 32))
    with pytest.raises(ValueError, match="Portrait review"):
        prepare_cyrillic(*dataset)
    save_csv(docs / REVIEW_FILES[0], [dict(_review(path, "cw"), file_sha256="bad")])
    with pytest.raises(ValueError, match="Stale orientation"):
        prepare_cyrillic(*dataset)
    assert not out.exists()


def test_not_in_train_alphabet(dataset):
    archive, _, out = dataset
    _add(archive / "val", "unknown.png", "ё", 80)
    with pytest.raises(ValueError, match="Unseen characters"):
        prepare_cyrillic(*dataset)
    assert not out.exists()


def test_cross_split_leakage(dataset):
    archive, _, out = dataset
    _add(archive / "test", "copy.png", "а", 10)
    with pytest.raises(ValueError, match="Cross-split"):
        prepare_cyrillic(*dataset)
    assert not out.exists()


def test_grayscale_collision(dataset):
    archive, _, out = dataset
    path = _add(archive / "test", "same_gray.png", "а", 10)
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    rgb.putpixel((0, 0), (11, 10, 10))
    rgb.save(path)
    with pytest.raises(ValueError, match="after preprocessing"):
        prepare_cyrillic(*dataset)
    assert not out.exists()
