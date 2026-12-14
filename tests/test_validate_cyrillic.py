"""Offline tests for the Cyrillic Handwriting Dataset validator."""

from pathlib import Path

import pytest
from PIL import Image

from ml_project.validate_cyrillic import SplitReport, validate_dataset


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """Create one annotated image per split using the same filename in both."""
    for split in ("train", "test"):
        folder = tmp_path / split
        folder.mkdir()
        image = Image.new("L", (16, 16), 255)
        image.putpixel((8, 8), 0)
        image.save(folder / "word.png")
        (tmp_path / f"{split}.tsv").write_text(
            'word.png\t"Два слова"', encoding="utf-8-sig"
        )
    return tmp_path


def test_valid_dataset(archive: Path) -> None:
    (archive / "train/.DS_Store").touch()
    reports = validate_dataset(archive)
    assert set(reports) == {"train", "test"}
    for report in reports.values():
        assert report == SplitReport(images=1, readable=1, annotations=1)


def test_equal_counts_with_mismatched_names(archive: Path) -> None:
    (archive / "train.tsv").write_text("other.png\tтекст\n", encoding="utf-8")
    reports = validate_dataset(archive)
    errors = reports["train"].errors
    assert len(errors) == 2
    assert "word.png: missing annotation" in errors[0]
    assert "train.tsv:1: missing image other.png" in errors[1]
    assert not reports["test"].errors


def test_invalid_rows_do_not_hide_later_errors(archive: Path) -> None:
    (archive / "test.tsv").write_bytes(
        b'bad\n\tlabel\nextra\ta\tb\ninvalid\t\xff\nword.png\t"unfinished\n'
        b"word.png\t   \r\nword.png\tword\n"
    )
    report = validate_dataset(archive)["test"]
    assert report.readable == report.annotations == 1
    assert len(report.errors) == 7
    for number, error in enumerate(report.errors, 1):
        assert error.startswith(f"test.tsv:{number}:")
    assert "empty text for word.png" in report.errors[5]
    assert "duplicate word.png (first line 6)" in report.errors[6]


def test_corrupt_and_truncated_images(archive: Path) -> None:
    folder = archive / "train"
    (folder / "bad.png").write_bytes(b"broken")
    cut = folder / "cut.jpg"
    Image.new("L", (16, 16)).save(cut)
    cut.write_bytes(cut.read_bytes()[:-2])
    with Image.open(cut) as image:
        image.verify()  # Only full decoding detects this truncation.
    (archive / "train.tsv").write_text(
        "bad.png\tа\ncut.jpg\tб\nword.png\tв\n", encoding="utf-8"
    )
    report = validate_dataset(archive)["train"]
    assert report.images == 3
    assert report.readable == 1
    assert len(report.errors) == 2
    assert "bad.png: unreadable image" in report.errors[0]
    assert "cut.jpg: unreadable image" in report.errors[1]


def test_missing_and_empty_inputs(tmp_path: Path) -> None:
    (tmp_path / "test").mkdir()
    (tmp_path / "test.tsv").touch()
    reports = validate_dataset(tmp_path)
    assert "Cannot read" in reports["train"].errors[0]
    assert "Cannot list" in reports["train"].errors[1]
    assert "no annotations" in reports["test"].errors[0]
    assert "no images" in reports["test"].errors[1]


def test_missing_tsv_still_checks_images(archive: Path) -> None:
    (archive / "train.tsv").unlink()
    report = validate_dataset(archive)["train"]
    assert report.readable == 1
    assert len(report.errors) == 1
    assert "train.tsv" in report.errors[0]


@pytest.mark.parametrize("color", ["white", "black", "gray", "blue"])
def test_uniform_image_is_empty(archive: Path, color: str) -> None:
    path = archive / "train/word.png"
    Image.new("RGB", (16, 16), color).save(path)
    report = validate_dataset(archive)["train"]
    assert report.readable == 1
    assert report.errors == [f"{path}: empty image (uniform color)"]
    assert not report.warnings


def test_fully_transparent_image_is_empty(archive: Path) -> None:
    path = archive / "test/word.png"
    image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    image.putpixel((8, 8), (255, 255, 255, 0))
    image.save(path)
    report = validate_dataset(archive)["test"]
    assert report.errors == [f"{path}: empty image (uniform color)"]
    assert not report.warnings


@pytest.mark.parametrize("contrast", [1, 15, 16])
def test_low_contrast_only_warns_below_threshold(archive: Path, contrast: int) -> None:
    path = archive / "train/word.png"
    image = Image.new("L", (16, 16), 255)
    image.putpixel((8, 8), 255 - contrast)
    image.save(path)
    original = path.read_bytes()
    report = validate_dataset(archive)["train"]
    assert not report.errors
    assert report.readable == 1
    assert path.read_bytes() == original
    if contrast < 16:
        assert report.warnings == [
            f"{path}: low contrast (brightness range {contrast})"
        ]
    else:
        assert not report.warnings


def test_distinct_colors_with_equal_brightness_are_not_empty(archive: Path) -> None:
    path = archive / "test/word.png"
    image = Image.new("RGB", (16, 16), (255, 0, 0))
    image.putpixel((8, 8), (0, 130, 0))
    image.save(path)
    report = validate_dataset(archive)["test"]
    assert not report.errors
    assert report.warnings == [f"{path}: low contrast (brightness range 0)"]
