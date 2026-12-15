"""Offline tests for the Cyrillic Handwriting Dataset validator."""

from pathlib import Path

import pytest
from PIL import Image

from ml_project.validate_cyrillic import SplitReport, validate_dataset


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """Create one annotated image per split using the same filename in both."""
    for offset, split in enumerate(("train", "test")):
        folder = tmp_path / split
        folder.mkdir()
        image = Image.new("L", (16, 16), 255)
        image.putpixel((8 + offset, 8), 0)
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
    assert len(report.errors) == 8
    for number, error in enumerate(report.errors[:7], 1):
        assert error.startswith(f"test.tsv:{number}:")
    assert "empty text for word.png" in report.errors[5]
    assert "duplicate word.png (first line 6)" in report.errors[6]
    assert "test.tsv:7: word.png: invalid characters" in report.errors[7]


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


def test_duplicate_across_splits_with_different_encoding(archive: Path) -> None:
    source = archive / "train/word.png"
    target = archive / "test/copy.png"
    with Image.open(source) as image:
        image.convert("RGBA").save(target, compress_level=0)
    assert source.read_bytes() != target.read_bytes()
    (archive / "test.tsv").write_text(
        "word.png\tДва слова\ncopy.png\tДругая подпись\n", encoding="utf-8"
    )
    reports = validate_dataset(archive)
    assert not reports["train"].errors
    assert reports["test"].errors == [
        "test/copy.png: duplicate image of train/word.png"
    ]


def test_duplicate_lists_all_training_matches(archive: Path) -> None:
    data = (archive / "train/word.png").read_bytes()
    (archive / "train/extra.png").write_bytes(data)
    (archive / "train.tsv").write_text(
        "word.png\tСлово\nextra.png\tСлово\n", encoding="utf-8"
    )
    (archive / "test/word.png").write_bytes(data)
    reports = validate_dataset(archive)
    assert not reports["train"].errors
    assert reports["test"].errors == [
        "test/word.png: duplicate image of train/extra.png, train/word.png"
    ]


def test_same_pixel_bytes_with_different_dimensions(archive: Path) -> None:
    with Image.open(archive / "train/word.png") as image:
        Image.frombytes("L", (8, 32), image.tobytes()).save(archive / "test/word.png")
    assert not validate_dataset(archive)["test"].errors


@pytest.mark.parametrize(
    "text",
    [
        "Ёжик, йод - 10,5.",
        "0123456789",
        "Їжак",
        "Е\u0308лка",
        "Да?!",
        "Раз: два; три",
        "«Слово» (см. [12])",
        "Д'Артаньян",
        *"()«»[]'",
    ],
)
def test_allowed_annotation_characters(archive: Path, text: str) -> None:
    (archive / "train.tsv").write_text(f"word.png\t{text}\n", encoding="utf-8")
    assert not validate_dataset(archive)["train"].errors


@pytest.mark.parametrize(
    "char",
    list('aΩ٣９🙂+=№—–…/%"_{}‘’“”`') + ["\u200b", "\u00a0", "\u037e"],
)
def test_invalid_annotation_characters(archive: Path, char: str) -> None:
    (archive / "test.tsv").write_text(
        f"word.png\tПример {char}{char} 42\n", encoding="utf-8"
    )
    report = validate_dataset(archive)["test"]
    assert report.errors == [
        f"test.tsv:1: word.png: invalid characters: {char!r} (U+{ord(char):04X})"
    ]


def test_quoted_tsv_annotation_with_tab(archive: Path) -> None:
    (archive / "train.tsv").write_text('word.png\t"Два\tслова"\n', encoding="utf-8")
    report = validate_dataset(archive)["train"]
    assert report.errors == [
        "train.tsv:1: word.png: invalid characters: '\\t' (U+0009)"
    ]


def test_only_disallowed_punctuation_is_reported(archive: Path) -> None:
    (archive / "test.tsv").write_text(
        "word.png\t«Текст» (50%) [1/2]\n", encoding="utf-8"
    )
    report = validate_dataset(archive)["test"]
    assert report.errors == [
        "test.tsv:1: word.png: invalid characters: '%' (U+0025), '/' (U+002F)"
    ]
