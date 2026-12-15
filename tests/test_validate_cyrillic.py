"""Offline tests for the Cyrillic Handwriting Dataset validator."""

from itertools import combinations
from pathlib import Path

import pytest
from PIL import Image

from ml_project.config import SPLITS
from ml_project.validate_cyrillic import SplitReport, validate_dataset

SPLIT_PAIRS = tuple(combinations(SPLITS, 2))


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """Create one distinct image per split using the same filename in each."""
    for offset, split in enumerate(SPLITS):
        folder = tmp_path / split
        folder.mkdir()
        image = Image.new("L", (16, 16), 255)
        image.putpixel((8 + offset, 8), 0)
        image.save(folder / "word.png")
        (tmp_path / f"{split}.tsv").write_text(
            'word.png\t"Два слова"', encoding="utf-8-sig"
        )
    return tmp_path


@pytest.fixture(params=SPLITS)
def split(request: pytest.FixtureRequest) -> str:
    """Run each single-split check on train, val and test."""
    return request.param


def _validate_split(archive: Path, split: str) -> SplitReport:
    reports = validate_dataset(archive)
    for name in SPLITS:
        if name != split:
            assert reports[name] == SplitReport(images=1, readable=1, annotations=1)
    return reports[split]


def test_valid_dataset(archive: Path) -> None:
    for name in SPLITS:
        (archive / name / ".DS_Store").touch()
    reports = validate_dataset(archive)
    assert tuple(reports) == ("train", "val", "test")
    for report in reports.values():
        assert report == SplitReport(images=1, readable=1, annotations=1)


def test_equal_counts_with_mismatched_names(archive: Path, split: str) -> None:
    (archive / f"{split}.tsv").write_text("other.png\tтекст\n", encoding="utf-8")
    errors = _validate_split(archive, split).errors
    assert len(errors) == 2
    assert "word.png: missing annotation" in errors[0]
    assert f"{split}.tsv:1: missing image other.png" in errors[1]


def test_invalid_rows_do_not_hide_later_errors(archive: Path, split: str) -> None:
    (archive / f"{split}.tsv").write_bytes(
        b'bad\n\tlabel\nextra\ta\tb\ninvalid\t\xff\nword.png\t"unfinished\n'
        b"word.png\t   \r\nword.png\tword\n"
    )
    report = _validate_split(archive, split)
    assert report.readable == report.annotations == 1
    assert len(report.errors) == 8
    for number, error in enumerate(report.errors[:7], 1):
        assert error.startswith(f"{split}.tsv:{number}:")
    assert "empty text for word.png" in report.errors[5]
    assert "duplicate word.png (first line 6)" in report.errors[6]
    assert f"{split}.tsv:7: word.png: invalid characters" in report.errors[7]


def test_corrupt_and_truncated_images(archive: Path, split: str) -> None:
    folder = archive / split
    (folder / "bad.png").write_bytes(b"broken")
    cut = folder / "cut.jpg"
    Image.new("L", (16, 16)).save(cut)
    cut.write_bytes(cut.read_bytes()[:-2])
    with Image.open(cut) as image:
        image.verify()  # Only full decoding detects this truncation.
    (archive / f"{split}.tsv").write_text(
        "bad.png\tа\ncut.jpg\tб\nword.png\tв\n", encoding="utf-8"
    )
    report = _validate_split(archive, split)
    assert report.images == 3
    assert report.readable == 1
    assert len(report.errors) == 2
    assert "bad.png: unreadable image" in report.errors[0]
    assert "cut.jpg: unreadable image" in report.errors[1]


def test_missing_and_empty_inputs(tmp_path: Path, split: str) -> None:
    (tmp_path / split).mkdir()
    (tmp_path / f"{split}.tsv").touch()
    reports = validate_dataset(tmp_path)
    assert "no annotations" in reports[split].errors[0]
    assert "no images" in reports[split].errors[1]
    for name in SPLITS:
        if name != split:
            assert "Cannot read" in reports[name].errors[0]
            assert "Cannot list" in reports[name].errors[1]


def test_missing_folder_still_checks_annotations(archive: Path, split: str) -> None:
    (archive / split).rename(archive / "missing")
    report = _validate_split(archive, split)
    assert report.annotations == 1
    assert len(report.errors) == 1
    assert f"Cannot list {archive / split}" in report.errors[0]


def test_missing_tsv_still_checks_images(archive: Path, split: str) -> None:
    (archive / f"{split}.tsv").unlink()
    report = _validate_split(archive, split)
    assert report.readable == 1
    assert len(report.errors) == 1
    assert f"{split}.tsv" in report.errors[0]


@pytest.mark.parametrize("color", ["white", "black", "gray", "blue"])
def test_uniform_image_is_empty(archive: Path, split: str, color: str) -> None:
    path = archive / split / "word.png"
    Image.new("RGB", (16, 16), color).save(path)
    report = _validate_split(archive, split)
    assert report.readable == 1
    assert report.errors == [f"{path}: empty image (uniform color)"]
    assert not report.warnings


def test_fully_transparent_image_is_empty(archive: Path, split: str) -> None:
    path = archive / split / "word.png"
    image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    image.putpixel((8, 8), (255, 255, 255, 0))
    image.save(path)
    report = _validate_split(archive, split)
    assert report.errors == [f"{path}: empty image (uniform color)"]
    assert not report.warnings


@pytest.mark.parametrize("contrast", [1, 15, 16])
def test_low_contrast_only_warns_below_threshold(
    archive: Path, split: str, contrast: int
) -> None:
    path = archive / split / "word.png"
    image = Image.new("L", (16, 16), 255)
    image.putpixel((8, 8), 255 - contrast)
    image.save(path)
    original = path.read_bytes()
    report = _validate_split(archive, split)
    assert not report.errors
    assert report.readable == 1
    assert path.read_bytes() == original
    if contrast < 16:
        assert report.warnings == [
            f"{path}: low contrast (brightness range {contrast})"
        ]
    else:
        assert not report.warnings


def test_distinct_colors_with_equal_brightness_are_not_empty(
    archive: Path, split: str
) -> None:
    path = archive / split / "word.png"
    image = Image.new("RGB", (16, 16), (255, 0, 0))
    image.putpixel((8, 8), (0, 130, 0))
    image.save(path)
    report = _validate_split(archive, split)
    assert not report.errors
    assert report.warnings == [f"{path}: low contrast (brightness range 0)"]


@pytest.mark.parametrize(("first", "second"), SPLIT_PAIRS)
def test_duplicate_across_splits_with_different_encoding(
    archive: Path, first: str, second: str
) -> None:
    source = archive / first / "word.png"
    target = archive / second / "copy.png"
    with Image.open(source) as image:
        image.convert("RGBA").save(target, compress_level=0)
    assert source.read_bytes() != target.read_bytes()
    (archive / f"{second}.tsv").write_text(
        "word.png\tДва слова\ncopy.png\tДругая подпись\n", encoding="utf-8"
    )
    assert _validate_split(archive, second).errors == [
        f"{second}/copy.png: duplicate image of {first}/word.png"
    ]


def test_duplicate_in_all_splits(archive: Path) -> None:
    data = (archive / "train/word.png").read_bytes()
    for split in ("val", "test"):
        (archive / split / "word.png").write_bytes(data)
    reports = validate_dataset(archive)
    assert not reports["train"].errors
    assert reports["val"].errors == ["val/word.png: duplicate image of train/word.png"]
    assert reports["test"].errors == [
        "test/word.png: duplicate image of train/word.png, val/word.png"
    ]


@pytest.mark.parametrize(("first", "second"), SPLIT_PAIRS)
def test_duplicate_lists_all_matches(archive: Path, first: str, second: str) -> None:
    data = (archive / first / "word.png").read_bytes()
    (archive / first / "extra.png").write_bytes(data)
    (archive / f"{first}.tsv").write_text(
        "word.png\tСлово\nextra.png\tСлово\n", encoding="utf-8"
    )
    (archive / second / "word.png").write_bytes(data)
    reports = validate_dataset(archive)
    assert reports[first] == SplitReport(images=2, readable=2, annotations=2)
    assert reports[second].errors == [
        f"{second}/word.png: duplicate image of {first}/extra.png, {first}/word.png"
    ]


@pytest.mark.parametrize(("first", "second"), SPLIT_PAIRS)
def test_same_pixel_bytes_with_different_dimensions(
    archive: Path, first: str, second: str
) -> None:
    with Image.open(archive / first / "word.png") as image:
        target = archive / second / "word.png"
        Image.frombytes("L", (8, 32), image.tobytes()).save(target)
    assert not _validate_split(archive, second).errors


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
def test_allowed_annotation_characters(archive: Path, split: str, text: str) -> None:
    (archive / f"{split}.tsv").write_text(f"word.png\t{text}\n", encoding="utf-8")
    assert not _validate_split(archive, split).errors


@pytest.mark.parametrize(
    "char",
    list('aΩ٣９🙂+=№—–…/%"_{}‘’“”`') + ["\u200b", "\u00a0", "\u037e"],
)
def test_invalid_annotation_characters(archive: Path, split: str, char: str) -> None:
    (archive / f"{split}.tsv").write_text(
        f"word.png\tПример {char}{char} 42\n", encoding="utf-8"
    )
    report = _validate_split(archive, split)
    assert report.errors == [
        f"{split}.tsv:1: word.png: invalid characters: {char!r} (U+{ord(char):04X})"
    ]


def test_quoted_tsv_annotation_with_tab(archive: Path, split: str) -> None:
    (archive / f"{split}.tsv").write_text('word.png\t"Два\tслова"\n', encoding="utf-8")
    report = _validate_split(archive, split)
    assert report.errors == [
        f"{split}.tsv:1: word.png: invalid characters: '\\t' (U+0009)"
    ]


def test_only_disallowed_punctuation_is_reported(archive: Path, split: str) -> None:
    (archive / f"{split}.tsv").write_text(
        "word.png\t«Текст» (50%) [1/2]\n", encoding="utf-8"
    )
    report = _validate_split(archive, split)
    assert report.errors == [
        f"{split}.tsv:1: word.png: invalid characters: '%' (U+0025), '/' (U+002F)"
    ]
