"""Check Cyrillic Handwriting Dataset images and TSV annotations in place."""

import csv
import hashlib
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .config import SPLITS

LOW_CONTRAST_THRESHOLD = 16
ALLOWED_PUNCTUATION = "()-,.;:?!«»[]'"
type ImageKey = tuple[tuple[int, int], bytes]


@dataclass
class SplitReport:
    """Counts and all issues found in one dataset split."""

    images: int = 0
    readable: int = 0
    annotations: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def on_white_background(image: Image.Image) -> Image.Image:
    """Render transparent pixels on white paper as in character preprocessing."""
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        rgb = Image.new("RGB", image.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return rgb
    return image.convert("RGB")


def _check_contrast(rgb: Image.Image, path: Path, report: SplitReport) -> None:
    low, high = rgb.convert("L").getextrema()
    contrast = high - low
    # Distinct colors can have identical luminance.
    if contrast == 0 and all(lo == hi for lo, hi in rgb.getextrema()):
        report.errors.append(f"{path}: empty image (uniform color)")
    elif contrast < LOW_CONTRAST_THRESHOLD:
        report.warnings.append(f"{path}: low contrast (brightness range {contrast})")


def _allowed_character(char: str) -> bool:
    return (
        char in " 0123456789"
        or char in ALLOWED_PUNCTUATION
        or (char.isalpha() and "CYRILLIC" in unicodedata.name(char, ""))
    )


def _check_characters(text: str, location: str, report: SplitReport) -> None:
    # Compose letters such as ё and й without folding punctuation (U+037E to ";").
    characters: list[str] = []
    for char in text:
        if characters and characters[-1].isalpha() and unicodedata.combining(char):
            letter = characters.pop()
            characters.extend(unicodedata.normalize("NFC", letter + char))
        else:
            characters.append(char)
    invalid = [
        f"{char!r} (U+{ord(char):04X})"
        for char in dict.fromkeys(characters)
        if not _allowed_character(char)
    ]
    if invalid:
        report.errors.append(f"{location}: invalid characters: {', '.join(invalid)}")


def _read_annotations(path: Path, report: SplitReport) -> dict[str, int] | None:
    lines: dict[str, int] = {}
    try:
        with path.open("rb") as source:
            for number, raw in enumerate(source, 1):
                location = f"{path.name}:{number}"
                # Parse each record separately so a bad quote cannot hide later rows.
                try:
                    line = raw.decode("utf-8-sig" if number == 1 else "utf-8")
                    row = next(csv.reader([line], delimiter="\t", strict=True))
                except (UnicodeDecodeError, csv.Error) as exc:
                    report.errors.append(f"{location}: {exc}")
                    continue
                if len(row) != 2 or not row[0].strip():
                    report.errors.append(f"{location}: expected filename and text")
                    continue
                name, text = row
                if name in lines:
                    report.errors.append(
                        f"{location}: duplicate {name} (first line {lines[name]})"
                    )
                else:
                    lines[name] = number
                if not text.strip():
                    report.errors.append(f"{location}: empty text for {name}")
                else:
                    report.annotations += 1
                    _check_characters(text, f"{location}: {name}", report)
    except OSError as exc:
        report.errors.append(f"Cannot read {path}: {exc}")
        return None
    if not lines:
        report.errors.append(f"{path.name}: no annotations")
    return lines


def _check_split(folder: Path) -> tuple[SplitReport, dict[ImageKey, list[str]]]:
    report = SplitReport()
    images: dict[ImageKey, list[str]] = {}
    tsv = folder.with_suffix(".tsv")
    lines = _read_annotations(tsv, report)
    try:
        paths = sorted(p for p in folder.iterdir() if p.name != ".DS_Store")
    except OSError as exc:
        report.errors.append(f"Cannot list {folder}: {exc}")
        return report, images

    if not paths:
        report.errors.append(f"{folder}: no images")
    for path in paths:
        report.images += 1
        if lines is not None and lines.pop(path.name, None) is None:
            report.errors.append(f"{path}: missing annotation in {tsv.name}")
        try:
            with Image.open(path) as image:
                image.verify()
            # Pillow requires reopening after verify() to decode the pixels.
            with Image.open(path) as image:
                image.load()
                rgb = on_white_background(image)
                _check_contrast(rgb, path, report)
                key = (rgb.size, hashlib.sha256(rgb.tobytes()).digest())
        except Exception as exc:
            # Pillow plugins raise different exceptions for malformed files.
            report.errors.append(f"{path}: unreadable image ({exc})")
            continue
        report.readable += 1
        images.setdefault(key, []).append(path.name)

    if lines:
        for name, number in lines.items():
            report.errors.append(f"{tsv.name}:{number}: missing image {name}")
    return report, images


def validate_dataset(root: Path) -> dict[str, SplitReport]:
    """Validate each split and report pixel matches with all earlier splits."""
    reports = {}
    seen: dict[ImageKey, list[str]] = {}
    for split in SPLITS:
        report, images = _check_split(root / split)
        reports[split] = report
        for key, names in images.items():
            if key in seen:
                matches = ", ".join(seen[key])
                report.errors.extend(
                    f"{split}/{name}: duplicate image of {matches}" for name in names
                )
            seen.setdefault(key, []).extend(f"{split}/{name}" for name in names)
    return reports
