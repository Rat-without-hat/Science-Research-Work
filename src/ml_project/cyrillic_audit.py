"""Reproducible image, transcription and orientation audits for handwriting."""

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .config import ALPHABET
from .cyrillic_eda import describe, scaled_width
from .validate_cyrillic import ALLOWED_PUNCTUATION, on_white_background

PROJECT_CHARS = set(ALPHABET + ALPHABET.lower() + ALLOWED_PUNCTUATION + " ")
METRICS = ("aspect", "brightness", "contrast", "laplacian_var", "noise")


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read an EDA table with explicit string fields."""
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save_csv(path: Path, rows: list[dict], columns: tuple = ()) -> None:
    """Save rows in deterministic order, retaining the header for empty reports."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def samples(root: Path, split: str) -> list[dict[str, str]]:
    """Use sequence EDA results only when both TSV and sample digests match."""
    out = root / "artifacts/cyrillic-eda"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    info = manifest["splits"][split]
    path = out / split / "samples.csv"
    for src, key in [
        (root / "data/archive" / f"{split}.tsv", "tsv_sha256"),
        (path, "samples_sha256"),
    ]:
        if hashlib.sha256(src.read_bytes()).hexdigest() != info[key]:
            raise ValueError(f"{src}: rerun cyrillic_dataset_eda.ipynb")
    return read_csv(path)


def image_metrics(path: Path) -> dict:
    """Measure decoded RGB on white, preserving storage and EXIF metadata."""
    with Image.open(path) as image:
        has_alpha = image.has_transparency_data
        transparent = (
            has_alpha and image.convert("RGBA").getchannel("A").getextrema()[0] < 255
        )
        rgb = on_white_background(image)
        w, h = rgb.size
        if min(w, h) < 3:
            raise ValueError(f"{path}: need at least 3x3 pixels")
        gray = np.asarray(rgb.convert("L"), dtype=np.float32)
        center = gray[1:-1, 1:-1]
        lap = (
            gray[2:, 1:-1]
            + gray[:-2, 1:-1]
            + gray[1:-1, 2:]
            + gray[1:-1, :-2]
            - 4 * center
        )
        # A mixed second difference suppresses constant backgrounds and ramps.
        residual = gray[1:, 1:] - gray[1:, :-1] - gray[:-1, 1:] + gray[:-1, :-1]
        return {
            "filename": path.name,
            "prefix": re.split(r"\d", path.stem, maxsplit=1)[0] or "(numeric)",
            "format": image.format,
            "mode": image.mode,
            "alpha_info": has_alpha,
            "transparent": transparent,
            "exif_orientation": image.getexif().get(274, 0),
            "width": w,
            "height": h,
            "aspect": w / h,
            "brightness": float(gray.mean()),
            "contrast": float(gray.std()),
            "laplacian_var": float(lap.var()),
            "noise": float(np.median(np.abs(residual))) / (2 * 0.67449),
            "pixel_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        }


def measure_split(folder: Path, records: list[dict]) -> list[dict]:
    """Decode all images and reject stale sample dimensions."""
    images = []
    for row in records:
        image = image_metrics(folder / row["filename"])
        if any(image[k] != int(row[k]) for k in ("width", "height")):
            raise ValueError(f"Image size changed: {row['filename']}")
        images.append(image)
    return images


def source_profile(records: list[dict], images: list[dict]) -> list[dict]:
    """Describe filename prefixes as proxies, never as known authors."""
    groups = defaultdict(list)
    for row, image in zip(records, images, strict=True):
        if row["filename"] != image["filename"]:
            raise ValueError("Mismatched image records")
        groups[image["prefix"]].append(
            {**image, "chars": int(row["chars"]), "failed": int(row["margin"]) < 0}
        )
    return [
        {
            "prefix": prefix,
            "count": len(group),
            "share": len(group) / len(records),
            "failed": sum(r["failed"] for r in group),
            "portrait": sum(float(r["aspect"]) < 1 for r in group),
            **{
                k: float(np.median([float(r[k]) for r in group]))
                for k in ("chars", *METRICS)
            },
        }
        for prefix, group in sorted(groups.items(), key=lambda item: -len(item[1]))
    ]


def quality_report(folder: Path, records: list[dict], out: Path) -> list[dict]:
    """Export per-image measures, distributions, metadata and source proxies."""
    images = measure_split(folder, records)
    save_csv(out / "images.csv", images)
    save_csv(out / "sources.csv", source_profile(records, images))
    save_csv(
        out / "statistics.csv",
        [{"metric": k, **describe(np.array([r[k] for r in images]))} for k in METRICS],
    )
    fields = ("format", "mode", "alpha_info", "transparent", "exif_orientation")
    counts = Counter(tuple(r[k] for k in fields) for r in images)
    save_csv(
        out / "formats.csv",
        [
            {**dict(zip(fields, key)), "count": count}
            for key, count in counts.most_common()
        ],
    )
    return images


def pixel_moments(images: list[dict]) -> tuple[float, float]:
    """Recover mean and population SD over all pixels before resizing."""
    weights = [int(r["width"]) * int(r["height"]) for r in images]
    means = np.array([float(r["brightness"]) for r in images])
    std = np.array([float(r["contrast"]) for r in images])
    mean = np.average(means, weights=weights)
    variance = np.average(std**2 + (means - mean) ** 2, weights=weights)
    return float(mean), float(np.sqrt(variance))


def character_counts(records: list[dict], alphabet: set[str]) -> list[dict]:
    """Count raw code points and affected lines relative to a frozen alphabet."""
    counts = Counter()
    lines = Counter()
    for row in records:
        counts.update(row["text"])
        lines.update(set(row["text"]))
    return [
        {
            "char": c,
            "code": f"U+{ord(c):04X}",
            "count": counts[c],
            "share": counts[c] / counts.total(),
            "lines": lines[c],
            "in_train": c in alphabet,
            "in_project": c in PROJECT_CHARS,
        }
        for c in sorted(
            PROJECT_CHARS | alphabet | set(counts), key=lambda c: (-counts[c], c)
        )
    ]


def duplicate_report(records: list[dict], images: list[dict], out: Path) -> dict:
    """Group identical visible pixels by dimensions and hash, retaining every TSV row."""
    groups = defaultdict(list)
    for line, (row, image) in enumerate(zip(records, images, strict=True), 1):
        if any(str(row[k]) != str(image[k]) for k in ("filename", "width", "height")):
            raise ValueError("Mismatched image records")
        key = (int(image["width"]), int(image["height"]), image["pixel_sha256"])
        groups[key].append((line, row["filename"], row["text"]))
    members = []
    sizes = Counter(map(len, groups.values()))
    conflicts = 0
    for (width, height, digest), group in groups.items():
        if len(group) < 2:
            continue
        labels = {text for _, _, text in group}
        conflict = len(labels) > 1
        conflicts += int(conflict)
        for line, name, text in group:
            members.append(
                {
                    "width": width,
                    "height": height,
                    "pixel_sha256": digest,
                    "line": line,
                    "filename": name,
                    "text": text,
                    "size": len(group),
                    "labels": len(labels),
                    "conflict": conflict,
                    "group_weight": 1 / len(group),
                }
            )
    columns = (
        "width",
        "height",
        "pixel_sha256",
        "line",
        "filename",
        "text",
        "size",
        "labels",
        "conflict",
        "group_weight",
    )
    disputed = [r for r in members if r["conflict"]]
    save_csv(out / "duplicates.csv", members, columns)
    save_csv(out / "conflicts.csv", disputed, columns)
    save_csv(
        out / "multiplicity.csv",
        [{"size": k, "groups": v, "samples": k * v} for k, v in sorted(sizes.items())],
    )
    return {
        "unique": len(groups),
        "duplicate_groups": len(groups) - sizes[1],
        "duplicate_rows": len(members),
        "extra_rows": len(records) - len(groups),
        "conflict_groups": conflicts,
        "conflict_rows": len(disputed),
    }


def orientation_report(
    folder: Path,
    records: list[dict],
    review: list[dict],
    height: int,
    stride: int,
    out: Path,
) -> list[dict]:
    """Compare aspect-only and visually reviewed rotations without altering files."""
    if stride < 1:
        raise ValueError("Invalid stride")
    width, source_h = (
        np.array([int(row[k]) for row in records]) for k in ("width", "height")
    )
    required = np.array([int(row["ctc_min"]) for row in records])
    portrait = width < source_h
    items = [r for r in review if r["split"] == folder.name]
    by_name = {r["filename"]: r for r in items}
    expected = {r["filename"] for r, p in zip(records, portrait) if p}
    if set(by_name) != expected or len(by_name) != len(items):
        raise ValueError("Review does not match portrait inventory")
    for name, r in by_name.items():
        if r["rotation"] not in {"cw", "ccw", "keep", "uncertain"}:
            raise ValueError(f"Unknown rotation: {name}")
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != r["file_sha256"]:
            raise ValueError(f"Review out of date: {name}")
    actions = np.array(
        [
            by_name.get(row["filename"], {}).get("rotation", "unreviewed")
            for row in records
        ]
    )
    reviewed = np.isin(actions, ["cw", "ccw"])
    summary = []
    margins = {}
    for case, turn in [
        ("raw", np.zeros_like(portrait)),
        ("all_portraits", portrait),
        ("reviewed", reviewed),
    ]:
        x = scaled_width(
            np.where(turn, source_h, width), np.where(turn, width, source_h), height
        )
        margin = x // stride - required
        margins[case] = margin
        summary.append(
            {
                "scenario": case,
                "n": len(records),
                "rotated": int(turn.sum()),
                "failed": int((margin < 0).sum()),
                "min_margin": int(margin.min()),
                "p99_width": float(np.percentile(x, 99)),
                "max_width": int(x.max()),
            }
        )
    cases = []
    for i in np.flatnonzero(portrait):
        row = records[i]
        cases.append(
            {
                **by_name[row["filename"]],
                "text": row["text"],
                **{k: int(v[i]) for k, v in margins.items()},
            }
        )
    save_csv(
        out / "orientation.csv",
        cases,
        (
            "split",
            "filename",
            "rotation",
            "check_text",
            "file_sha256",
            "text",
            *margins,
        ),
    )
    save_csv(out / "scenarios.csv", summary)
    return summary
