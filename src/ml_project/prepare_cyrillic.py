"""Build and verify manifest-only CRNN inputs without writing to the archive."""

import hashlib
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, __version__ as pillow_version

from .config import SPLITS
from .cyrillic_audit import PROJECT_CHARS, read_csv, save_csv
from .cyrillic_eda import read_split, scaled_width
from .utils import write_json
from .validate_cyrillic import on_white_background

HEIGHT = 32
STRIDE = 2
ROTATIONS = {"cw": Image.Transpose.ROTATE_270, "ccw": Image.Transpose.ROTATE_90}
REVIEW_FILES = ("cyrillic_orientation_review.csv", "cyrillic_conflict_review.csv")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _width(w: int, h: int) -> int:
    return int(scaled_width(np.asarray(w), np.asarray(h), HEIGHT))


def resize_line(image: Image.Image, max_width: int | None = None) -> Image.Image:
    """Convert an oriented line to grayscale at the training height."""
    width = _width(*image.size)
    if max_width is not None and width > max_width:
        raise ValueError(f"Prepared line width {width} exceeds the limit {max_width}")
    return image.convert("L").resize((width, HEIGHT), Image.Resampling.BILINEAR)


def _transform(rgb: Image.Image, rotation: str) -> Image.Image:
    if rotation in ROTATIONS:
        rgb = rgb.transpose(ROTATIONS[rotation])
    elif rotation != "keep":
        raise ValueError(f"Invalid rotation: {rotation}")
    return resize_line(rgb)


def load_line(archive: Path, row: dict) -> Image.Image:
    """Replay one accepted CSV row as unpadded uint8 grayscale, checking both hashes."""
    split, name = row["split"], row["filename"]
    if split not in SPLITS or Path(name).name != name or row["reason"]:
        raise ValueError("Expected an accepted manifest row")
    raw = (archive / split / name).read_bytes()
    if _digest(raw) != row["file_sha256"]:
        raise ValueError(f"Source changed: {name}")
    with Image.open(BytesIO(raw)) as image:
        result = _transform(on_white_background(image), row["rotation"])
    if (
        result.size != (int(row["input_width"]), HEIGHT)
        or _digest(result.tobytes()) != row["input_sha256"]
    ):
        raise ValueError(f"Transformed pixels changed: {name}")
    return result


def _scan(folder: Path, review: list[dict]) -> list[dict]:
    data = read_split(folder)
    decisions = {r["filename"]: r for r in review}
    if len(decisions) != len(review):
        raise ValueError("Duplicate orientation decision")
    rows = []
    for i, filename in enumerate(data["filename"]):
        name = str(filename)
        raw = (folder / name).read_bytes()
        digest = _digest(raw)
        with Image.open(BytesIO(raw)) as image:
            fmt = image.format
            rgb = on_white_background(image)
        w, h = rgb.size
        decision = decisions.pop(name, None)
        if (w < h) != (decision is not None):
            raise ValueError(f"Portrait review mismatch: {name}")
        rotation, flag = "keep", "0"
        if decision:
            if digest != decision["file_sha256"]:
                raise ValueError(f"Stale orientation review: {name}")
            rotation, flag = decision["rotation"], decision["check_text"]
            if flag not in {"0", "1"}:
                raise ValueError(f"Invalid check_text: {name}")
        reason = ""
        if rotation == "uncertain":
            reason = "uncertain_orientation"
        elif flag == "1":
            reason = "suspect_annotation"
        # For uncertain orientation only the original geometry is recorded.
        line = _transform(rgb, "keep" if rotation == "uncertain" else rotation)
        text = str(data["text"][i])
        if set(text) - PROJECT_CHARS:
            raise ValueError(f"Outside project alphabet: {name}")
        required = int(data["ctc_min"][i])
        steps = line.width // STRIDE
        if not reason and steps < required:
            reason = "ctc_short"
        if not reason and line.getextrema()[0] == line.getextrema()[1]:
            raise ValueError(f"Uniform input: {name}")
        rows.append(
            {
                "split": folder.name,
                "line": i + 1,
                "filename": name,
                "text": text,
                "format": fmt,
                "width": w,
                "height": h,
                "file_sha256": digest,
                "pixel_sha256": _digest(rgb.tobytes()),
                "rotation": rotation,
                "check_text": int(flag),
                "input_width": line.width,
                "input_height": HEIGHT,
                "input_sha256": _digest(line.tobytes()),
                "chars": len(text),
                "repeats": int(data["repeats"][i]),
                "ctc_min": required,
                "raw_steps": _width(w, h) // STRIDE,
                "steps": steps,
                "margin": steps - required,
                "reason": reason,
                "representative": "",
            }
        )
    if decisions:
        raise ValueError("Unused orientation decisions")
    return rows


def _groups(rows: list[dict], prepared: bool = False) -> dict:
    groups = defaultdict(list)
    for row in rows:
        key = (
            (row["input_width"], row["input_sha256"])
            if prepared
            else (row["width"], row["height"], row["pixel_sha256"])
        )
        groups[key].append(row)
    return groups


def _resolve(groups: dict, decisions: list[dict]) -> None:
    reviews = {r["pixel_sha256"]: r for r in decisions}
    if len(reviews) != len(decisions):
        raise ValueError("Duplicate conflict decision")
    for group in groups.values():
        if len(group) < 2:
            continue
        if len({r["text"] for r in group}) == 1:
            eligible = [r for r in group if not r["reason"]]
            for row in eligible[1:]:
                row["reason"] = "exact_duplicate"
                row["representative"] = eligible[0]["filename"]
            continue
        review = reviews.pop(group[0]["pixel_sha256"], None)
        keep = ""
        if review:
            members = {(r["filename"], r["text"]) for r in group}
            expected = {(review[f"file_{k}"], review[f"text_{k}"]) for k in ("a", "b")}
            keep = review["keep"]
            if (
                members != expected
                or not review["evidence"].strip()
                or (
                    keep
                    and keep not in {r["filename"] for r in group if not r["reason"]}
                )
            ):
                raise ValueError("Stale or invalid conflict decision")
        for row in group:
            if row["filename"] != keep:
                row["reason"] = "rejected_label" if keep else "ambiguous_conflict"
                row["representative"] = keep
    if reviews:
        raise ValueError("Unused conflict decisions")


def _stats(rows: list[dict], groups: dict, steps: str) -> dict:
    return {
        "rows": len(rows),
        "unique_images": len(groups),
        "duplicate_groups": sum(len(g) > 1 for g in groups.values()),
        "conflict_groups": sum(
            len({r["text"] for r in g}) > 1 for g in groups.values()
        ),
        "symbols": len(set("".join(r["text"] for r in rows))),
        "ctc_failures": sum(r[steps] < r["ctc_min"] for r in rows),
        "min_margin": min(r[steps] - r["ctc_min"] for r in rows),
    }


def training_pixels(archive: Path, manifest: Path) -> dict:
    """Measure pixel-weighted train statistics after replay, before batch padding."""
    histogram = np.zeros(256, dtype=np.int64)
    for row in read_csv(manifest):
        if row["split"] != "train":
            raise ValueError("Expected training records only")
        histogram += load_line(archive, row).histogram()
    levels = np.arange(256, dtype=float)
    mean = np.average(levels, weights=histogram)
    std = np.sqrt(np.average((levels - mean) ** 2, weights=histogram))
    return {
        "source": "train",
        "pixels": int(histogram.sum()),
        "mean_255": float(mean),
        "std_255": float(std),
        "mean_1": float(mean / 255),
        "std_1": float(std / 255),
    }


def _build(archive: Path, docs: Path, out: Path) -> dict:
    orientation, conflicts = (read_csv(docs / name) for name in REVIEW_FILES)
    if any(r["split"] not in SPLITS for r in orientation + conflicts):
        raise ValueError("Unknown split in review")
    summary = {
        "schema": 1,
        "pillow": pillow_version,
        "transform": {
            "background": "white",
            "mode": "L",
            "height": HEIGHT,
            "width": "half-up, minimum 1",
            "resampling": "BILINEAR",
            "stride": STRIDE,
            "padding": False,
        },
        "reviews": {name: _digest((docs / name).read_bytes()) for name in REVIEW_FILES},
        "splits": {},
    }
    rejected = []
    seen_rgb, seen_inputs = set(), set()
    alphabet = set()
    for split in SPLITS:
        rows = _scan(archive / split, [r for r in orientation if r["split"] == split])
        original = _groups(rows)
        before = _stats(rows, original, "raw_steps")
        if seen_rgb.intersection(original):
            raise ValueError(f"Cross-split RGB duplicate: {split}")
        seen_rgb.update(original)
        _resolve(original, [r for r in conflicts if r["split"] == split])
        accepted = [r for r in rows if not r["reason"]]
        if not accepted:
            raise ValueError(f"No usable rows in {split}")
        inputs = _groups(accepted, prepared=True)
        if len(inputs) != len(accepted) or seen_inputs.intersection(inputs):
            raise ValueError(f"Duplicate after preprocessing: {split}")
        seen_inputs.update(inputs)
        after = _stats(accepted, _groups(accepted), "steps")
        if after["duplicate_groups"] or after["ctc_failures"]:
            raise ValueError(f"Invalid selection: {split}")
        counts = Counter("".join(r["text"] for r in accepted))
        if split == "train":
            alphabet = set(counts)
            write_json(
                out / "alphabet.json",
                {
                    "source": "train",
                    "blank": 0,
                    "char_to_id": {c: i for i, c in enumerate(sorted(alphabet), 1)},
                    "missing_project_chars": sorted(PROJECT_CHARS - alphabet),
                },
            )
        if set(counts) - alphabet:
            raise ValueError(
                f"Unseen characters in {split}: {sorted(set(counts)-alphabet)}"
            )
        excluded = [r for r in rows if r["reason"]]
        rejected.extend(excluded)
        save_csv(out / f"{split}.csv", accepted)
        summary["splits"][split] = {
            "tsv_sha256": _digest((archive / f"{split}.tsv").read_bytes()),
            "before": before,
            "after": after,
            "excluded": dict(Counter(r["reason"] for r in excluded)),
            "rotations": dict(Counter(r["rotation"] for r in accepted)),
            "max_input_width": max(r["input_width"] for r in accepted),
            "frequencies": dict(sorted(counts.items())),
        }
    save_csv(out / "excluded.csv", rejected, tuple(rows[0]))
    summary["sha256"] = {p.name: _digest(p.read_bytes()) for p in sorted(out.iterdir())}
    summary["train_pixels"] = training_pixels(archive, out / "train.csv")
    write_json(out / "summary.json", summary)
    return summary


def prepare_cyrillic(
    archive: Path, docs: Path, output: Path, *, verify: bool = False
) -> dict:
    """Build atomically, or reproduce and byte-compare an existing manifest bundle."""
    if output.resolve().is_relative_to(archive.resolve()):
        raise ValueError("Output must be outside the archive")
    if verify and not output.is_dir():
        raise FileNotFoundError(output)
    if not verify and output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "manifests"
        stage.mkdir()
        summary = _build(archive, docs, stage)
        if verify:
            for path in stage.iterdir():
                if path.read_bytes() != (output / path.name).read_bytes():
                    raise ValueError(f"Manifest mismatch: {path.name}")
        else:
            stage.rename(output)
    return summary
