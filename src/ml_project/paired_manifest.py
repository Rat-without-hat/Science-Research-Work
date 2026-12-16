"""Validate one split of a schema-1 Corruptor run without opening any PNG."""

import csv
import hashlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from .config import SPLITS
from .cyrillic_data import CyrillicDataset
from .prepare_cyrillic import HEIGHT, ROTATIONS, STRIDE

# The schema-1 random draw uses this order, independent of JSON key order.
MAX_LEVEL = {
    "rotation": 90,
    "perspective": 0.2,
    "gaussian_blur": 10,
    "gaussian_noise": 1,
}
SEVERITIES = ("light", "medium", "heavy")
VARIANTS = tuple(product(MAX_LEVEL, SEVERITIES))
SHA256 = re.compile("[0-9a-f]{64}")
SOURCE_FIELDS = (
    "split",
    "filename",
    "line",
    "text",
    "rotation",
    "file_sha256",
    "input_sha256",
    "input_width",
    "input_height",
    "chars",
    "repeats",
    "ctc_min",
    "steps",
)
REQUIRED = set(SOURCE_FIELDS) | {
    "source_id",
    "original_path",
    "corrupted_path",
    "width",
    "height",
    "original_sha256",
    "corrupted_sha256",
    "corruption_type",
    "severity",
    "requested_value",
    "parameters",
    "seed",
    "limited",
    "unchanged",
}


@dataclass(frozen=True, slots=True)
class PairRecord:
    """One validated pair. Paths are relative to the run, parameters are JSON."""

    source_id: str
    filename: str
    text: str
    width: int
    original_path: str
    corrupted_path: str
    corrupted_sha256: str
    corruption_type: str
    severity: str
    parameters: str


def run_file(root: Path, relative: str) -> Path:
    """Resolve a file under a canonical run root, rejecting redirected paths."""
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Unsafe run path: {relative}")
    if path.resolve(strict=True) != path:
        raise ValueError(f"Unsafe run path: {relative}")
    return path


def _checksum(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def _config(root: Path, split: str, processed: Path) -> dict:
    config = _json(run_file(root, "config.json"))
    if type(config.get("schema")) is not int or config["schema"] != 1:
        raise ValueError("Unsupported config.json schema")
    splits = config["splits"]
    names = config["filenames"]
    if (
        not isinstance(splits, list)
        or split not in splits
        or not set(splits) <= set(SPLITS)
        or len(set(splits)) != len(splits)
        or type(config["seed"]) is not int
        or type(config["fill"]) is not int
        or not 0 <= config["fill"] <= 255
        or (
            names is not None
            and (
                len(splits) != 1
                or not isinstance(names, list)
                or not names
                or not all(isinstance(name, str) for name in names)
                or len(set(names)) != len(names)
            )
        )
    ):
        raise ValueError(f"Invalid config.json selection for {split}")
    mode = config["mode"]
    choice = config["corruption"], config["severity"]
    if mode == "single":
        if choice not in VARIANTS:
            raise ValueError("Invalid single variant")
    elif mode not in ("random", "full") or choice != (None, None):
        raise ValueError("Invalid generation mode or variant")
    levels = config["levels"]
    if not isinstance(levels, dict) or levels.keys() != MAX_LEVEL.keys():
        raise ValueError("Invalid corruption types in config.json")
    for kind, values in levels.items():
        if (
            not isinstance(values, list)
            or len(values) != len(SEVERITIES)
            or not all(type(v) in (float, int) for v in values)
            or not 0.0001 <= values[0] < values[1] < values[2] <= MAX_LEVEL[kind]
        ):
            raise ValueError(f"Invalid levels for {kind}")
    prep = config["preprocessing"]
    expected = dict(
        mode="L",
        height=HEIGHT,
        stride=STRIDE,
        dtype="uint8",
        padding=False,
        normalization=False,
    )
    if not isinstance(prep, dict) or not expected.items() <= prep.items():
        raise ValueError("Incompatible preprocessing in config.json")

    hashes = config["source_sha256"]
    csv_name = f"{split}.csv"
    if "summary.json" in hashes:
        _checksum(processed / "summary.json", hashes["summary.json"])
    summary = processed / "summary.json"
    upstream = _json(summary)["sha256"] if summary.exists() else None
    for name in (csv_name, "alphabet.json"):
        if name == csv_name or name in hashes:
            _checksum(processed / name, hashes[name])
            if upstream is not None and upstream[name] != hashes[name]:
                raise ValueError(f"Source differs from summary.json: {name}")
        elif upstream is not None:
            _checksum(processed / name, upstream[name])
    return config


def _seed(seed: int, source_id: str, purpose: str) -> int:
    data = f"{seed}:{source_id}:{purpose}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") >> 1


def _expected(config: dict, source_id: str) -> set[tuple[str, str]]:
    if config["mode"] == "single":
        return {(config["corruption"], config["severity"])}
    if config["mode"] == "random":
        rng = random.Random(_seed(config["seed"], source_id, "choice"))
        return {rng.choice(VARIANTS)}
    return set(VARIANTS)


def _sources(source: CyrillicDataset, config: dict) -> dict[str, dict]:
    selected = set(config["filenames"] or [])
    sources = {}
    names = set()
    for row in source.rows:
        name, uid = row["filename"], row["input_sha256"]
        if selected and name not in selected:
            continue
        if (
            not name
            or Path(name).name != name
            or name == ".."
            or "\\" in name
            or name in names
            or uid in sources
            or not SHA256.fullmatch(uid)
            or not SHA256.fullmatch(row["file_sha256"])
            or row["rotation"] not in ("keep", *ROTATIONS)
            or row.get("check_text", "0") != "0"
        ):
            raise ValueError(f"Invalid or duplicate source: {name} ({uid})")
        try:
            source.codec.encode(row["text"])
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        names.add(name)
        sources[uid] = row
    if selected - names:
        raise ValueError(f"Unknown configured filename: {min(selected - names)}")
    return sources


def _check_parameters(row: dict, value: float, fill: int) -> None:
    """Check parameter identity and ranges without replaying the transform."""
    params = json.loads(row["parameters"])
    if not isinstance(params, dict):
        raise ValueError("Expected parameters object")
    kind = row["corruption_type"]
    limited = row["limited"] == "1"
    if kind.startswith("gaussian_"):
        if limited or params.get("sigma") != value:
            raise ValueError("Incorrect Gaussian level")
        if kind == "gaussian_noise":
            if params.get("seed") != int(row["seed"]) or params.get("mean") != 0:
                raise ValueError("Incorrect noise parameters")
        elif params.get("kernel_size") != [2 * math.ceil(3 * value) + 1] * 2:
            raise ValueError("Incorrect blur kernel")
        return
    if params.get("fill") != fill or params.get("interpolation") != "bilinear":
        raise ValueError("Invalid geometric parameters")
    if kind == "rotation":
        angle, scale = params.get("angle"), params.get("scale")
        if (
            type(angle) not in (int, float)
            or not 0 < abs(angle) <= value
            or (not limited and abs(angle) != value)
            or type(scale) not in (int, float)
            or not 0 < scale <= 1
        ):
            raise ValueError("Invalid rotation parameters")
    else:
        w, h = int(row["width"]), HEIGHT
        corners = params.get("endpoints")
        if (
            params.get("startpoints") != [[0, 0], [w, 0], [w, h], [0, h]]
            or not isinstance(corners, list)
            or len(corners) != 4
            or any(
                not isinstance(point, list)
                or len(point) != 2
                or any(type(v) not in (float, int) for v in point)
                or not (0 <= point[0] <= w and 0 <= point[1] <= h)
                for point in corners
            )
        ):
            raise ValueError("Invalid perspective corners")


def _record(row: dict, ref: dict, config: dict) -> PairRecord:
    uid = ref["input_sha256"]
    kind, severity = row["corruption_type"], row["severity"]
    for field in SOURCE_FIELDS:
        if row[field] != ref.get(field, ""):
            raise ValueError(f"Source mismatch: {field}")
    if row["width"] != ref["input_width"] or row["height"] != ref["input_height"]:
        raise ValueError("Invalid prepared dimensions")
    if row["original_sha256"] != uid or not SHA256.fullmatch(row["corrupted_sha256"]):
        raise ValueError("Invalid pixel checksum")
    split = ref["split"]
    folder = f"{split}/corrupted"
    if config["mode"] == "full":
        folder += f"/{kind}/{severity}"
    if (
        row["original_path"] != f"{split}/original/{uid}.png"
        or row["corrupted_path"] != f"{folder}/{uid}.png"
    ):
        raise ValueError("Unexpected or unsafe image path")
    value = config["levels"][kind][SEVERITIES.index(severity)]
    if float(row["requested_value"]) != value or row["seed"] != str(
        _seed(config["seed"], uid, kind)
    ):
        raise ValueError("Incorrect requested_value or seed")
    if row["limited"] not in ("0", "1") or row["unchanged"] != str(
        int(row["corrupted_sha256"] == uid)
    ):
        raise ValueError("Inconsistent limited/unchanged flags")
    _check_parameters(row, value, config["fill"])
    return PairRecord(
        uid,
        ref["filename"],
        ref["text"],
        int(ref["input_width"]),
        row["original_path"],
        row["corrupted_path"],
        row["corrupted_sha256"],
        kind,
        severity,
        row["parameters"],
    )


def _read_pairs(path: Path, sources: dict, config: dict) -> Iterator[PairRecord]:
    remaining = {uid: _expected(config, uid) for uid in sources}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if len(set(header)) != len(header) or not REQUIRED.issubset(header):
            raise ValueError(f"Missing or duplicate columns: {path}")
        for fields in reader:
            location = f"{path}:{reader.line_num}"
            if len(fields) != len(header):
                raise ValueError(f"{location}: Wrong number of columns")
            row = dict(zip(header, fields, strict=True))
            uid = row["source_id"]
            variant = row["corruption_type"], row["severity"]
            try:
                if uid not in remaining:
                    raise ValueError("Unknown source_id")
                if variant not in remaining[uid]:
                    raise ValueError("Duplicate or unexpected variant")
                remaining[uid].remove(variant)
                yield _record(row, sources[uid], config)
            except ValueError as exc:
                raise ValueError(f"{location} {uid} {variant}: {exc}") from exc
    for uid, missing in remaining.items():
        if missing:
            raise ValueError(f"{path}: Missing variant for {uid}: {min(missing)}")


def _check_counts(report: dict, config: dict, split: str, counts: Counter) -> None:
    distribution = report["distribution"]
    selected = {k: v for k, v in distribution.items() if k.startswith(f"{split}/")}
    per_source = len(VARIANTS) if config["mode"] == "full" else 1
    if (
        selected != dict(counts)
        or report["copies"] != sum(distribution.values())
        or report["copies"] != per_source * report["processed"]
        or report["processed"] != report["source_images"]
        or set(report["manifest_sha256"]) != set(config["splits"])
        or {k.split("/")[0] for k in distribution} != set(config["splits"])
    ):
        raise ValueError(f"Inconsistent report.json counts for {split}")


def verified_pairs(
    root: Path, split: str, processed: Path, source: CyrillicDataset
) -> Iterator[PairRecord]:
    """Stream metadata to exhaustion before publishing the selected dataset."""
    report = _json(run_file(root, "report.json"))
    try:
        if report["status"] != "complete" or report["error_count"] or report["errors"]:
            raise ValueError("Incomplete Corruptor run: see report.json")
        config = _config(root, split, processed)
        path = run_file(root, f"{split}/manifest.csv")
        _checksum(path, report["manifest_sha256"][split])
        sources = _sources(source, config)
        counts = Counter()
        for record in _read_pairs(path, sources, config):
            counts[f"{split}/{record.corruption_type}/{record.severity}"] += 1
            yield record
        _check_counts(report, config, split, counts)
    except (KeyError, TypeError, AttributeError, csv.Error) as exc:
        raise ValueError(f"Malformed metadata for {root}/{split}: {exc}") from exc
