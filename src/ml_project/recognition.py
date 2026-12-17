"""Align decoded lines with image metadata, group scores and export JSONL."""

import json
import os
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from .cyrillic_data import CyrillicDataset, LineBatch
from .metrics import LineScore, MetricAccumulator, MetricResult, score_line
from .paired_data import PairedLineBatch
from .paired_manifest import SHA256


def source_index(dataset: CyrillicDataset) -> dict[str, str]:
    """Index prepared pixel hashes by filename once per baseline split."""
    index = {}
    seen = set()
    for row in dataset.rows:
        name, uid = row["filename"], row["input_sha256"]
        if name in index or uid in seen or not SHA256.fullmatch(uid):
            raise ValueError(f"Invalid or duplicate source: {name}")
        index[name] = uid
        seen.add(uid)
    return index


@dataclass(frozen=True, slots=True)
class RecognitionRecord(LineScore):
    """One scored image. Both variant labels are absent for originals."""

    source_id: str
    filename: str
    reference: str
    prediction: str
    corruption_type: str | None
    severity: str | None

    def __post_init__(self) -> None:
        if (self.corruption_type is None) != (self.severity is None):
            raise ValueError("Expected both corruption type and severity or neither")


def recognition_records(
    batch: LineBatch | PairedLineBatch,
    predictions: Sequence[str],
    *,
    source_ids: Mapping[str, str] | None = None,
    side: Literal["original", "corrupted"] | None = None,
) -> list[RecognitionRecord]:
    """Score one batch using its split index or an explicit paired image side."""
    if isinstance(predictions, str) or len(predictions) != len(batch.texts):
        raise ValueError("Expected one prediction per image")
    if isinstance(batch, LineBatch):
        if source_ids is None or side is not None:
            raise ValueError("LineBatch requires a source index and no side")
        ids = [source_ids[name] for name in batch.filenames]
    else:
        if source_ids is not None or side not in ("original", "corrupted"):
            raise ValueError("PairedLineBatch requires a side and supplies its own IDs")
        images = batch.original_images if side == "original" else batch.corrupted_images
        if images is None:
            raise ValueError(f"Missing {side} images")
        ids = batch.source_ids

    records = []
    for i, (uid, name, reference, prediction) in enumerate(
        zip(ids, batch.filenames, batch.texts, predictions, strict=True)
    ):
        kind = severity = None
        if isinstance(batch, PairedLineBatch) and side == "corrupted":
            kind, severity = batch.corruption_types[i], batch.severities[i]
            if not kind or not severity:
                raise ValueError("Missing corruption metadata")
        records.append(
            RecognitionRecord(
                source_id=uid,
                filename=name,
                reference=reference,
                prediction=prediction,
                corruption_type=kind,
                severity=severity,
                **asdict(score_line(reference, prediction)),
            )
        )
    return records


def write_jsonl(path: Path, records: Iterable[RecognitionRecord]) -> None:
    """Stream UTF-8 records and atomically publish a new file via a hard link."""
    path = path.absolute()
    if path.exists(follow_symlinks=False):
        raise FileExistsError(path)

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        suffix=".tmp",
        delete_on_close=False,
    ) as stream:
        for record in records:
            stream.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        # Keep the temporary name until context exit, but flush and close first.
        stream.close()
        # This fails atomically if another writer took the name during iteration.
        os.link(stream.name, path)


@dataclass(frozen=True, slots=True)
class GroupedResult:
    """Whole stream, originals and three partitions of corrupted images."""

    overall: MetricResult
    original: MetricResult
    by_type: dict[str, MetricResult]
    by_severity: dict[str, MetricResult]
    by_variant: dict[tuple[str, str], MetricResult]


class GroupedMetrics:
    """Count every supplied record once overall and once per relevant partition."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Start a new stream with no observed variants."""
        self._overall = MetricAccumulator()
        self._original = MetricAccumulator()
        self._types: defaultdict[str, MetricAccumulator] = defaultdict(
            MetricAccumulator
        )
        self._severities: defaultdict[str, MetricAccumulator] = defaultdict(
            MetricAccumulator
        )
        self._variants: defaultdict[tuple[str, str], MetricAccumulator] = defaultdict(
            MetricAccumulator
        )

    def update(self, record: RecognitionRecord) -> None:
        """Accumulate precomputed distances without keeping image identifiers."""
        self._overall.add_score(record)
        kind, level = record.corruption_type, record.severity
        if kind is None or level is None:
            self._original.add_score(record)
        else:
            self._types[kind].add_score(record)
            self._severities[level].add_score(record)
            self._variants[kind, level].add_score(record)

    def update_batch(self, records: Iterable[RecognitionRecord]) -> None:
        """Consume any iterable of scored records."""
        for record in records:
            self.update(record)

    def compute(self) -> GroupedResult:
        """Return independent snapshots for all observed groups."""
        return GroupedResult(
            overall=self._overall.compute(),
            original=self._original.compute(),
            by_type={k: v.compute() for k, v in self._types.items()},
            by_severity={k: v.compute() for k, v in self._severities.items()},
            by_variant={k: v.compute() for k, v in self._variants.items()},
        )
