"""Lazy single-sided and paired loading of prepared Cyrillic line images."""

import hashlib
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import Literal, NamedTuple

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

from .cyrillic_data import (
    DEFAULT_BUCKET_MULTIPLIER,
    PROCESSED,
    CyrillicDataset,
    LineSample,
    collate_fn,
    make_line_loader,
    pad_lines,
)
from .paired_manifest import (
    MAX_LEVEL,
    SEVERITIES,
    SHA256,
    PairRecord,
    run_file,
    verified_pairs,
)
from .prepare_cyrillic import HEIGHT

LoadMode = Literal["original", "corrupted", "paired"]


class PairedLineSample(NamedTuple):
    """One source or variant. A missing side is always None."""

    original: Tensor | None
    corrupted: Tensor | None
    target: Tensor
    text: str
    filename: str
    source_id: str
    corruption_type: str | None
    severity: str | None


def _load_png(root: Path, relative: str, width: int, checksum: str) -> Tensor:
    try:
        data = BytesIO(run_file(root, relative).read_bytes())
        with Image.open(data, formats=["PNG"]) as image:
            if (
                image.mode != "L"
                or image.size != (width, HEIGHT)
                or image.is_animated
                or "transparency" in image.info
            ):
                raise ValueError(f"Expected grayscale PNG {width}x{HEIGHT}")
            image.verify()
        # Pillow requires reopening after checking PNG chunk integrity.
        with Image.open(data, formats=["PNG"]) as image:
            if hashlib.sha256(image.tobytes()).hexdigest() != checksum:
                raise ValueError("Pixel SHA-256 mismatch")
            return pil_to_tensor(image).to(torch.float32).div_(255)
    except FileNotFoundError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid PNG {relative}: {exc}") from exc


class PairedCyrillicDataset(Dataset[PairedLineSample]):
    """Check all split metadata first, then read only requested PNGs on access."""

    def __init__(
        self,
        root: Path,
        split: str,
        *,
        processed: Path = PROCESSED,
        mode: LoadMode = "paired",
        corruption_type: str | None = None,
        severity: str | None = None,
        source_ids: Iterable[str] | None = None,
    ) -> None:
        if mode not in ("original", "corrupted", "paired"):
            raise ValueError(f"Unknown loading mode: {mode}")
        if corruption_type is not None and (
            not isinstance(corruption_type, str) or corruption_type not in MAX_LEVEL
        ):
            raise ValueError(f"Unknown corruption type: {corruption_type}")
        if severity is not None and severity not in SEVERITIES:
            raise ValueError(f"Unknown severity: {severity}")
        requested = None
        if source_ids is not None:
            if isinstance(source_ids, str):
                raise ValueError("Pass source_ids as a collection of SHA-256 strings")
            try:
                requested = set(source_ids)
            except TypeError as exc:
                raise ValueError("Invalid source_ids collection") from exc
            if not requested or any(
                not isinstance(uid, str) or not SHA256.fullmatch(uid)
                for uid in requested
            ):
                raise ValueError("Expected nonempty source_ids with SHA-256 strings")

        self.root = Path(root).resolve(strict=True)
        self.mode = mode
        # The baseline constructor validates CTC metadata without reading the archive.
        source = CyrillicDataset(split, processed=processed)
        self.codec = source.codec
        self.rows: list[PairRecord] = []
        matched = set()
        for row in verified_pairs(self.root, split, processed, source):
            if (
                (corruption_type is not None and row.corruption_type != corruption_type)
                or (severity is not None and row.severity != severity)
                or (requested is not None and row.source_id not in requested)
                or (mode == "original" and row.source_id in matched)
            ):
                continue
            self.rows.append(row)
            matched.add(row.source_id)
        if requested and requested - matched:
            raise ValueError(f"No matching record for {min(requested - matched)}")
        if not self.rows:
            raise ValueError(
                f"No matching records for {split}/{corruption_type}/{severity}"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> PairedLineSample:
        row = self.rows[index]
        original = corrupted = None
        if self.mode != "corrupted":
            original = _load_png(self.root, row.original_path, row.width, row.source_id)
        if self.mode != "original":
            corrupted = _load_png(
                self.root, row.corrupted_path, row.width, row.corrupted_sha256
            )
        return PairedLineSample(
            original,
            corrupted,
            torch.tensor(self.codec.encode(row.text), dtype=torch.long),
            row.text,
            row.filename,
            row.source_id,
            row.corruption_type if corrupted is not None else None,
            row.severity if corrupted is not None else None,
        )


class PairedLineBatch(NamedTuple):
    """Aligned images, shared CTC fields and per-example identifiers."""

    original_images: Tensor | None
    corrupted_images: Tensor | None
    targets: Tensor
    input_lengths: Tensor
    target_lengths: Tensor
    widths: Tensor
    texts: list[str]
    filenames: list[str]
    source_ids: list[str]
    corruption_types: list[str | None]
    severities: list[str | None]

    def valid_mask(self, device: torch.device | str | None = None) -> Tensor:
        """Return a boolean [B, 1, H, W] view, true only before right padding."""
        images = self.original_images
        if images is None:
            images = self.corrupted_images
        assert images is not None
        widths = self.widths.to(device=device)
        columns = torch.arange(images.size(-1), device=widths.device)
        return (columns < widths[:, None, None, None]).expand_as(images)


def paired_collate_fn(samples: list[PairedLineSample]) -> PairedLineBatch:
    """Collate CTC targets once and pad both sides in the same order."""
    if not samples:
        raise ValueError("Empty batch")
    originals = [s.original for s in samples if s.original is not None]
    corrupted = [s.corrupted for s in samples if s.corrupted is not None]
    if not (originals or corrupted) or any(
        side and len(side) != len(samples) for side in (originals, corrupted)
    ):
        raise ValueError("Inconsistent image sides within batch")
    batch = collate_fn(
        [
            LineSample(image, s.target, s.text, s.filename)
            for image, s in zip(originals or corrupted, samples, strict=True)
        ]
    )
    corrupted_images = batch.images if corrupted else None
    if originals and corrupted:
        corrupted_images = pad_lines(corrupted, batch.widths.tolist())
    return PairedLineBatch(
        batch.images if originals else None,
        corrupted_images,
        batch.targets,
        batch.input_lengths,
        batch.target_lengths,
        batch.widths,
        batch.texts,
        batch.filenames,
        [s.source_id for s in samples],
        [s.corruption_type for s in samples],
        [s.severity for s in samples],
    )


def make_paired_loader(
    root: Path,
    split: str,
    *,
    processed: Path = PROCESSED,
    mode: LoadMode = "paired",
    corruption_type: str | None = None,
    severity: str | None = None,
    source_ids: Iterable[str] | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
    bucketing: bool = True,
    bucket_size_multiplier: int = DEFAULT_BUCKET_MULTIPLIER,
) -> DataLoader[PairedLineBatch]:
    """Build one split loader with baseline shuffling and width bucketing."""
    dataset = PairedCyrillicDataset(
        root,
        split,
        processed=processed,
        mode=mode,
        corruption_type=corruption_type,
        severity=severity,
        source_ids=source_ids,
    )
    return make_line_loader(
        dataset,
        (row.width for row in dataset.rows),
        split,
        paired_collate_fn,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
        bucketing=bucketing,
        bucket_size_multiplier=bucket_size_multiplier,
    )
