"""PyTorch batches for the prepared Cyrillic line manifests."""

import json
import random
from collections.abc import Callable, Iterable, Iterator
from itertools import batched
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms.functional import pil_to_tensor

from .config import SPLITS
from .cyrillic_audit import read_csv
from .cyrillic_eda import text_counts
from .prepare_cyrillic import HEIGHT, STRIDE, load_line

ARCHIVE = Path("data/archive")
PROCESSED = Path("data/processed/cyrillic")
DEFAULT_BUCKET_MULTIPLIER = 100


class TextCodec:
    """Encode annotations using the training alphabet, reserving zero for CTC."""

    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        self._initialize(data, str(path))

    @classmethod
    def from_mapping(cls, mapping: dict[str, int]) -> "TextCodec":
        """Reconstruct the training alphabet embedded in a checkpoint."""
        codec = cls.__new__(cls)
        codec._initialize(
            {"source": "train", "blank": 0, "char_to_id": mapping}, "checkpoint"
        )
        return codec

    def mapping(self) -> dict[str, int]:
        """Return a copy of the symbol-to-index mapping."""
        return self._char_to_id.copy()

    def _initialize(self, data: object, location: str) -> None:
        if not isinstance(data, dict):
            raise ValueError(f"Invalid CTC alphabet: {location}")
        mapping = data.get("char_to_id")
        if (
            data.get("source") != "train"
            or type(data.get("blank")) is not int
            or data["blank"] != 0
            or not isinstance(mapping, dict)
            or not mapping
            or any(
                not isinstance(c, str) or len(c) != 1 or type(i) is not int
                for c, i in mapping.items()
            )
            or set(mapping.values()) != set(range(1, len(mapping) + 1))
        ):
            raise ValueError(f"Invalid CTC alphabet: {location}")
        self.blank = data["blank"]
        self.num_classes = len(mapping) + 1
        self._char_to_id = mapping
        self._id_to_char = {i: c for c, i in mapping.items()}

    def encode(self, text: str) -> list[int]:
        """Return one non-blank ID per code point, preserving all whitespace."""
        try:
            return [self._char_to_id[c] for c in text]
        except KeyError as exc:
            raise ValueError(f"Unknown character: {exc.args[0]!r}") from exc

    def decode(self, ids: Iterable[int] | Tensor) -> str:
        """Invert annotation encoding without collapsing repeated labels."""
        if isinstance(ids, Tensor):
            if ids.ndim != 1:
                raise ValueError("Expected a single target sequence")
            ids = ids.tolist()
        chars = []
        for i in ids:
            if type(i) is not int or i not in self._id_to_char:
                raise ValueError(f"Invalid target ID: {i!r}")
            chars.append(self._id_to_char[i])
        return "".join(chars)


class LineSample(NamedTuple):
    """One unpadded line with its exact annotation and source identifier."""

    image: Tensor
    target: Tensor
    text: str
    filename: str


class CyrillicDataset(Dataset[LineSample]):
    """Keep manifest metadata in memory and replay each image on access."""

    def __init__(
        self, split: str, *, archive: Path = ARCHIVE, processed: Path = PROCESSED
    ):
        if split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        self.archive = archive
        self.codec = TextCodec(processed / "alphabet.json")
        self.rows = read_csv(processed / f"{split}.csv")
        if not self.rows:
            raise ValueError(f"Empty manifest: {split}")
        for row in self.rows:
            chars, words, repeats = text_counts(row["text"])
            steps = int(row["input_width"]) // STRIDE
            if (
                row["split"] != split
                or row["reason"]
                or not words
                or int(row["input_height"]) != HEIGHT
                or int(row["chars"]) != chars
                or int(row["repeats"]) != repeats
                or int(row["ctc_min"]) != chars + repeats
                or int(row["steps"]) != steps
                or steps < chars + repeats
            ):
                raise ValueError(f"Invalid manifest row: {split}/{row['filename']}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> LineSample:
        row = self.rows[index]
        target = torch.tensor(self.codec.encode(row["text"]), dtype=torch.long)
        image = pil_to_tensor(load_line(self.archive, row)).to(torch.float32).div_(255)
        return LineSample(image, target, row["text"], row["filename"])


class LineBatch(NamedTuple):
    """Right-padded images, concatenated CTC targets and per-line metadata."""

    images: Tensor
    targets: Tensor
    input_lengths: Tensor
    target_lengths: Tensor
    widths: Tensor
    texts: list[str]
    filenames: list[str]


def pad_lines(lines: list[Tensor], widths: list[int]) -> Tensor:
    """Right-pad aligned grayscale lines with white, preserving sample order."""
    images = torch.ones((len(lines), 1, HEIGHT, max(widths)), dtype=torch.float32)
    for dest, line, width in zip(images, lines, widths, strict=True):
        if line.shape != (1, HEIGHT, width):
            raise ValueError(f"Expected shape [1, {HEIGHT}, {width}], got {line.shape}")
        dest[..., :width] = line
    return images


def valid_pixel_mask(images: Tensor, widths: Tensor) -> Tensor:
    """Return a broadcastable view of each line before right padding."""
    widths = widths.to(images.device)
    columns = torch.arange(images.size(-1), device=images.device)
    return (columns < widths[:, None, None, None]).expand_as(images)


def collate_fn(samples: list[LineSample]) -> LineBatch:
    """Pad with white on the right, retaining the original time axis per line."""
    if not samples:
        raise ValueError("Empty batch")
    widths = [sample.image.size(-1) for sample in samples]
    images = pad_lines([s.image for s in samples], widths)
    widths_tensor = torch.tensor(widths, dtype=torch.long)
    return LineBatch(
        images=images,
        targets=torch.cat([s.target for s in samples]),
        input_lengths=widths_tensor // STRIDE,
        target_lengths=torch.tensor(
            [s.target.numel() for s in samples], dtype=torch.long
        ),
        widths=widths_tensor,
        texts=[s.text for s in samples],
        filenames=[s.filename for s in samples],
    )


class WidthBucketBatchSampler(Sampler[list[int]]):
    """Group similar widths locally for training or globally for evaluation."""

    def __init__(
        self,
        widths: Iterable[int],
        batch_size: int = 32,
        bucket_size_multiplier: int = DEFAULT_BUCKET_MULTIPLIER,
        *,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        for value in (batch_size, bucket_size_multiplier):
            if type(value) is not int or value < 1:
                raise ValueError(
                    "batch_size and bucket_size_multiplier must be positive integers"
                )
        self.widths = tuple(widths)
        if any(type(w) is not int or w < 1 for w in self.widths):
            raise ValueError("Expected positive integer widths")
        self.batch_size = batch_size
        self.bucket_size = batch_size * bucket_size_multiplier
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return (len(self.widths) + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        """Select a zero-based epoch. Iteration never advances this value."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def _short_batch_start(
        self, ordered: list[int], remainder: int, rng: random.Random
    ) -> int:
        """Choose a contiguous short batch without bridging avoidable width gaps."""
        size = self.batch_size
        low, high = 0, len(ordered) - remainder
        # A boundary at k*size precedes the short batch. A boundary at
        # k*size + remainder follows it. Other gaps cannot separate batches.
        gaps = []
        for i in range(1, len(ordered)):
            if i % size not in (0, remainder):
                continue
            left, right = self.widths[ordered[i - 1]], self.widths[ordered[i]]
            if right >= 2 * left:
                gaps.append((right / left, i))
        # If constraints conflict, keep the largest relative jumps intact.
        for _, i in sorted(gaps, reverse=True):
            if i % size == 0 and i <= high:
                low = max(low, i)
            elif i % size == remainder and i - remainder >= low:
                high = min(high, i - remainder)
        return rng.randrange(low, high + 1, size)

    def __iter__(self) -> Iterator[list[int]]:
        indices = list(range(len(self.widths)))
        if not self.shuffle:
            indices.sort(key=self.widths.__getitem__)
            return map(list, batched(indices, self.batch_size))

        rng = random.Random(self.seed + self.epoch)
        rng.shuffle(indices)
        single_pool = 1 < self.batch_size < len(indices) <= self.bucket_size
        batches: list[list[int]] = []
        for group in batched(indices, self.bucket_size):
            remainder = len(group) % self.batch_size
            if single_pool:
                # Limit rank noise as the number of batches grows. The
                # multiplier is always below two, so distinct bands stay apart.
                jitter = 2 / len(self)
                ordered = sorted(
                    group, key=lambda i: self.widths[i] * (1 + jitter * rng.random())
                )
            else:
                ordered = sorted(group, key=self.widths.__getitem__)
            if remainder:
                ranks = (
                    sorted(group, key=self.widths.__getitem__)
                    if single_pool
                    else ordered
                )
                start = self._short_batch_start(ranks, remainder, rng)
                batches.append(ordered[start : start + remainder])
                del ordered[start : start + remainder]
            batches.extend(map(list, batched(ordered, self.batch_size)))
        if single_pool:
            for batch in batches:
                batch.sort(key=self.widths.__getitem__)
        rng.shuffle(batches)
        return iter(batches)


def make_line_loader[Sample, Batch](
    dataset: Dataset[Sample],
    widths: Iterable[int],
    split: str,
    collate: Callable[[list[Sample]], Batch],
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
    bucketing: bool = True,
    bucket_size_multiplier: int = DEFAULT_BUCKET_MULTIPLIER,
) -> DataLoader[Batch]:
    """Apply the same sampling and worker settings to any line dataset."""
    train = split == "train"
    if bucketing:
        sampler = WidthBucketBatchSampler(
            widths,
            batch_size,
            bucket_size_multiplier,
            shuffle=train,
            seed=seed,
        )
        batching = {"batch_sampler": sampler}
    else:
        batching = {"batch_size": batch_size, "shuffle": train}
    return DataLoader(
        dataset,
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate,
        **batching,
    )


def make_loaders(
    *,
    archive: Path = ARCHIVE,
    processed: Path = PROCESSED,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
    bucketing: bool = True,
    bucket_size_multiplier: int = DEFAULT_BUCKET_MULTIPLIER,
    splits: tuple[str, ...] = SPLITS,
    limits: dict[str, int | None] | None = None,
) -> dict[str, DataLoader[LineBatch]]:
    """Load selected splits, optionally taking seeded subsets before batching."""
    loaders = {}
    for split in splits:
        dataset = CyrillicDataset(split, archive=archive, processed=processed)
        limit = (limits or {}).get(split)
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Split limits must be positive integers")
        if limit is not None and limit < len(dataset):
            indices = sorted(random.Random(seed).sample(range(len(dataset)), limit))
            dataset.rows = [dataset.rows[index] for index in indices]
        loaders[split] = make_line_loader(
            dataset,
            (int(row["input_width"]) for row in dataset.rows),
            split,
            collate_fn,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
            bucketing=bucketing,
            bucket_size_multiplier=bucket_size_multiplier,
        )
    return loaders
