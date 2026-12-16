"""PyTorch batches for the prepared Cyrillic line manifests."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import pil_to_tensor

from .config import SPLITS
from .cyrillic_audit import read_csv
from .cyrillic_eda import text_counts
from .prepare_cyrillic import HEIGHT, STRIDE, load_line

ARCHIVE = Path("data/archive")
PROCESSED = Path("data/processed/cyrillic")


class TextCodec:
    """Encode annotations using the training alphabet, reserving zero for CTC."""

    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid CTC alphabet: {path}")
        mapping = data.get("char_to_id")
        if (
            data.get("source") != "train"
            or type(data.get("blank")) is not int
            or data["blank"] != 0
            or not isinstance(mapping, dict)
            or not mapping
            or any(len(c) != 1 or type(i) is not int for c, i in mapping.items())
            or set(mapping.values()) != set(range(1, len(mapping) + 1))
        ):
            raise ValueError(f"Invalid CTC alphabet: {path}")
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


def collate_fn(samples: list[LineSample]) -> LineBatch:
    """Pad with white on the right, retaining the original time axis per line."""
    if not samples:
        raise ValueError("Empty batch")
    widths = [sample.image.size(-1) for sample in samples]
    images = torch.ones((len(samples), 1, HEIGHT, max(widths)), dtype=torch.float32)
    for dest, sample, width in zip(images, samples, widths, strict=True):
        dest[..., :width] = sample.image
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


def make_loaders(
    *,
    archive: Path = ARCHIVE,
    processed: Path = PROCESSED,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
) -> dict[str, DataLoader[LineBatch]]:
    """Build independent loaders, shuffling only train with a local generator."""
    return {
        split: DataLoader(
            CyrillicDataset(split, archive=archive, processed=processed),
            batch_size=batch_size,
            shuffle=split == "train",
            generator=torch.Generator().manual_seed(seed),
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )
        for split in SPLITS
    }
