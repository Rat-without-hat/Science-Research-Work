"""Prepare handwritten Russian characters from local CoMNIST and MNIST archives."""

import hashlib
import random
from collections import Counter
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Iterator
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .config import ALPHABET, SPLITS
from .data import prepare_image
from .utils import write_json


def _letters(archive: ZipFile, seed: int) -> Iterator[tuple[str, str, bytes]]:
    samples = []
    for name in sorted(archive.namelist()):
        path = PurePosixPath(name)
        label = path.parent.name
        if (
            path.parent.parent.name == "Cyrillic"
            and path.suffix.lower() == ".png"
            and len(label) == 1
            and label in ALPHABET[10:]
        ):
            samples.append((path.stem.lstrip("_")[:5], label, name))
    # Keep adjacent submission IDs together. These are not writer IDs.
    groups = sorted({group for group, _, _ in samples})
    random.Random(seed).shuffle(groups)
    partitions = {
        group: "train"
        if i < len(groups) * 8 // 10
        else "val"
        if i < len(groups) * 9 // 10
        else "test"
        for i, group in enumerate(groups)
    }
    for group, label, name in samples:
        yield partitions[group], label, archive.read(name)


def _digits(path: Path, seed: int) -> Iterator[tuple[str, str, bytes]]:
    rng = np.random.default_rng(seed)
    with np.load(path, allow_pickle=False) as data:
        for source in ("train", "test"):
            images, labels = data[f"x_{source}"], data[f"y_{source}"]
            for digit in range(10):
                indices = rng.permutation(np.flatnonzero(labels == digit))
                # Match the order of magnitude of the letter counts per class.
                for i, index in enumerate(indices[: 450 if source == "train" else 60]):
                    split = (
                        "test" if source == "test" else ("train" if i < 400 else "val")
                    )
                    image = Image.fromarray(255 - images[index])
                    buffer = BytesIO()
                    image.save(buffer, format="PNG")
                    yield split, str(digit), buffer.getvalue()


def prepare_handwriting(raw: Path, output: Path, seed: int) -> dict:
    """Create reproducible, non-overlapping PNG folders without modifying raw data."""
    if output.exists():
        raise FileExistsError(f"Dataset already exists: {output}")
    raw_hashes = {}
    for name in ("comnist.zip", "mnist.npz"):
        with (raw / name).open("rb") as file:
            raw_hashes[name] = hashlib.file_digest(file, "sha256").hexdigest()
    seen = set()
    counts = {split: Counter() for split in SPLITS}
    skipped = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "handwriting"
        for split in SPLITS:
            for label in ALPHABET:
                (root / split / label).mkdir(parents=True)
        # The original archive uses UTF-8 filenames without the UTF-8 flag.
        with ZipFile(raw / "comnist.zip", metadata_encoding="utf-8") as archive:
            for source in (_letters(archive, seed), _digits(raw / "mnist.npz", seed)):
                for split, label, png in source:
                    with Image.open(BytesIO(png)) as image:
                        try:
                            crop = prepare_image(image)
                        except ValueError:
                            skipped["empty"] += 1
                            continue
                    digest = hashlib.sha256(crop.tobytes()).digest()
                    if digest in seen:
                        skipped["duplicate"] += 1
                        continue
                    seen.add(digest)
                    counts[split][label] += 1
                    target = root / split / label / f"{counts[split][label]:04d}.png"
                    target.write_bytes(png)
        for split, labels in counts.items():
            missing = set(ALPHABET) - labels.keys()
            if missing:
                raise ValueError(f"Missing classes in {split}: {sorted(missing)}")
        report = {
            "seed": seed,
            "sha256": raw_hashes,
            "counts": counts,
            "skipped": skipped,
        }
        write_json(root / "manifest.json", report)
        root.rename(output)
    return report
