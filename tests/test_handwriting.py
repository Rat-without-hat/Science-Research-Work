"""Offline checks for CoMNIST and MNIST preparation."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from ml_project.config import ALPHABET, SPLITS
from ml_project.handwriting import prepare_handwriting


def _png(pixels: np.ndarray) -> bytes:
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, "PNG")
    return buffer.getvalue()


def test_prepare_archives(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    archive_path = tmp_path / "comnist.zip"
    with ZipFile(archive_path, "w") as archive:
        for i in range(10):
            for char in ALPHABET[10:]:
                png = _png(rng.integers(0, 256, (12, 12), dtype=np.uint8))
                archive.writestr(f"Cyrillic/{char}/{i:05d}-id.png", png)
        archive.writestr("Cyrillic/Я/00009-copy.png", png)
        archive.writestr("Cyrillic/Ё/00002-empty.png", _png(np.zeros((8, 8), "uint8")))
        archive.writestr("Cyrillic/I/00010.png", b"ignored")
        archive.writestr("Latin/A/00011.png", b"ignored")
    digits = rng.integers(0, 256, (4020, 10, 10), dtype=np.uint8)
    np.savez(
        tmp_path / "mnist.npz",
        x_train=digits[:4010],
        y_train=np.arange(4010) % 10,
        x_test=digits[4010:],
        y_test=np.arange(10),
    )
    output = tmp_path / "processed"
    report = prepare_handwriting(tmp_path, output, seed=7)
    assert report["skipped"] == {"empty": 1, "duplicate": 1}
    for split, expected in zip(SPLITS, (8, 1, 1)):
        counts = report["counts"][split]
        assert set(counts) == set(ALPHABET)
        assert all(counts[c] == expected for c in ALPHABET[10:])
        assert counts["7"] == (400 if split == "train" else 1)
    with Image.open(output / "test/7/0001.png") as image:
        np.testing.assert_array_equal(np.asarray(image), 255 - digits[4017])
    with pytest.raises(FileExistsError):
        prepare_handwriting(tmp_path, output, seed=7)


def test_bad_archive_leaves_no_partial_dataset(tmp_path: Path) -> None:
    with ZipFile(tmp_path / "comnist.zip", "w") as archive:
        archive.writestr("Latin/A/sample.png", b"ignored")
    empty = np.array([])
    np.savez(
        tmp_path / "mnist.npz", x_train=empty, y_train=empty, x_test=empty, y_test=empty
    )
    output = tmp_path / "processed"
    with pytest.raises(ValueError, match="Missing classes"):
        prepare_handwriting(tmp_path, output, seed=42)
    assert not output.exists()
