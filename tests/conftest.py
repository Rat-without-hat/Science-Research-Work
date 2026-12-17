"""Small reproducible line fixtures for integration tests."""

import csv

import pytest
import torch
from PIL import Image, ImageDraw

from ml_project.cyrillic_audit import save_csv
from ml_project.prepare_cyrillic import REVIEW_FILES, prepare_cyrillic


@pytest.fixture
def line_manifests(tmp_path):
    archive, docs, processed = (tmp_path / name for name in ("archive", "docs", "data"))
    docs.mkdir()
    for name in REVIEW_FILES:
        save_csv(docs / name, [], ("split",))
    for split_index, split in enumerate(("train", "val", "test")):
        folder = archive / split
        folder.mkdir(parents=True)
        with folder.with_suffix(".tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            for index in range(2):
                filename = f"{index}.png"
                image = Image.new("L", (33 + 2 * index, 32), 255)
                draw = ImageDraw.Draw(image)
                draw.rectangle((7, 6 + split_index, 18 + index, 24), fill=15)
                image.save(folder / filename)
                writer.writerow([filename, "Ё"])
    prepare_cyrillic(archive, docs, processed)
    return archive, processed


@pytest.fixture
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def trained_lines(tmp_path, line_manifests, single_thread):
    from ml_project.crnn_training import train_crnn
    from ml_project.line_runs import LineTrainingConfig
    from ml_project.restoration_training import train_autoencoder

    archive, processed = line_manifests
    config = LineTrainingConfig(epochs=1, batch_size=2, device="cpu")
    crnn, dae = tmp_path / "crnn", tmp_path / "dae"
    train_crnn(config, crnn, archive=archive, processed=processed)
    history = train_autoencoder(
        config, dae, archive=archive, processed=processed, crnn_checkpoint=crnn / "best.pt",
    )
    return crnn, dae, history
