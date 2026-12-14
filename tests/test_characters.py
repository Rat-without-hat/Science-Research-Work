"""Small offline tests of the complete character recognition pipeline."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw, ImageOps
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_project.config import ALPHABET, SPLITS, Config
from ml_project.data import load_datasets, load_split, prepare_image
from ml_project.evaluation import evaluate
from ml_project.inference import load_model, predict
from ml_project.models import CharacterCNN
from ml_project.training import run_experiment
from ml_project.utils import select_device

CPU = torch.device("cpu")


def _config(root: Path) -> Config:
    return Config(
        seed=9,
        epochs=2,
        batch_size=32,
        learning_rate=0.001,
        depths=[2, 3],
        device="cpu",
        data_dir=str(root),
    )


@pytest.fixture
def dataset(tmp_path: Path) -> Config:
    """Create distinct tiny patterns without relying on installed fonts."""
    for split_id, split in enumerate(SPLITS):
        for i, label in enumerate(ALPHABET):
            folder = tmp_path / "crops" / split / label.lower()
            folder.mkdir(parents=True)
            image = Image.new("L", (20, 20), 255)
            draw = ImageDraw.Draw(image)
            draw.rectangle((1, 1, 18, 18), outline=0)
            draw.point((2 + i % 12, 2 + i // 12 + 4 * split_id), fill=0)
            image.save(folder / "example.png")
    return _config(tmp_path / "crops")


@pytest.mark.parametrize("depth", [2, 3])
def test_forward(depth: int) -> None:
    assert len(set(ALPHABET)) == 43
    model = CharacterCNN(depth)
    output = model(torch.rand(3, 1, 32, 32))
    assert output.shape == (3, 43)
    assert torch.isfinite(output).all()


@pytest.mark.parametrize(
    "options",
    [
        {"epochs": 0},
        {"batch_size": -1},
        {"depths": [4]},
        {"depths": []},
        {"depths": [2, 2]},
        {"learning_rate": float("nan")},
        {"device": "tpu"},
        {"data_dir": None},
        {"data_dir": "  "},
    ],
)
def test_invalid_config(options: dict) -> None:
    with pytest.raises(ValueError):
        replace(_config(Path("images")), **options)


def test_device_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert select_device("auto") == select_device("mps") == CPU


def test_preprocess_transparent_and_blank() -> None:
    image = Image.new("RGBA", (30, 60), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="Empty"):
        prepare_image(image)
    ImageDraw.Draw(image).rectangle((1, 1, 10, 20), fill="black")
    crop = prepare_image(image)
    assert crop.size == (32, 32)
    assert crop.getbbox() == (9, 3, 22, 29)


def test_data_and_leakage(dataset: Config) -> None:
    sets = load_datasets(dataset)
    assert sets["train"].augment is not None
    for name in ("val", "test"):
        data = sets[name]
        assert data.augment is None
        assert data[0][0].shape == (1, 32, 32)
        assert torch.equal(data[0][0], data[0][0])
        assert sorted(label for _, label in data.items) == list(range(43))
    root = Path(dataset.data_dir)
    (root / "test/0/example.png").write_bytes(
        (root / "train/0/example.png").read_bytes()
    )
    with pytest.raises(ValueError, match="Identical crops"):
        load_datasets(dataset)


def test_missing_and_unknown_classes(tmp_path: Path) -> None:
    (tmp_path / "val").mkdir()
    with pytest.raises(ValueError, match="Missing classes"):
        load_split(_config(tmp_path), "val")
    (tmp_path / "val" / "unknown").mkdir()
    with pytest.raises(ValueError, match="Unknown character"):
        load_split(_config(tmp_path), "val")


def test_metrics_on_partial_last_batch() -> None:
    logits = torch.eye(43) * 2
    logits[1] = logits[0]
    labels = torch.arange(43)
    loader = DataLoader(TensorDataset(logits, labels), batch_size=20)
    model = nn.Identity()
    scores = evaluate(model, loader, CPU, detailed=True)
    assert scores["loss"] == pytest.approx(
        nn.functional.cross_entropy(logits, labels).item()
    )
    assert scores["accuracy"] == pytest.approx(42 / 43)
    assert scores["macro_f1"] == pytest.approx((41 + 2 / 3) / 43)
    assert scores["confusion_matrix"][1][0] == 1
    assert not model.training


def test_training_round_trip(dataset: Config, tmp_path: Path) -> None:
    output = tmp_path / "run"
    summary = run_experiment(dataset, output)
    assert Config.load(output / "config.json") == dataset
    best = max(summary["experiments"], key=lambda x: x["val"]["macro_f1"])
    assert summary["checkpoint"] == f"cnn{best['depth']}/best.pt"
    path = output / summary["checkpoint"]
    saved = torch.load(path, weights_only=True)
    history = json.loads((path.parent / "history.json").read_text())
    assert len(history) == dataset.epochs
    assert saved["epoch"] == max(history, key=lambda x: x["val"]["macro_f1"])["epoch"]
    model = load_model(path, CPU)
    assert not model.training
    test = load_split(dataset, "test")
    assert evaluate(model, DataLoader(test, dataset.batch_size), CPU) == summary["test"]
    image = Path(dataset.data_dir) / "test/0/example.png"
    with Image.open(image) as crop:
        ranks = predict(model, crop, top_k=43)
    with torch.inference_mode():
        expected = model(test[0][0].unsqueeze(0)).softmax(dim=1)[0]
    assert math.isclose(sum(row["score"] for row in ranks), 1.0, abs_tol=1e-6)
    assert [row["character"] for row in ranks] == [
        ALPHABET[i] for i in expected.argsort(descending=True)
    ]
    assert [row["score"] for row in ranks] == pytest.approx(
        expected.sort(descending=True).values.tolist()
    )
    with pytest.raises(FileExistsError):
        run_experiment(dataset, output)


def test_invalid_prediction_and_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="top_k"):
        predict(CharacterCNN(2), Image.new("L", (10, 10)), 0)
    path = tmp_path / "invalid.pt"
    torch.save({"format_version": 1, "image_size": 32, "alphabet": "ABC"}, path)
    with pytest.raises(ValueError, match="Incompatible"):
        load_model(path, CPU)


def test_portable_handwriting_config(dataset: Config) -> None:
    config = Config.load(Path(__file__).parents[1] / "configs/portable.json")
    assert config.data_dir == "data/processed/handwriting"
    assert config.device == "cpu"
    datasets = load_datasets(replace(config, data_dir=dataset.data_dir))
    for split in SPLITS:
        assert len(datasets[split]) == len(ALPHABET)


def test_legacy_font_config_rejected(tmp_path: Path) -> None:
    path = tmp_path / "obsolete.json"
    path.write_text('{"fonts": {"train": ["cmr10.ttf"]}}')
    with pytest.raises(ValueError, match="Obsolete"):
        Config.load(path)


def test_reject_printed_weights_with_same_alphabet(tmp_path: Path) -> None:
    path = tmp_path / "printed.pt"
    torch.save({"format_version": 1, "image_size": 32, "alphabet": ALPHABET}, path)
    with pytest.raises(ValueError, match="handwritten"):
        load_model(path, CPU)


def test_handwritten_strokes_and_polarity() -> None:
    image = Image.new("L", (80, 90), 255)
    draw = ImageDraw.Draw(image)
    draw.line([(10, 70), (33, 24), (43, 35), (62, 70)], fill=0, width=4)
    draw.line([(22, 52), (50, 50)], fill=0, width=3)
    assert (
        prepare_image(image).tobytes()
        == prepare_image(ImageOps.invert(image)).tobytes()
    )


def test_missing_handwriting_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Prepare handwritten"):
        load_split(_config(tmp_path), "train")


@pytest.mark.parametrize(
    "kind, candidates", [("digit", ALPHABET[:10]), ("letter", ALPHABET[10:])]
)
def test_known_field_type(kind: str, candidates: str) -> None:
    model = CharacterCNN(3).eval()
    image = Image.new("L", (24, 24), 255)
    ImageDraw.Draw(image).line((3, 5, 14, 18), width=3, fill=0)
    full = predict(model, image, top_k=len(ALPHABET))
    allowed = [r for r in full if r["character"] in candidates]
    scores = predict(model, image, top_k=len(candidates), kind=kind)
    assert [r["character"] for r in scores] == [r["character"] for r in allowed]
    total = sum(r["score"] for r in allowed)
    assert [r["score"] for r in scores] == pytest.approx(
        [r["score"] / total for r in allowed]
    )
    with pytest.raises(ValueError, match="top_k"):
        predict(model, image, top_k=len(candidates) + 1, kind=kind)
    with pytest.raises(ValueError, match="kind"):
        predict(model, image, kind="unknown")
