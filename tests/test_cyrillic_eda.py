"""Small synthetic checks for the Cyrillic EDA and its CTC assumptions."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ml_project.cyrillic_eda import (
    ctc_grid,
    describe,
    outlier_flags,
    read_split,
    scaled_width,
    text_counts,
    width_profile,
)


@pytest.mark.parametrize(
    "text, counts",
    [
        ("", (0, 0, 0)),
        ("ёЁ", (2, 1, 0)),
        ("0005РР", (6, 1, 3)),
        (" Да,  да! ", (10, 2, 1)),
        ("аааа", (4, 1, 3)),
    ],
)
def test_text_counts(text, counts):
    assert text_counts(text) == counts


def test_read_split_preserves_text_and_order(tmp_path: Path):
    folder = tmp_path / "train"
    folder.mkdir()
    tsv = tmp_path / "train.tsv"
    content = 'b.png\t" Ёж "\r\na.png\tааа'.encode("utf-8-sig")
    tsv.write_bytes(content)
    for name, size in (("a.png", (4, 5)), ("b.png", (8, 3))):
        Image.new("L", size).save(folder / name)
    data = read_split(folder)
    assert data["text"].tolist() == [" Ёж ", "ааа"]
    assert data["width"].tolist() == [8, 4]
    assert data["height"].tolist() == [3, 5]
    assert data["ctc_min"].tolist() == [4, 5]
    assert tsv.read_bytes() == content


@pytest.mark.parametrize(
    "content",
    ["", "a.png\t ", "a.png", "b.png\tб", "a.png\tа\na.png\tб"],
)
def test_incomplete_pairs_raise(tmp_path, content):
    folder = tmp_path / "train"
    folder.mkdir()
    Image.new("L", (1, 1)).save(folder / "a.png")
    (tmp_path / "train.tsv").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        read_split(folder)


def test_statistics_and_zero_iqr():
    stats = describe(np.array([1, 3]))
    assert stats["mean"] == stats["median"] == 2
    assert stats["variance"] == stats["std"] == 1
    assert stats["p25"] == 1.5
    low, high, flags = outlier_flags(np.array([1, 1, 1, 1, 2]))
    assert low == high == 1
    assert flags.tolist() == [False, False, False, False, True]


def test_rounding_and_interval_boundaries():
    widths = scaled_width(np.array([1, 5, 7]), np.array([10, 2, 3]), 1)
    assert widths.tolist() == [1, 3, 2]
    with pytest.raises(ValueError):
        scaled_width(np.array([1]), np.array([0]), 32)
    rows = width_profile(np.array([15, 16, 17, 48]), np.array([1, 2, 4, 9]))
    assert [row["count"] for row in rows] == [1, 2, 1]
    assert rows[1]["median"] == 3


def test_ctc_grid_counts_zero_exact_and_repeat_failures():
    data = {
        "width": np.array([1, 5, 6]),
        "height": np.array([4, 4, 4]),
        "chars": np.array([1, 2, 2]),
        "ctc_min": np.array([1, 3, 3]),
    }
    small, large = ctc_grid(data, (4, 8), (2,))
    assert small["failed"] == 2
    assert small["portrait_failed"] == small["zero_steps"] == 1
    assert small["repeat_only"] == small["exact"] == 1
    assert small["coverage_pct"] == pytest.approx(100 / 3)
    assert large["failed"] == 0
    with pytest.raises(ValueError):
        ctc_grid(data, (4,), (0,))


@pytest.mark.parametrize("text", ["ааа", "Ёж", "А  А", "0005РР"])
def test_ctc_boundary_matches_torch(text):
    alphabet = {char: i for i, char in enumerate(sorted(set(text)), 1)}
    target = torch.tensor([alphabet[c] for c in text])
    length, _, repeats = text_counts(text)
    minimum = length + repeats
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=False)
    for steps in (minimum - 1, minimum):
        scores = torch.zeros(steps, 1, len(alphabet) + 1).log_softmax(2)
        value = loss(scores, target, (steps,), (length,))
        assert torch.isfinite(value).item() == (steps == minimum)


def test_plots_render_without_modifying_input(tmp_path):
    import matplotlib.pyplot as plt
    from ml_project import cyrillic_plots as plots

    folder = tmp_path / "train"
    folder.mkdir()
    tsv = tmp_path / "train.tsv"
    tsv.write_text("a.png\tА\nb.png\t" + "0" * 16, encoding="utf-8")
    for name in ("a.png", "b.png"):
        Image.new("L", (32, 8)).save(folder / name)
    data = read_split(folder)
    data["scaled_width"] = data["width"]
    data["steps"] = data["width"] // 2
    data["margin"] = data["steps"] - data["ctc_min"]
    profile = width_profile(data["width"], data["chars"])
    grid = ctc_grid(data, (8, 16), (2, 4))
    for fig in (
        plots.distributions(data, "train"),
        plots.width_relation(data, profile, "train", 8),
        plots.gallery(data, folder),
        plots.ctc_map(grid, "train"),
    ):
        fig.canvas.draw()
        plt.close(fig)
    assert data["text"][1] == "0" * 16
