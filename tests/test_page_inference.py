import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from ml_project.line_inference import LinePrediction
from ml_project.page_inference import recognize_page, save_page

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "recognize.py"


class StubRecognizer:
    def predict_crop(self, crop):
        text = " Ё  Й " if crop.getextrema()[0] == 20 else "Кириллица"
        return LinePrediction(text, crop.width, crop.width // 2)


def _page():
    page = Image.new("L", (110, 95), 255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((8, 10, 85, 25), fill=20)
    draw.rectangle((20, 50, 99, 65), fill=45)
    return page


def test_preserves_order_text_and_original_grayscale(tmp_path):
    prediction = recognize_page(_page(), StubRecognizer())
    assert prediction.text == " Ё  Й \nКириллица"
    out = tmp_path / "output"
    save_page(out, prediction)
    assert (out / "text.txt").read_bytes() == prediction.text.encode()
    records = json.loads((out / "lines.json").read_text(encoding="utf-8"))["lines"]
    assert [row["index"] for row in records] == [1, 2]
    assert (out / "overlay.png").is_file()
    with Image.open(out / records[0]["crop"]) as first:
        assert first.getextrema()[0] == 20
    empty = recognize_page(Image.new("L", (30, 30), 255), StubRecognizer())
    assert empty.text == "" and empty.lines == []


def test_cli_page_through_trained_checkpoints(tmp_path, trained_lines):
    crnn, dae, _ = trained_lines
    path = tmp_path / "page.png"
    _page().save(path)
    common = [
        sys.executable, str(SCRIPT), "--mode", "page", "--input", str(path),
        "--checkpoint", str(crnn / "best.pt"), "--device", "cpu",
    ]
    for name, flags in (
        ("direct", []), ("restored", ["--restore", "--dae-checkpoint", str(dae / "best.pt")])
    ):
        out = tmp_path / name
        result = subprocess.run(
            [*common, "--output", str(out), *flags],
            env={**os.environ, "PYTHONPATH": str(SCRIPT.parents[1] / "src")},
            capture_output=True, text=True, check=True,
        )
        assert "Detected 2 line(s)" in result.stdout
        assert (out / "text.txt").is_file()
        assert len(list((out / "restored").glob("*.png"))) == (2 if flags else 0)
