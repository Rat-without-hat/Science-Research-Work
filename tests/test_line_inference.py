import csv

import pytest
from PIL import Image, ImageDraw

from ml_project.line_inference import LineRecognizer, open_grayscale
from ml_project.prepare_cyrillic import load_line, resize_line


def test_shared_resize_matches_manifest_pixels(line_manifests):
    archive, processed = line_manifests
    with (processed / "val.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        path = archive / "val" / row["filename"]
        assert resize_line(open_grayscale(path)).tobytes() == load_line(archive, row).tobytes()


def test_image_safety_orientation_and_alpha(tmp_path):
    image = Image.new("RGBA", (60, 20), (0, 0, 0, 0))
    ImageDraw.Draw(image).rectangle((12, 4, 30, 16), fill=(0, 0, 0, 255))
    assert open_grayscale(image).getpixel((0, 0)) == 255
    exif = Image.Exif()
    exif[274] = 6
    filename = tmp_path / "rotated.jpg"
    image.convert("RGB").save(filename, exif=exif)
    assert open_grayscale(filename).size == (20, 60)
    with pytest.raises(ValueError, match="exceeds"):
        open_grayscale(image, max_pixels=100)
    with pytest.raises(ValueError, match="Cannot read image"):
        open_grayscale(tmp_path / "missing.png")


def test_recognize_loaded_models(tmp_path, trained_lines):
    crnn, dae, _ = trained_lines
    predictor = LineRecognizer.from_checkpoints(
        crnn / "best.pt", dae_checkpoint=dae / "best.pt", device="cpu", max_width=64
    )
    path = tmp_path / "line.jpg"
    image = Image.new("L", (40, 32), 255)
    ImageDraw.Draw(image).line((6, 4, 22, 24), fill=0, width=3)
    image.save(path)
    prediction = predictor.recognize(path)
    assert isinstance(prediction.text, str)
    assert prediction.input_length == 20 and prediction.restored.size == (40, 32)
    with pytest.raises(ValueError, match="blank"):
        predictor.recognize(Image.new("L", (80, 32), 255))
    with pytest.raises(ValueError, match="exceeds"):
        predictor.recognize(image.resize((80, 32)))
    with pytest.raises(ValueError, match="too narrow"):
        predictor.recognize(image.resize((1, 32)))
