"""Recognize ordered grayscale line crops and save a page demonstration."""

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from .line_inference import (
    DEFAULT_MAX_PIXELS, LinePrediction, LineRecognizer, Polarity, open_grayscale,
)
from .segmentation import Box, SegmentationConfig, segment_page
from .utils import write_json


@dataclass(frozen=True)
class PageLine:
    """One detected line, retaining the region even when recognition fails."""

    index: int
    bbox: Box
    text: str
    warnings: tuple[str, ...]
    prediction: LinePrediction | None


@dataclass(frozen=True)
class PagePrediction:
    """Combined text and boxes relative to the EXIF-oriented input page."""

    image: Image.Image
    lines: list[PageLine]
    warnings: tuple[str, ...]

    @property
    def text(self) -> str:
        """Preserve line order, spaces and casing."""
        return "\n".join(line.text for line in self.lines)


def recognize_page(
    image: Image.Image | Path | str,
    recognizer: LineRecognizer,
    *,
    segmentation: SegmentationConfig = SegmentationConfig(),
    polarity: Polarity = "auto",
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> PagePrediction:
    """Apply layout analysis, then recognize each crop in original order."""
    page = open_grayscale(image, max_pixels=max_pixels, polarity=polarity)
    regions = segment_page(page, segmentation)
    results = []
    for index, region in enumerate(regions.lines, start=1):
        try:
            prediction = recognizer.predict_crop(page.crop(region.bbox))
        except ValueError as exc:
            results.append(PageLine(index, region.bbox, "", (*region.warnings, str(exc)), None))
        else:
            results.append(
                PageLine(index, region.bbox, prediction.text, region.warnings, prediction)
            )
    return PagePrediction(page, results, regions.warnings)


def save_page(
    output: Path, page: PagePrediction, *, metadata: dict | None = None
) -> None:
    """Save UTF-8 text, line JSON, overlay and crops in a new directory."""
    output.mkdir(parents=True, exist_ok=False)
    (output / "lines").mkdir()
    (output / "text.txt").write_bytes(page.text.encode("utf-8"))
    overlay = page.image.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    records = []
    for line in page.lines:
        x0, y0, x1, y1 = line.bbox
        name = f"{line.index:03}.png"
        crop_path = Path("lines") / name
        page.image.crop(line.bbox).save(output / crop_path)
        restored_path = None
        if line.prediction is not None and line.prediction.restored is not None:
            restored_path = Path("restored") / name
            (output / restored_path.parent).mkdir(exist_ok=True)
            line.prediction.restored.save(output / restored_path)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#e53d00", width=2)
        draw.text((x0 + 1, max(0, y0 - 13)), str(line.index), fill="#a42600")
        records.append({
            "index": line.index, "bbox": line.bbox, "text": line.text,
            "warnings": line.warnings, "crop": crop_path.as_posix(),
            "restored": restored_path.as_posix() if restored_path is not None else None,
        })
    overlay.save(output / "overlay.png")
    write_json(output / "lines.json", {
        "coordinate_space": "EXIF-oriented page, half-open bounds",
        "image_size": page.image.size, "lines": records,
        "warnings": page.warnings, "metadata": metadata or {},
    })


def save_line(
    output: Path, prediction: LinePrediction, *, metadata: dict | None = None
) -> None:
    """Save a line's UTF-8 text, prepared geometry and optional restoration."""
    output.mkdir(parents=True, exist_ok=False)
    (output / "text.txt").write_bytes(prediction.text.encode("utf-8"))
    if prediction.restored is not None:
        prediction.restored.save(output / "restored.png")
    write_json(output / "line.json", {
        "text": prediction.text, "width": prediction.width,
        "input_length": prediction.input_length, "metadata": metadata or {},
    })
