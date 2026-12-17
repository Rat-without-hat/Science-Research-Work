import random

import pytest
from PIL import Image, ImageDraw, ImageOps

from ml_project.line_inference import open_grayscale
from ml_project.segmentation import segment_page


@pytest.mark.parametrize("scale", [1, 3])
def test_varied_widths_noise_and_detached_dot(scale):
    page = Image.new("L", (130 * scale, 120 * scale), 242)
    draw = ImageDraw.Draw(page)
    lines = [(6, 15, 102, 24), (18, 50, 65, 61), (3, 86, 127, 98)]
    lines = [tuple(value * scale for value in box) for box in lines]
    for left, top, right, bottom in lines:
        draw.rectangle((left, top, right - 1, bottom - 1), fill=39)
    dot = (15 * scale, 13 * scale - 1, 19 * scale, 14 * scale - 1)
    draw.rectangle(dot, fill=39)
    rng = random.Random(42)
    for _ in range(30):
        page.putpixel((rng.randrange(page.width), rng.randrange(page.height)), 150)
    result = segment_page(page)
    assert len(result.lines) == 3
    assert result.lines[0].bbox[1] <= dot[1]
    for i, (region, ink) in enumerate(zip(result.lines, lines, strict=True)):
        left, top, right, bottom = region.bbox
        assert 0 <= left <= ink[0] < ink[2] <= right <= page.width
        assert 0 <= top <= ink[1] < ink[3] <= bottom <= page.height
        assert page.crop(region.bbox).getpixel((ink[0] - left, ink[1] - top)) == 39
        if i:
            assert result.lines[i - 1].bbox[3] <= top


def test_empty_single_inverted_and_discarded_band():
    page = Image.new("L", (120, 80), 255)
    assert segment_page(page).lines == []
    draw = ImageDraw.Draw(page)
    draw.rectangle((10, 24, 99, 34), fill=0)
    draw.line((20, 60, 90, 60), fill=0)
    result = segment_page(open_grayscale(ImageOps.invert(page)))
    assert len(result.lines) == 1
    assert any("Discarded short ink band" in warning for warning in result.warnings)


def test_padding_cannot_cross_adjoining_regions():
    page = Image.new("L", (100, 80), 255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((5, 1, 95, 10), fill=0)
    draw.rectangle((5, 12, 85, 20), fill=0)
    boxes = [region.bbox for region in segment_page(page).lines]
    assert len(boxes) == 2 and boxes[0][3] <= boxes[1][1]
