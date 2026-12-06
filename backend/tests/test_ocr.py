"""Unit tests for OCR processor: preprocessing, confidence scoring, and text recognition."""

import pytest
from PIL import Image, ImageDraw, ImageFont

from backend.app.ocr_processor import (
    configure_tesseract,
    extract_text_from_image,
    preprocess_image_for_ocr,
)


@pytest.fixture(scope="module")
def sample_ocr_image() -> Image.Image:
    """Creates a clean synthetic image with clear printed numbers and letters."""
    img = Image.new("RGB", (800, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    draw.text((30, 40), "INVOICE #98765", fill=(0, 0, 0), font=font)
    draw.text((30, 90), "SUBTOTAL: $120.50", fill=(0, 0, 0), font=font)
    draw.text((30, 140), "TAX: $10.00", fill=(0, 0, 0), font=font)
    draw.text((30, 190), "TOTAL: $130.50", fill=(0, 0, 0), font=font)
    return img


def test_tesseract_configuration():
    path = configure_tesseract()
    assert path is not None
    assert "tesseract" in path.lower()


def test_preprocess_image_modes():
    # Test RGBA conversion
    rgba_img = Image.new("RGBA", (200, 100), (255, 255, 255, 255))
    processed = preprocess_image_for_ocr(rgba_img)
    assert processed.mode == "L"

    # Test RGB conversion and upscale
    rgb_img = Image.new("RGB", (400, 200), (200, 200, 200))
    processed_rgb = preprocess_image_for_ocr(rgb_img, target_min_width=1200)
    assert processed_rgb.mode == "L"
    assert processed_rgb.width >= 1200


def test_ocr_extraction_success(sample_ocr_image):
    result = extract_text_from_image(sample_ocr_image)
    assert "INVOICE" in result.text.upper()
    assert "98765" in result.text
    assert "130.50" in result.text or "130" in result.text
    assert result.confidence > 50.0
    assert result.is_poor_quality is False


def test_ocr_blank_image():
    blank = Image.new("RGB", (200, 200), (255, 255, 255))
    result = extract_text_from_image(blank)
    assert result.is_poor_quality is True
