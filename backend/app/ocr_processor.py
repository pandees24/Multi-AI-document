"""Tesseract OCR processor with image preprocessing for financial documents.

Handles image enhancement (grayscale, upscaling, contrast adjustment, sharpening),
Tesseract path auto-resolution on Windows, and empty/low-quality OCR handling.
"""

import io
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import pytesseract

from backend.app.config import get_settings
from backend.app.exceptions import OCRError


class OCRResult(NamedTuple):
    """Container for OCR extraction output."""
    text: str
    confidence: float
    is_poor_quality: bool


def configure_tesseract() -> str:
    """Configures pytesseract with the system tesseract executable path.

    Returns:
        The executable path used.

    Raises:
        OCRError: If tesseract binary cannot be located on the system.
    """
    settings = get_settings()
    tesseract_path = settings.resolve_tesseract_path()
    if not tesseract_path:
        raise OCRError(
            "Tesseract OCR executable was not found on your system. "
            "Please install Tesseract for Windows (e.g. from UB-Mannheim: "
            "https://github.com/UB-Mannheim/tesseract/wiki) or set TESSERACT_CMD in your .env file."
        )
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
    return tesseract_path


def preprocess_image_for_ocr(
    image: Image.Image,
    target_min_width: int = 1500,
    contrast_factor: float = 1.8,
) -> Image.Image:
    """Applies preprocessing optimizations tailored for financial documents:

    1. Conversion to grayscale.
    2. Upscaling if the image resolution is small (improves character segmentation).
    3. Auto-contrast normalization.
    4. Contrast enhancement (makes faint invoice text pop).
    5. Sharpening filter.
    """
    # 1. Convert to RGB first (handling RGBA or palette modes), then grayscale
    if image.mode in ("RGBA", "LA", "P"):
        rgb_img = Image.new("RGB", image.size, (255, 255, 255))
        if image.mode == "P":
            image = image.convert("RGBA")
        rgb_img.paste(image, mask=image.split()[-1] if image.mode in ("RGBA", "LA") else None)
        gray = rgb_img.convert("L")
    else:
        gray = image.convert("L")

    # 2. Resize/upscale if too small (Tesseract performs best around 300 DPI / 1500+ px)
    width, height = gray.size
    if width < target_min_width:
        ratio = target_min_width / float(width)
        new_height = int(height * ratio)
        gray = gray.resize((target_min_width, new_height), Image.Resampling.LANCZOS)

    # 3. Auto-contrast stretch
    gray = ImageOps.autocontrast(gray, cutoff=1)

    # 4. Enhance contrast
    enhancer = ImageEnhance.Contrast(gray)
    enhanced = enhancer.enhance(contrast_factor)

    # 5. Sharpen edges
    sharpened = enhanced.filter(ImageFilter.SHARPEN)

    return sharpened


def extract_text_from_image(
    image_input: Image.Image | bytes | str | Path,
    psm: int = 3,
    min_confidence_threshold: float = 30.0,
    min_char_count: int = 3,
) -> OCRResult:
    """Runs OCR on an image with preprocessing and quality metrics.

    Args:
        image_input: PIL Image, raw image bytes, or file path.
        psm: Page segmentation mode (default 3 = fully automatic page segmentation).
        min_confidence_threshold: Threshold below which OCR is flagged as poor quality.
        min_char_count: Minimum non-space characters expected.

    Returns:
        OCRResult with extracted text, average confidence (0-100), and quality flag.

    Raises:
        OCRError: If Tesseract fails to execute or image is invalid.
    """
    configure_tesseract()

    # Load PIL image from whatever format was passed
    if isinstance(image_input, (str, Path)):
        img = Image.open(image_input)
    elif isinstance(image_input, bytes):
        img = Image.open(io.BytesIO(image_input))
    elif isinstance(image_input, Image.Image):
        img = image_input
    else:
        raise OCRError(f"Unsupported image input type: {type(image_input)}")

    try:
        processed_img = preprocess_image_for_ocr(img)

        # Config flags for Tesseract: preserve layout, clean dictionary lookups
        custom_config = f"--psm {psm}"

        # Extract detailed word-level data for confidence calculation
        ocr_data = pytesseract.image_to_data(
            processed_img,
            output_type=pytesseract.Output.DICT,
            config=custom_config,
        )

        # Extract full plain text
        raw_text = pytesseract.image_to_string(processed_img, config=custom_config).strip()

        # Calculate average confidence of detected words (conf > -1 indicates recognized token)
        confidences = [
            float(conf)
            for conf, text in zip(ocr_data["conf"], ocr_data["text"])
            if float(conf) >= 0 and text.strip()
        ]
        avg_confidence = (sum(confidences) / len(confidences)) if confidences else 0.0

        is_poor = (
            len(raw_text) < min_char_count
            or avg_confidence < min_confidence_threshold
        )

        return OCRResult(
            text=raw_text,
            confidence=round(avg_confidence, 2),
            is_poor_quality=is_poor,
        )

    except pytesseract.TesseractNotFoundError as e:
        raise OCRError(f"Tesseract executable not found: {e}") from e
    except Exception as e:
        raise OCRError(f"OCR extraction failed: {e}") from e
