"""Unit tests for PyMuPDF text extraction with selective OCR fallback."""

import pytest
import io
from PIL import Image, ImageDraw
import pymupdf

from backend.app.pdf_processor import extract_text_from_pdf


def create_two_page_test_pdf() -> bytes:
    """Page 1 has rich digital text. Page 2 is a scanned image with no native text."""
    doc = pymupdf.open()

    # Page 1: Digital text
    page1 = doc.new_page(width=500, height=600)
    page1.insert_text(
        (50, 50),
        "QUARTERLY FINANCIAL STATEMENT - Q3 2024\n"
        "Revenue: $1,250,000.00\n"
        "Operating Expenses: $850,000.00\n"
        "Net Operating Income: $400,000.00\n"
        "EBITDA Margin: 32.0%\n",
        fontsize=12,
    )

    # Page 2: Scanned bitmap image (zero native text)
    img = Image.new("RGB", (600, 400), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((30, 40), "SCANNED RECEIPT ATTACHMENT", fill=(0, 0, 0))
    draw.text((30, 80), "MERCHANT: AIRPORT PARKING EXPRESS", fill=(0, 0, 0))
    draw.text((30, 120), "CHARGE: $35.00 PAID CASH", fill=(0, 0, 0))

    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()

    page2 = doc.new_page(width=500, height=600)
    page2.insert_image(pymupdf.Rect(50, 50, 450, 350), stream=img_bytes)

    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_pdf_extraction_page_tracking_and_ocr():
    pdf_bytes = create_two_page_test_pdf()
    result = extract_text_from_pdf(pdf_bytes, filename="multipage_test.pdf", min_char_threshold=50)

    assert result.total_pages == 2
    assert len(result.pages) == 2

    # Page 1 should be native
    p1 = result.pages[0]
    assert p1.page_number == 1
    assert p1.extraction_method == "native"
    assert "QUARTERLY FINANCIAL STATEMENT" in p1.text
    assert "1,250,000" in p1.text

    # Page 2 should have triggered OCR
    p2 = result.pages[1]
    assert p2.page_number == 2
    assert p2.extraction_method in ("ocr", "hybrid")
    assert "PARKING" in p2.text.upper() or "RECEIPT" in p2.text.upper() or "35.00" in p2.text

    # Formatted full text check
    full_text = result.full_text
    assert "--- [Page 1 (NATIVE)] ---" in full_text
    assert "--- [Page 2 (OCR)] ---" in full_text or "--- [Page 2 (HYBRID)] ---" in full_text
