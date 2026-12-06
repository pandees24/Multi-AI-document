"""PyMuPDF text extraction with selective OCR fallback for low-text/scanned pages.

Extracts text page-by-page while tracking page numbers. If a page has insufficient
native text (e.g., scanned PDF invoice or image page), it automatically renders
the page to high-res (300 DPI) and triggers Tesseract OCR only for that page.
"""

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal

from PIL import Image
import pymupdf

from backend.app.exceptions import PDFProcessingError
from backend.app.ocr_processor import extract_text_from_image


@dataclass
class ExtractedPage:
    """Represents text and metadata extracted from an individual document page."""
    page_number: int  # 1-indexed
    text: str
    extraction_method: Literal["native", "ocr", "hybrid"]
    confidence: float  # 0.0 to 100.0
    char_count: int


@dataclass
class ExtractedDocument:
    """Container for the entire document extraction result."""
    filename: str
    total_pages: int
    pages: List[ExtractedPage]

    @property
    def full_text(self) -> str:
        """Formatted full text with clear page markers for citation and RAG."""
        sections = []
        for p in self.pages:
            header = f"--- [Page {p.page_number} ({p.extraction_method.upper()})] ---"
            sections.append(f"{header}\n{p.text.strip()}\n")
        return "\n".join(sections).strip()

    @property
    def summary_stats(self) -> dict:
        return {
            "filename": self.filename,
            "total_pages": self.total_pages,
            "native_pages": sum(1 for p in self.pages if p.extraction_method == "native"),
            "ocr_pages": sum(1 for p in self.pages if p.extraction_method in ("ocr", "hybrid")),
            "total_chars": sum(p.char_count for p in self.pages),
        }


def render_pdf_page_to_image(page: pymupdf.Page, dpi: int = 300) -> Image.Image:
    """Renders a PDF page to a PIL Image at specified DPI for OCR."""
    pix = page.get_pixmap(dpi=dpi)
    img_bytes = pix.tobytes("png")
    return Image.open(io.BytesIO(img_bytes))


def extract_text_from_pdf(
    pdf_input: bytes | str | Path,
    filename: str = "document.pdf",
    min_char_threshold: int = 50,
    render_dpi: int = 300,
) -> ExtractedDocument:
    """Extracts text from all pages in a PDF document.

    If a page has fewer characters than `min_char_threshold`, OCR is run
    on that page using Tesseract to capture scanned text.

    Args:
        pdf_input: Raw PDF bytes or file path.
        filename: Document name for logging/metadata.
        min_char_threshold: Minimum text length to qualify as a native digital page.
        render_dpi: Resolution to render scanned pages for OCR (300 DPI recommended).

    Returns:
        ExtractedDocument containing all extracted pages and metadata.

    Raises:
        PDFProcessingError: If PyMuPDF fails to open or parse the PDF.
    """
    try:
        if isinstance(pdf_input, (str, Path)):
            doc = pymupdf.open(str(pdf_input))
        elif isinstance(pdf_input, bytes):
            doc = pymupdf.open(stream=pdf_input, filetype="pdf")
        else:
            raise PDFProcessingError(f"Unsupported PDF input type: {type(pdf_input)}")
    except Exception as e:
        raise PDFProcessingError(f"Failed to open PDF document '{filename}': {e}") from e

    extracted_pages: List[ExtractedPage] = []

    try:
        total_pages = doc.page_count
        if total_pages == 0:
            raise PDFProcessingError(f"PDF document '{filename}' contains no pages.")

        for page_idx in range(total_pages):
            page_num = page_idx + 1
            page = doc[page_idx]

            # 1. Attempt native text extraction
            native_text = page.get_text("text").strip()

            # 2. Check if text is sufficient
            if len(native_text) >= min_char_threshold:
                extracted_pages.append(
                    ExtractedPage(
                        page_number=page_num,
                        text=native_text,
                        extraction_method="native",
                        confidence=100.0,
                        char_count=len(native_text),
                    )
                )
            else:
                # 3. Insufficient text: Render page image and perform OCR
                page_img = render_pdf_page_to_image(page, dpi=render_dpi)
                ocr_result = extract_text_from_image(page_img)

                # If there was a tiny amount of native text, combine them
                if native_text and ocr_result.text:
                    combined_text = f"{native_text}\n\n[OCR Additional Content]:\n{ocr_result.text}"
                    method = "hybrid"
                elif ocr_result.text:
                    combined_text = ocr_result.text
                    method = "ocr"
                else:
                    combined_text = native_text or "[Empty Page / No Text Detected]"
                    method = "native" if native_text else "ocr"

                extracted_pages.append(
                    ExtractedPage(
                        page_number=page_num,
                        text=combined_text.strip(),
                        extraction_method=method,
                        confidence=ocr_result.confidence if ocr_result.text else 0.0,
                        char_count=len(combined_text.strip()),
                    )
                )

        return ExtractedDocument(
            filename=filename,
            total_pages=total_pages,
            pages=extracted_pages,
        )

    except Exception as e:
        if isinstance(e, PDFProcessingError):
            raise
        raise PDFProcessingError(f"Error processing pages in '{filename}': {e}") from e
    finally:
        doc.close()
