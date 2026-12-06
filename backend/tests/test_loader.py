"""Unit tests for DocumentLoader: validation, size limits, corruption, and deduplication."""

import pytest
import io
from PIL import Image
import pymupdf

from backend.app.document_loader import (
    load_and_validate_file,
    reset_known_hashes,
    validate_file_extension,
    validate_file_size,
    validate_document_integrity,
)
from backend.app.exceptions import (
    CorruptDocumentError,
    DuplicateDocumentError,
    FileSizeExceededError,
    InvalidFileTypeError,
)


@pytest.fixture(autouse=True)
def clean_hash_registry():
    """Ensures each test starts with a clean duplicate detection registry."""
    reset_known_hashes()
    yield
    reset_known_hashes()


def create_minimal_valid_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=300)
    page.insert_text((50, 50), "Test PDF Invoice Content", fontsize=12)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def create_minimal_valid_png() -> bytes:
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_allowed_file_extensions():
    assert validate_file_extension("invoice.pdf") == ".pdf"
    assert validate_file_extension("receipt.PNG") == ".png"
    assert validate_file_extension("scan.jpeg") == ".jpeg"
    assert validate_file_extension("photo.jpg") == ".jpg"


def test_disallowed_file_extensions():
    with pytest.raises(InvalidFileTypeError):
        validate_file_extension("statement.csv")

    with pytest.raises(InvalidFileTypeError):
        validate_file_extension("data.docx")

    with pytest.raises(InvalidFileTypeError):
        validate_file_extension("malware.exe")


def test_empty_file_raises_corrupt():
    with pytest.raises(CorruptDocumentError, match="empty"):
        validate_file_size(b"", max_mb=10)


def test_file_size_exceeded():
    two_mb_bytes = b"x" * (2 * 1024 * 1024)
    with pytest.raises(FileSizeExceededError):
        validate_file_size(two_mb_bytes, max_mb=1)


def test_corrupt_pdf_detection():
    fake_pdf = b"NOT A REAL PDF CONTENT AT ALL"
    with pytest.raises(CorruptDocumentError):
        validate_document_integrity("corrupt.pdf", fake_pdf, ".pdf")


def test_corrupt_image_detection():
    fake_img = b"RIFF....NOT_A_PNG"
    with pytest.raises(CorruptDocumentError):
        validate_document_integrity("corrupt.png", fake_img, ".png")


def test_valid_pdf_load():
    pdf_bytes = create_minimal_valid_pdf()
    doc_info = load_and_validate_file("sample.pdf", pdf_bytes)
    assert doc_info.filename == "sample.pdf"
    assert doc_info.is_pdf is True
    assert doc_info.is_image is False
    assert len(doc_info.file_hash) == 64  # SHA-256


def test_valid_image_load():
    png_bytes = create_minimal_valid_png()
    doc_info = load_and_validate_file("receipt.png", png_bytes)
    assert doc_info.filename == "receipt.png"
    assert doc_info.is_image is True
    assert doc_info.is_pdf is False


def test_duplicate_upload_rejection():
    pdf_bytes = create_minimal_valid_pdf()
    # First upload succeeds
    load_and_validate_file("first.pdf", pdf_bytes, check_duplicates=True)

    # Second upload with identical bytes must raise DuplicateDocumentError
    with pytest.raises(DuplicateDocumentError):
        load_and_validate_file("second_copy.pdf", pdf_bytes, check_duplicates=True)
