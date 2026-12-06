"""Unit tests for invalid inputs, missing configurations, and corrupted documents."""

import pytest
from backend.app.config import Settings
from backend.app.document_loader import load_and_validate_file
from backend.app.exceptions import (
    ConfigurationError,
    CorruptDocumentError,
    InvalidFileTypeError,
)
from backend.app.pdf_processor import extract_text_from_pdf


def test_missing_api_key_raises_configuration_error():
    settings = Settings(
        GEMINI_API_KEY="",
        GEMINI_MODEL="gemini-2.5-flash",
    )
    with pytest.raises(ConfigurationError, match="Missing or placeholder GEMINI_API_KEY"):
        settings.validate_startup(require_llm=True)


def test_placeholder_api_key_raises_configuration_error():
    settings = Settings(
        GEMINI_API_KEY="your_gemini_api_key_here",
    )
    with pytest.raises(ConfigurationError, match="Missing or placeholder GEMINI_API_KEY"):
        settings.validate_startup(require_llm=True)


def test_invalid_extension_rejected():
    with pytest.raises(InvalidFileTypeError):
        load_and_validate_file("statement.xls", b"random content")


def test_corrupt_pdf_stream_rejected():
    garbage_bytes = b"This is clearly not a PDF document header"
    with pytest.raises(CorruptDocumentError):
        load_and_validate_file("corrupt.pdf", garbage_bytes)


def test_pdf_extractor_handles_corrupt_data():
    from backend.app.exceptions import PDFProcessingError

    with pytest.raises(PDFProcessingError):
        extract_text_from_pdf(b"not a valid pdf", filename="invalid.pdf")
