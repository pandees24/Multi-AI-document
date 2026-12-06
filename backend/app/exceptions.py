"""Custom exceptions for the Multimodal AI Document Assistant.

Every error in the system maps to a clear, actionable exception class
so that API responses and logs are never opaque or raw stack traces.
"""


class DocumentAssistantError(Exception):
    """Base exception for all document assistant errors."""

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


# ---------------- Configuration Errors ----------------
class ConfigurationError(DocumentAssistantError):
    """Raised when environment variables or required external dependencies are missing."""
    pass


# ---------------- Document Loader Errors ----------------
class DocumentError(DocumentAssistantError):
    """Base exception for document loading and validation issues."""
    pass


class InvalidFileTypeError(DocumentError):
    """Raised when an uploaded file is not in the allowed list (.pdf, .jpg, .jpeg, .png)."""
    pass


class FileSizeExceededError(DocumentError):
    """Raised when a file exceeds the maximum allowed upload size."""
    pass


class CorruptDocumentError(DocumentError):
    """Raised when a file is zero-byte, truncated, or unreadable by processors."""
    pass


class DuplicateDocumentError(DocumentError):
    """Raised when a document with identical content hash already exists."""
    pass


# ---------------- Processing & OCR Errors ----------------
class ExtractionError(DocumentAssistantError):
    """Base exception for extraction and OCR failures."""
    pass


class PDFProcessingError(ExtractionError):
    """Raised when PyMuPDF fails to parse or extract pages from a PDF."""
    pass


class OCRError(ExtractionError):
    """Raised when Tesseract binary fails or cannot extract readable text."""
    pass


class ExtractionValidationError(ExtractionError):
    """Raised when LLM extraction output cannot be parsed or fails schema validation."""
    pass


# ---------------- LLM & Gemini Errors ----------------
class LLMError(DocumentAssistantError):
    """Base exception for Gemini LLM interactions."""
    pass


class InvalidAPIKeyError(LLMError):
    """Raised when Gemini API key is missing or rejected as invalid."""
    pass


class RateLimitError(LLMError):
    """Raised when Gemini API rate limit / quota has been reached (HTTP 429)."""
    pass


class ModelNotFoundError(LLMError):
    """Raised when the requested Gemini model is deprecated or not accessible."""
    pass


class GeminiServiceUnavailableError(LLMError):
    """Raised when Gemini returns HTTP 503 (high demand / service unavailable) and retries/fallbacks are exhausted."""
    pass


class LLMNetworkError(LLMError):
    """Raised when network connection to Gemini API fails or times out."""
    pass
