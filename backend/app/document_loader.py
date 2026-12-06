"""Document loader and validator.

Handles file type validation, size limits, corruption detection,
and duplicate prevention via SHA-256 content hashing.
"""

import hashlib
import io
from pathlib import Path
from typing import BinaryIO, Set

from PIL import Image, UnidentifiedImageError
import pymupdf

from backend.app.config import get_settings
from backend.app.exceptions import (
    CorruptDocumentError,
    DuplicateDocumentError,
    FileSizeExceededError,
    InvalidFileTypeError,
)

# Supported extensions and MIME types
ALLOWED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
ALLOWED_MIME_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/png",
}

# In-memory duplicate tracker (augmented by vector store metadata in later phases)
_known_hashes: Set[str] = set()


class DocumentInfo:
    """Metadata and raw content container for a validated document."""

    def __init__(
        self,
        filename: str,
        content: bytes,
        file_hash: str,
        file_extension: str,
        size_bytes: int,
    ):
        self.filename = filename
        self.content = content
        self.file_hash = file_hash
        self.file_extension = file_extension.lower()
        self.size_bytes = size_bytes

    @property
    def is_pdf(self) -> bool:
        return self.file_extension == ".pdf"

    @property
    def is_image(self) -> bool:
        return self.file_extension in {".jpg", ".jpeg", ".png"}


def calculate_sha256(content: bytes) -> str:
    """Computes SHA-256 hash of the binary file content."""
    return hashlib.sha256(content).hexdigest()


def check_duplicate_hash(file_hash: str, register_if_new: bool = True) -> bool:
    """Checks if a document with this hash has already been registered.

    Args:
        file_hash: SHA-256 hex string.
        register_if_new: If True and hash is new, records it in the known registry.

    Returns:
        True if already known, False otherwise.
    """
    if file_hash in _known_hashes:
        return True
    if register_if_new:
        _known_hashes.add(file_hash)
    return False


def reset_known_hashes() -> None:
    """Clears the in-memory hash registry (useful for testing)."""
    _known_hashes.clear()


def unregister_hash(file_hash: str) -> None:
    """Removes a file hash from known registry so the document can be re-uploaded."""
    _known_hashes.discard(file_hash)


def validate_file_extension(filename: str) -> str:
    """Validates the file extension against allowed types."""
    ext = Path(filename).suffix.lower()
    if not ext or ext not in ALLOWED_EXTENSIONS:
        raise InvalidFileTypeError(
            f"Unsupported file type '{ext}'. Allowed formats are: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    return ext


def validate_file_size(content: bytes, max_mb: int) -> None:
    """Ensures file size does not exceed the configured maximum threshold."""
    size_bytes = len(content)
    if size_bytes == 0:
        raise CorruptDocumentError("The uploaded file is empty (0 bytes).")
    max_bytes = max_mb * 1024 * 1024
    if size_bytes > max_bytes:
        raise FileSizeExceededError(
            f"File size ({size_bytes / (1024 * 1024):.2f} MB) exceeds maximum allowed size ({max_mb} MB)."
        )


def validate_document_integrity(filename: str, content: bytes, extension: str) -> None:
    """Verifies that the file is not corrupted by attempting to parse its structure."""
    if extension == ".pdf":
        try:
            # Open PDF with PyMuPDF in memory
            doc = pymupdf.open(stream=content, filetype="pdf")
            page_count = doc.page_count
            doc.close()
            if page_count < 1:
                raise CorruptDocumentError(f"PDF '{filename}' contains 0 pages or has invalid structure.")
        except Exception as e:
            if isinstance(e, CorruptDocumentError):
                raise
            raise CorruptDocumentError(f"PDF '{filename}' is corrupt or unreadable: {e}") from e
    elif extension in {".jpg", ".jpeg", ".png"}:
        try:
            with Image.open(io.BytesIO(content)) as img:
                img.verify()  # Verifies file integrity without full decoding
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            raise CorruptDocumentError(f"Image '{filename}' is corrupt or not a recognized image format: {e}") from e


def load_and_validate_file(
    filename: str,
    file_bytes: bytes,
    check_duplicates: bool = True,
) -> DocumentInfo:
    """Performs end-to-end validation on uploaded document content.

    Args:
        filename: Original name of the uploaded file.
        file_bytes: Binary payload of the file.
        check_duplicates: Whether to raise DuplicateDocumentError if already seen.

    Returns:
        DocumentInfo object containing validated metadata and content.
    """
    settings = get_settings()

    # 1. Extension check
    ext = validate_file_extension(filename)

    # 2. Size check
    validate_file_size(file_bytes, settings.max_upload_size_mb)

    # 3. Corruption check
    validate_document_integrity(filename, file_bytes, ext)

    # 4. Content hashing and duplicate check
    file_hash = calculate_sha256(file_bytes)
    if check_duplicates and check_duplicate_hash(file_hash, register_if_new=True):
        raise DuplicateDocumentError(
            f"Document '{filename}' (hash: {file_hash[:12]}...) has already been uploaded."
        )

    return DocumentInfo(
        filename=filename,
        content=file_bytes,
        file_hash=file_hash,
        file_extension=ext,
        size_bytes=len(file_bytes),
    )


def load_from_path(file_path: Path | str, check_duplicates: bool = True) -> DocumentInfo:
    """Convenience helper to load and validate a file from local filesystem."""
    p = Path(file_path)
    if not p.is_file():
        raise CorruptDocumentError(f"File not found at path: {file_path}")
    content = p.read_bytes()
    return load_and_validate_file(p.name, content, check_duplicates=check_duplicates)
