"""Document metadata store and persistence layer.

Maintains metadata, page counts, chunk counts, and extracted financial data
for all uploaded documents, persisted locally to data/documents_meta.json.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from backend.app.config import get_settings
from backend.app.document_loader import _known_hashes
from backend.app.schemas import ExtractedFinancialData

logger = logging.getLogger(__name__)


class DocumentRecord(BaseModel):
    """Metadata and extraction summary for an uploaded document."""
    id: str = Field(description="Unique document identifier (e.g. hash prefix)")
    filename: str = Field(description="Original uploaded filename")
    size_bytes: int = Field(description="File size in bytes")
    file_hash: str = Field(description="SHA-256 hash of file content")
    page_count: int = Field(default=1, description="Total pages in document")
    chunk_count: int = Field(default=0, description="Number of semantic chunks indexed")
    upload_time: str = Field(description="ISO timestamp of upload")
    status: str = Field(default="processed", description="Status: 'processed', 'error', 'pending'")
    extraction: Optional[ExtractedFinancialData] = Field(
        default=None,
        description="Extracted financial data if extraction succeeded",
    )
    error_message: Optional[str] = Field(default=None, description="Error message if processing failed")


class DocumentStore:
    """Manages document records in memory and syncs to disk."""

    def __init__(self, storage_path: Optional[Path] = None):
        settings = get_settings()
        self.storage_path = storage_path or (settings.upload_directory.parent / "documents_meta.json")
        self._documents: Dict[str, DocumentRecord] = {}
        self._load()

    def _load(self) -> None:
        """Loads records from disk if present."""
        if self.storage_path.exists():
            try:
                raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
                for doc_id, doc_dict in raw.items():
                    record = DocumentRecord.model_validate(doc_dict)
                    self._documents[doc_id] = record
                    # Seed known hash registry to avoid re-upload duplicates across restarts
                    if record.file_hash:
                        _known_hashes.add(record.file_hash)
                logger.info("Loaded %d documents from '%s'.", len(self._documents), self.storage_path)
            except Exception as e:
                logger.error("Failed to load documents metadata from '%s': %s", self.storage_path, e)

    def _save(self) -> None:
        """Persists records to disk atomically."""
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            data = {k: v.model_dump() for k, v in self._documents.items()}
            self.storage_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception as e:
            logger.error("Failed to save documents metadata to '%s': %s", self.storage_path, e)

    def add_document(self, record: DocumentRecord) -> DocumentRecord:
        """Stores or updates a document record."""
        self._documents[record.id] = record
        if record.file_hash:
            _known_hashes.add(record.file_hash)
        self._save()
        return record

    def get_document(self, doc_id: str) -> Optional[DocumentRecord]:
        """Retrieves a document record by ID."""
        return self._documents.get(doc_id)

    def list_documents(self) -> List[DocumentRecord]:
        """Returns all documents sorted by upload time descending."""
        docs = list(self._documents.values())
        docs.sort(key=lambda d: d.upload_time, reverse=True)
        return docs

    def delete_document(self, doc_id: str) -> Optional[DocumentRecord]:
        """Removes a document record by ID and unregisters its hash."""
        record = self._documents.pop(doc_id, None)
        if record:
            if record.file_hash in _known_hashes:
                _known_hashes.discard(record.file_hash)
            self._save()
        return record

    def clear(self) -> None:
        """Clears all records."""
        self._documents.clear()
        if self.storage_path.exists():
            try:
                self.storage_path.unlink()
            except Exception:
                pass


_store_instance: Optional[DocumentStore] = None


def get_document_store(force_new: bool = False, storage_path: Optional[Path] = None) -> DocumentStore:
    """Returns singleton instance of DocumentStore."""
    global _store_instance
    if _store_instance is None or force_new or storage_path is not None:
        _store_instance = DocumentStore(storage_path=storage_path)
    return _store_instance

