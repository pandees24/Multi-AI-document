"""Persistent ChromaDB Vector Store.

Manages persistent storage and retrieval of embedded document chunks.
Uses CHROMA_PERSIST_DIRECTORY for local durability and supports
metadata filtering per document (by doc_id or filename).
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.app.config import get_settings
from backend.app.embeddings import BaseEmbeddingService, get_embedding_service
from backend.app.schemas import DocumentChunk

logger = logging.getLogger(__name__)

COLLECTION_NAME = "document_chunks"


class VectorStore:
    """Persistent ChromaDB wrapper with collection management and metadata filtering."""

    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        embedding_service: Optional[BaseEmbeddingService] = None,
        collection_name: str = COLLECTION_NAME,
        ephemeral: bool = False,
    ):
        settings = get_settings()
        self.persist_directory = Path(persist_directory or settings.chroma_persist_directory)
        self.collection_name = collection_name
        self.embedding_service = embedding_service or get_embedding_service()
        self.ephemeral = ephemeral

        if self.ephemeral:
            logger.info("Initializing in-memory EphemeralClient ChromaDB...")
            self._client = chromadb.EphemeralClient(
                settings=ChromaSettings(anonymized_telemetry=False)
            )
        else:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            logger.info("Initializing ChromaDB persistent client at '%s'...", self.persist_directory)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        # Create or fetch collection using cosine similarity metric
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: Optional[List[List[float]]] = None,
    ) -> List[str]:
        """Inserts or updates document chunks into the vector collection.

        Args:
            chunks: List of DocumentChunk models containing text and metadata.
            embeddings: Optional precomputed embeddings. If None, computes via embedding_service.

        Returns:
            List of stored chunk IDs.
        """
        if not chunks:
            return []

        ids: List[str] = [c.chunk_id for c in chunks]
        documents: List[str] = [c.text for c in chunks]
        metadatas: List[Dict[str, Any]] = [
            {
                "doc_id": str(c.doc_id),
                "filename": str(c.filename),
                "page_number": int(c.page_number),
                "chunk_index": int(c.chunk_index),
                **{k: v for k, v in c.metadata.items() if isinstance(v, (str, int, float, bool))},
            }
            for c in chunks
        ]

        if embeddings is None:
            logger.info("Generating embeddings for %d chunks...", len(chunks))
            embeddings = self.embedding_service.embed_documents(documents)

        # Chroma upsert ensures idempotency
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("Stored %d chunks in vector store collection '%s'.", len(chunks), self.collection_name)
        return ids

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Queries the vector store with an embedding vector and optional metadata filters.

        Args:
            query_embedding: Dense query vector.
            n_results: Number of nearest neighbors to retrieve.
            where: Metadata filter (e.g. {"doc_id": "abc"} or {"filename": {"$in": ["a.pdf"]}}).

        Returns:
            Chroma query result dictionary with 'ids', 'documents', 'metadatas', 'distances'.
        """
        total_count = self.count()
        if total_count == 0:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        actual_n = min(n_results, total_count)
        query_kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": actual_n,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        try:
            return self._collection.query(**query_kwargs)
        except Exception as e:
            logger.warning("Chroma query returned exception (%s), returning empty results.", e)
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Deletes all chunks belonging to a given doc_id."""
        self._collection.delete(where={"doc_id": doc_id})
        logger.info("Deleted chunks for doc_id '%s'.", doc_id)

    def delete_by_filename(self, filename: str) -> None:
        """Deletes all chunks belonging to a given filename."""
        self._collection.delete(where={"filename": filename})
        logger.info("Deleted chunks for filename '%s'.", filename)

    def count(self) -> int:
        """Returns total number of chunks currently stored in the collection."""
        return self._collection.count()

    def clear(self) -> None:
        """Clears all records from the collection."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Cleared vector store collection '%s'.", self.collection_name)


_vector_store_instance: Optional[VectorStore] = None


def get_vector_store(force_new: bool = False) -> VectorStore:
    """Returns singleton instance of VectorStore."""
    global _vector_store_instance
    if _vector_store_instance is None or force_new:
        _vector_store_instance = VectorStore()
    return _vector_store_instance
