"""Document Chunking Engine.

=============================================================================
WHY CHUNKING IS ESSENTIAL IN FINANCIAL RAG SYSTEMS:
=============================================================================
1. Semantic Granularity & Retrieval Precision:
   If an entire 10-page financial report or multi-page invoice is embedded into
   a single vector, specific figures (such as tax amounts, invoice numbers, or
   individual line items) are diluted across the entire document's semantic
   representation. Breaking text into small, coherent chunks ensures the vector
   space captures exact financial concepts, allowing similarity search to pinpoint
   the exact relevant paragraph.

2. Mitigation of "Lost in the Middle" LLM Attention Degradation:
   Extensive empirical research demonstrates that LLMs struggle to recall facts
   placed in the middle of lengthy prompts. Supplying only the top-k relevant chunks
   (rather than entire documents) sharply reduces hallucination and preserves
   factual fidelity.

3. Token Economy & Latency:
   Ingesting full documents on every user query is cost-prohibitive and slow.
   Targeted chunk retrieval passes only hundreds of tokens instead of tens of
   thousands, keeping inference fast and budget-conscious.

4. Verifiable Source Grounding & Compliance Auditing:
   In financial workflows, users cannot accept answers on blind trust. Chunking
   attaches provenance metadata (doc_id, filename, 1-based page_number, chunk_index)
   to every snippet. This guarantees every generated answer can cite exact pages
   and verbatim passages for human audit verification.

5. Preserving Structural Integrity of Tables and Line Items:
   Naively splitting text mid-word or mid-number destroys financial meaning
   (e.g., "$1,200.00" split into "$1" and ",200.00"). The chunker respects
   paragraph, newline, and sentence boundaries.
=============================================================================
"""

import logging
import re
from typing import Any, Dict, List, Optional

from backend.app.schemas import DocumentChunk

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 500      # Target character length per chunk
DEFAULT_CHUNK_OVERLAP = 100   # Overlap character length to preserve boundary context


class ChunkingEngine:
    """Configurable semantic text chunker preserving document and page provenance."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_page_text(
        self,
        page_text: str,
        doc_id: str,
        filename: str,
        page_number: int,
        start_chunk_index: int = 0,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DocumentChunk]:
        """Splits a single page's text into overlapping chunks respecting boundary breaks.

        Args:
            page_text: The extracted textual content of the page.
            doc_id: Identifier or hash of the document.
            filename: Original file name.
            page_number: 1-based page number.
            start_chunk_index: Chunk indexing offset for this page.
            extra_metadata: Optional additional metadata to store with chunk.

        Returns:
            List of DocumentChunk instances.
        """
        clean_text = page_text.strip()
        if not clean_text:
            return []

        chunks: List[DocumentChunk] = []

        # If page text is smaller than chunk size, return single chunk
        if len(clean_text) <= self.chunk_size:
            chunk_id = f"{doc_id}:p{page_number}:c{start_chunk_index}"
            meta = dict(extra_metadata or {})
            meta.update({
                "char_length": len(clean_text),
                "is_single_page_chunk": True,
            })
            return [
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    filename=filename,
                    page_number=page_number,
                    chunk_index=start_chunk_index,
                    text=clean_text,
                    metadata=meta,
                )
            ]

        # Break text using hierarchy of natural delimiters: paragraphs -> newlines -> sentences -> spaces
        start = 0
        chunk_idx = start_chunk_index
        text_len = len(clean_text)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)

            # If we're not at the very end of the text, look for a clean break point
            if end < text_len:
                # Search backwards from 'end' within the overlap zone for a clean boundary
                search_start = max(start + (self.chunk_size - self.chunk_overlap), start)
                snippet_to_search = clean_text[search_start:end]

                # 1. Paragraph boundary
                p_idx = snippet_to_search.rfind("\n\n")
                if p_idx != -1:
                    end = search_start + p_idx + 2
                else:
                    # 2. Line boundary (common in financial tables / invoices)
                    l_idx = snippet_to_search.rfind("\n")
                    if l_idx != -1:
                        end = search_start + l_idx + 1
                    else:
                        # 3. Sentence boundary
                        s_match = list(re.finditer(r"\.\s+", snippet_to_search))
                        if s_match:
                            end = search_start + s_match[-1].end()
                        else:
                            # 4. Word boundary
                            w_idx = snippet_to_search.rfind(" ")
                            if w_idx != -1:
                                end = search_start + w_idx + 1

            chunk_content = clean_text[start:end].strip()
            if chunk_content:
                chunk_id = f"{doc_id}:p{page_number}:c{chunk_idx}"
                meta = dict(extra_metadata or {})
                meta.update({
                    "char_start": start,
                    "char_end": end,
                    "char_length": len(chunk_content),
                })
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        filename=filename,
                        page_number=page_number,
                        chunk_index=chunk_idx,
                        text=chunk_content,
                        metadata=meta,
                    )
                )
                chunk_idx += 1

            if end >= text_len:
                break

            # Slide start forward by (chunk length - overlap)
            step = max(end - start - self.chunk_overlap, 1)
            start = start + step

        return chunks

    def chunk_document_pages(
        self,
        pages_text: List[tuple[int, str]],  # List of (page_number, text)
        doc_id: str,
        filename: str,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[DocumentChunk]:
        """Chunks a document consisting of multiple pages, preserving 1-based page provenance."""
        all_chunks: List[DocumentChunk] = []
        chunk_counter = 0

        for page_num, text in pages_text:
            page_chunks = self.chunk_page_text(
                page_text=text,
                doc_id=doc_id,
                filename=filename,
                page_number=page_num,
                start_chunk_index=chunk_counter,
                extra_metadata=extra_metadata,
            )
            all_chunks.extend(page_chunks)
            chunk_counter += len(page_chunks)

        logger.info(
            "Chunked document '%s' (%d pages) into %d chunks (size=%d, overlap=%d).",
            filename,
            len(pages_text),
            len(all_chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return all_chunks

