"""Offline unit tests for ChunkingEngine.

Tests:
- Configurable chunk size and overlap
- Boundary breaking (paragraphs, newlines, sentences)
- Metadata preservation (doc_id, filename, page_number, chunk_index)
- Empty text handling
"""

import pytest
from backend.app.chunking import ChunkingEngine


def test_chunking_invalid_parameters():
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        ChunkingEngine(chunk_size=0)

    with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
        ChunkingEngine(chunk_size=200, chunk_overlap=250)


def test_chunking_small_text_single_chunk():
    chunker = ChunkingEngine(chunk_size=500, chunk_overlap=100)
    text = "Short invoice line. Total: $500.00."
    chunks = chunker.chunk_page_text(
        page_text=text,
        doc_id="doc123",
        filename="invoice.pdf",
        page_number=1,
    )
    assert len(chunks) == 1
    assert chunks[0].doc_id == "doc123"
    assert chunks[0].filename == "invoice.pdf"
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == text
    assert chunks[0].chunk_id == "doc123:p1:c0"


def test_chunking_preserves_page_provenance_and_metadata():
    chunker = ChunkingEngine(chunk_size=100, chunk_overlap=20)
    pages = [
        (1, "Page 1 Header.\n\nDescription of service A.\nAmount: $100.00."),
        (2, "Page 2 Header.\n\nDescription of service B.\nAmount: $200.00."),
    ]
    chunks = chunker.chunk_document_pages(
        pages_text=pages,
        doc_id="audit_44",
        filename="report.pdf",
    )
    assert len(chunks) >= 2

    # Check that each chunk retains correct page number
    page1_chunks = [c for c in chunks if c.page_number == 1]
    page2_chunks = [c for c in chunks if c.page_number == 2]

    assert len(page1_chunks) >= 1
    assert len(page2_chunks) >= 1
    assert all(c.filename == "report.pdf" for c in chunks)
    assert all(c.doc_id == "audit_44" for c in chunks)


def test_chunking_splits_on_paragraph_boundaries():
    chunker = ChunkingEngine(chunk_size=120, chunk_overlap=20)
    p1 = "Paragraph 1 has some financial details about hosting fees."
    p2 = "Paragraph 2 details consulting rates and database maintenance."
    full_text = f"{p1}\n\n{p2}"

    chunks = chunker.chunk_page_text(
        page_text=full_text,
        doc_id="doc_p",
        filename="test.pdf",
        page_number=1,
    )
    assert len(chunks) >= 2
    # Verify paragraph 1 is cleanly separated
    assert "Paragraph 1" in chunks[0].text


def test_chunking_empty_text_returns_empty():
    chunker = ChunkingEngine(chunk_size=300, chunk_overlap=50)
    assert chunker.chunk_page_text("", "d1", "f1", 1) == []
    assert chunker.chunk_page_text("   \n\t  ", "d1", "f1", 1) == []

