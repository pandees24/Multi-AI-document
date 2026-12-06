"""Offline unit tests for VectorStore and Retriever.

Tests:
- Retrieval relevance: relevant query ranks top match first with high score
- Answer-present vs answer-absent retrieval
- Querying for non-uploaded document (filter by non-existent doc)
- Multi-document filtering
"""

import tempfile
from pathlib import Path
import pytest

from backend.app.embeddings import get_embedding_service
from backend.app.retriever import Retriever
from backend.app.schemas import DocumentChunk
from backend.app.vector_store import VectorStore


@pytest.fixture
def temp_vector_store():
    """Creates an isolated in-memory Chroma vector store for testing."""
    store = VectorStore(
        ephemeral=True,
        collection_name="test_collection",
    )
    yield store
    store.clear()


@pytest.fixture
def populated_retriever(temp_vector_store):
    """Populates store with synthetic financial chunks and returns Retriever."""
    chunks = [
        DocumentChunk(
            chunk_id="apex:p1:c0",
            doc_id="apex_001",
            filename="text_invoice.pdf",
            page_number=1,
            chunk_index=0,
            text="APEX CLOUD SOLUTIONS INC. Cloud Infrastructure Hosting (AWS Enterprise) 1 Month $150.00. Subtotal: $800.00. Tax (8.0%): $64.00. Total Amount Due: $864.00.",
        ),
        DocumentChunk(
            chunk_id="apex:p1:c1",
            doc_id="apex_001",
            filename="text_invoice.pdf",
            page_number=1,
            chunk_index=1,
            text="PostgreSQL Database Optimization & Tuning 2 Hours $100.00 $200.00. Quarterly Security & Penetration Audit 3 Hours $150.00 $450.00.",
        ),
        DocumentChunk(
            chunk_id="taxi:p1:c0",
            doc_id="taxi_883",
            filename="scanned_expense.pdf",
            page_number=1,
            chunk_index=0,
            text="METRO TAXI CAB SERVICES - OFFICIAL TRIP RECEIPT. TRIP ID: TX-2024-88310. METER FARE: $48.50. AIRPORT ACCESS FEE: $3.25. TOTAL EXPENSE: $67.85.",
        ),
        DocumentChunk(
            chunk_id="exempt:p1:c0",
            doc_id="exempt_99",
            filename="invoice_missing_tax.pdf",
            page_number=1,
            chunk_index=0,
            text="NORTHWEST ARCHITECTURAL CONSULTING LLC. Invoice Number: NW-8821. Subtotal: $2,000.00. Tax: [Not Billed / Exempt]. Total Due: $2,000.00. Consulting tax-exempt.",
        ),
    ]
    temp_vector_store.add_chunks(chunks)
    retriever = Retriever(vector_store=temp_vector_store, relevance_threshold=0.20)
    return retriever


def test_retrieval_relevance(populated_retriever):
    """Relevant query retrieves the targeted financial passage with high similarity."""
    results = populated_retriever.retrieve(
        query="What was the meter fare for Metro Taxi cab?",
        top_k=2,
    )
    assert len(results) >= 1
    top = results[0]
    assert top.filename == "scanned_expense.pdf"
    assert "METRO TAXI CAB" in top.passage
    assert "METER FARE: $48.50" in top.passage
    assert top.relevance_score > 0.40


def test_answer_present_vs_absent_retrieval(populated_retriever):
    """Checks that an answer-present query returns relevant chunks, while an answer-absent

    query (unrelated domain) returns no high-confidence chunks.
    """
    # 1. Answer present query
    present_results = populated_retriever.retrieve(
        query="Cloud Infrastructure Hosting AWS Enterprise monthly cost",
        top_k=2,
        threshold=0.35,
    )
    assert len(present_results) >= 1
    assert "AWS Enterprise" in present_results[0].passage

    # 2. Answer absent query (completely alien topic not in invoices)
    absent_results = populated_retriever.retrieve(
        query="Quantum gravity teleportation warp drive reactor core temperature",
        top_k=2,
        threshold=0.50,  # High relevance bar
    )
    # The alien topic should fail to produce high-relevance matches
    assert len(absent_results) == 0


def test_query_non_uploaded_document(populated_retriever):
    """When filtering by a non-existent document filename, returns empty list."""
    results = populated_retriever.retrieve(
        query="What is the total amount?",
        filenames=["non_existent_document_123.pdf"],
        top_k=3,
    )
    assert results == []


def test_document_metadata_filtering(populated_retriever):
    """Filters results strictly to the specified document."""
    # Query mentions terms that might match both apex and exempt, but filter to exempt
    results = populated_retriever.retrieve(
        query="Total amount due",
        filenames=["invoice_missing_tax.pdf"],
        top_k=5,
    )
    assert len(results) >= 1
    assert all(r.filename == "invoice_missing_tax.pdf" for r in results)
    assert any("NORTHWEST ARCHITECTURAL" in r.passage for r in results)


def test_named_vendor_ranking_and_unrelated_exclusion(populated_retriever):
    """When question names a vendor (Apex Cloud Solutions), rank that document first

    and completely exclude passages from unrelated documents (Metro Taxi, Northwest Architectural).
    """
    results = populated_retriever.retrieve(
        query="What is the total amount due and tax on the Apex Cloud Solutions invoice?",
        top_k=5,
    )
    assert len(results) >= 1
    # All returned chunks must belong exclusively to the named vendor/document
    for r in results:
        assert r.filename == "text_invoice.pdf"
        assert "scanned_expense.pdf" != r.filename
        assert "invoice_missing_tax.pdf" != r.filename
    assert any("APEX CLOUD SOLUTIONS" in r.passage for r in results)


def test_named_vendor_sample_documents():
    """Integration test using the actual sample documents.

    When asking about 'Apex Cloud Solutions', passages from invoice_missing_tax.pdf
    or other documents must NOT appear in evidence.
    """
    from backend.app.chunking import ChunkingEngine
    from backend.app.document_loader import load_from_path
    from backend.app.pdf_processor import extract_text_from_pdf

    sample_dir = Path(__file__).resolve().parent.parent.parent / "sample_documents"
    text_invoice_path = sample_dir / "text_invoice.pdf"
    missing_tax_path = sample_dir / "invoice_missing_tax.pdf"

    if not text_invoice_path.exists() or not missing_tax_path.exists():
        pytest.skip("Sample documents not found on disk.")

    store = VectorStore(ephemeral=True, collection_name="sample_test_col")
    chunker = ChunkingEngine(chunk_size=400, chunk_overlap=80)

    # Ingest text_invoice.pdf
    info1 = load_from_path(text_invoice_path, check_duplicates=False)
    pages1 = [(p.page_number, p.text) for p in extract_text_from_pdf(info1.content, filename=info1.filename).pages]
    chunks1 = chunker.chunk_document_pages(pages1, doc_id="text_inv_1", filename=info1.filename)
    store.add_chunks(chunks1)

    # Ingest invoice_missing_tax.pdf
    info2 = load_from_path(missing_tax_path, check_duplicates=False)
    pages2 = [(p.page_number, p.text) for p in extract_text_from_pdf(info2.content, filename=info2.filename).pages]
    chunks2 = chunker.chunk_document_pages(pages2, doc_id="missing_tax_2", filename=info2.filename)
    store.add_chunks(chunks2)

    retriever = Retriever(vector_store=store, relevance_threshold=0.30)
    results = retriever.retrieve(
        query="What is the total amount due on the Apex Cloud Solutions invoice?",
        top_k=5,
    )

    assert len(results) >= 1
    # Verify no chunk from invoice_missing_tax.pdf leaked into evidence
    assert all(r.filename == "text_invoice.pdf" for r in results)
    assert not any(r.filename == "invoice_missing_tax.pdf" for r in results)


def test_dynamic_novel_vendor_detection_from_document_store():
    """Verifies vendor detection is purely dynamic without any hardcoded names.

    Registers a completely novel synthetic vendor ('Solaris Quantum Technologies LLC')
    in DocumentStore and checks that querying for that vendor ranks its chunks first
    and excludes other unrelated documents.
    """
    from backend.app.document_store import DocumentRecord, DocumentStore
    from backend.app.schemas import ExtractedFinancialData

    temp_store = VectorStore(ephemeral=True, collection_name="novel_vendor_col")
    
    # Create isolated doc store with temp storage path
    import tempfile
    with tempfile.TemporaryDirectory() as tmp_dir:
        doc_store = DocumentStore(storage_path=Path(tmp_dir) / "docs.json")
        
        novel_doc = DocumentRecord(
            id="doc_solaris_99",
            filename="solaris_billing.pdf",
            size_bytes=5120,
            file_hash="hash_solaris_99",
            page_count=1,
            chunk_count=1,
            upload_time="2026-11-04T12:00:00Z",
            extraction=ExtractedFinancialData(
                vendor="SOLARIS QUANTUM TECHNOLOGIES LLC",
                total=14500.0,
                tax=1160.0,
                currency="USD",
            ),
        )
        doc_store.add_document(novel_doc)

        other_doc = DocumentRecord(
            id="doc_other_77",
            filename="generic_other.pdf",
            size_bytes=2048,
            file_hash="hash_other_77",
            page_count=1,
            chunk_count=1,
            upload_time="2026-11-04T12:05:00Z",
            extraction=ExtractedFinancialData(
                vendor="COMMON HARDWARE DISTRIBUTORS",
                total=350.0,
                tax=28.0,
                currency="USD",
            ),
        )
        doc_store.add_document(other_doc)

        # Chunks in vector store
        chunks = [
            DocumentChunk(
                chunk_id="solaris:p1:c0",
                doc_id="doc_solaris_99",
                filename="solaris_billing.pdf",
                page_number=1,
                chunk_index=0,
                text="SOLARIS QUANTUM TECHNOLOGIES LLC. Supercomputing monthly cluster allocation. Total: $14,500.00.",
            ),
            DocumentChunk(
                chunk_id="other:p1:c0",
                doc_id="doc_other_77",
                filename="generic_other.pdf",
                page_number=1,
                chunk_index=0,
                text="COMMON HARDWARE DISTRIBUTORS. Ethernet cables and rack mounts. Total: $350.00.",
            ),
        ]
        temp_store.add_chunks(chunks)

        retriever = Retriever(
            vector_store=temp_store,
            document_store=doc_store,
            relevance_threshold=0.25,
        )

        # Query naming the novel vendor
        results = retriever.retrieve(
            query="What is the total billed by Solaris Quantum Technologies?",
            top_k=3,
        )

        assert len(results) >= 1
        # All returned chunks must belong to the novel vendor
        assert all(r.filename == "solaris_billing.pdf" for r in results)
        assert not any(r.filename == "generic_other.pdf" for r in results)
        assert "SOLARIS QUANTUM" in results[0].passage


