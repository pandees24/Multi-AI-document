"""Comprehensive test suite covering all 10 required operational scenarios.

Scenarios:
1. Text PDF extraction
2. Scanned PDF (image-only) via selective OCR
3. Receipt image (.png) via OCR
4. Missing tax invoice (Rule 2: tax must be null)
5. Answer present retrieval & grounded generation
6. Answer absent retrieval & anti-hallucination handling
7. Question about a non-uploaded document
8. Contradictory documents (conflicting financial records)
9. Invalid input handling (unsupported file, empty file, empty question)
10. API failure handling (503 / high demand mocked in test only)

All tests execute in isolated temporary storage without touching real data/chroma_db.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from backend.app.chunking import ChunkingEngine
from backend.app.config import get_settings
from backend.app.document_loader import load_from_path, reset_known_hashes
from backend.app.document_store import DocumentStore
from backend.app.exceptions import GeminiServiceUnavailableError
from backend.app.main import app
from backend.app.ocr_processor import extract_text_from_image
from backend.app.pdf_processor import extract_text_from_pdf
from backend.app.rag_pipeline import RAGPipeline
from backend.app.retriever import Retriever
from backend.app.schemas import (
    DocumentChunk,
    ExtractedFinancialData,
    RAGResponse,
    RetrievedPassage,
    ValidationResult,
)
from backend.app.vector_store import VectorStore

sample_dir = Path(__file__).resolve().parent.parent.parent / "sample_documents"
client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Guarantees complete isolation from real data/ directories."""
    reset_known_hashes()
    iso_store = VectorStore(ephemeral=True, collection_name=f"scen_{tmp_path.name}")
    iso_docs = DocumentStore(storage_path=tmp_path / "docs.json")
    iso_upload = tmp_path / "uploads"
    iso_upload.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("backend.app.vector_store.get_vector_store", lambda *args, **kwargs: iso_store)
    monkeypatch.setattr("backend.app.main.get_vector_store", lambda *args, **kwargs: iso_store)
    monkeypatch.setattr("backend.app.document_store.get_document_store", lambda *args, **kwargs: iso_docs)
    monkeypatch.setattr("backend.app.main.get_document_store", lambda *args, **kwargs: iso_docs)
    monkeypatch.setattr(get_settings(), "upload_directory", iso_upload)

    yield {
        "vector_store": iso_store,
        "doc_store": iso_docs,
        "upload_dir": iso_upload,
    }
    reset_known_hashes()


# Scenario 1: Text PDF
def test_scenario_1_text_pdf():
    """Scenario 1: Digital PDF with selectable text extracts without needing OCR."""
    pdf_path = sample_dir / "text_invoice.pdf"
    doc_info = load_from_path(pdf_path, check_duplicates=False)
    assert doc_info.is_pdf is True

    result = extract_text_from_pdf(doc_info.content, filename=doc_info.filename)
    assert result.total_pages == 1
    assert result.pages[0].extraction_method == "native"
    assert "APEX CLOUD SOLUTIONS INC." in result.full_text
    assert "INV-2024-001" in result.full_text
    assert "$864.00" in result.full_text


# Scenario 2: Scanned PDF
def test_scenario_2_scanned_pdf():
    """Scenario 2: Scanned bitmap PDF triggers selective OCR and recovers text."""
    pdf_path = sample_dir / "scanned_expense.pdf"
    doc_info = load_from_path(pdf_path, check_duplicates=False)

    result = extract_text_from_pdf(doc_info.content, filename=doc_info.filename)
    assert result.total_pages == 1
    assert result.pages[0].extraction_method == "ocr"
    assert "METRO TAXI" in result.full_text.upper()
    assert "48.50" in result.full_text or "FARE" in result.full_text.upper()


# Scenario 3: Receipt Image
def test_scenario_3_receipt_image():
    """Scenario 3: Receipt image (.png) processed via Tesseract OCR."""
    img_path = sample_dir / "receipt_image.png"
    doc_info = load_from_path(img_path, check_duplicates=False)
    assert doc_info.is_image is True

    ocr_result = extract_text_from_image(doc_info.content)
    assert "QUICKMART" in ocr_result.text.upper()
    assert len(ocr_result.text) > 50


# Scenario 4: Missing Tax
def test_scenario_4_missing_tax():
    """Scenario 4: Invoice with intentionally absent tax strictly results in tax = None."""
    pdf_path = sample_dir / "invoice_missing_tax.pdf"
    doc_info = load_from_path(pdf_path, check_duplicates=False)
    result = extract_text_from_pdf(doc_info.content, filename=doc_info.filename)

    assert "Tax" in result.full_text
    assert "Exempt" in result.full_text or "Not Billed" in result.full_text

    # Mock Gemini extraction returning valid schema with tax=None
    mock_client = MagicMock()
    mock_client.generate_content.return_value = (
        '{"vendor": "NORTHWEST ARCHITECTURAL CONSULTING LLC", "invoice_number": "NW-8821", '
        '"subtotal": 2000.0, "tax": null, "total": 2000.0, "currency": "USD", "line_items": []}'
    )
    from backend.app.financial_extractor import extract_financial_data
    extracted = extract_financial_data(result.full_text, filename="invoice_missing_tax.pdf", gemini_client=mock_client)
    assert extracted.tax is None
    assert extracted.total == 2000.0


# Scenario 5: Answer Present
def test_scenario_5_answer_present(isolated_env):
    """Scenario 5: Answer present query retrieves targeted chunks and generates citation."""
    store = isolated_env["vector_store"]
    chunk = DocumentChunk(
        chunk_id="apex:p1:c0",
        doc_id="apex_01",
        filename="text_invoice.pdf",
        page_number=1,
        chunk_index=0,
        text="APEX CLOUD SOLUTIONS INC. Subtotal: $800.00. Tax (8.0%): $64.00. Total Amount Due: $864.00.",
    )
    store.add_chunks([chunk])
    retriever = Retriever(vector_store=store, relevance_threshold=0.30)

    mock_gemini = MagicMock()
    mock_gemini.generate_content.return_value = (
        "The subtotal is $800.00 and total due is $864.00 [text_invoice.pdf, Page 1]."
    )

    rag = RAGPipeline(retriever=retriever, gemini_client=mock_gemini)
    resp = rag.answer_question("What is the subtotal and total on the Apex invoice?")

    assert len(resp.sources) >= 1
    assert resp.sources[0].filename == "text_invoice.pdf"
    assert "864.00" in resp.answer
    assert resp.evidence_quality in ("HIGH", "MODERATE")


# Scenario 6: Answer Absent
def test_scenario_6_answer_absent(isolated_env):
    """Scenario 6: Completely unmentioned information returns insufficient evidence declaration."""
    store = isolated_env["vector_store"]
    chunk = DocumentChunk(
        chunk_id="apex:p1:c0",
        doc_id="apex_01",
        filename="text_invoice.pdf",
        page_number=1,
        chunk_index=0,
        text="APEX CLOUD SOLUTIONS INC. Total Amount Due: $864.00.",
    )
    store.add_chunks([chunk])
    retriever = Retriever(vector_store=store, relevance_threshold=0.45)

    mock_gemini = MagicMock()
    mock_gemini.generate_content.return_value = (
        "The provided documents do not contain information regarding reactor warranty expiration."
    )

    rag = RAGPipeline(retriever=retriever, gemini_client=mock_gemini)
    resp = rag.answer_question("What is the quantum reactor warranty expiration date?")

    assert "not contain" in resp.answer.lower() or "missing" in resp.answer.lower()
    assert resp.evidence_quality == "INSUFFICIENT"


# Scenario 7: Non-Uploaded Document
def test_scenario_7_non_uploaded_document(isolated_env):
    """Scenario 7: Question filtered by a non-uploaded document returns empty evidence."""
    store = isolated_env["vector_store"]
    store.add_chunks([
        DocumentChunk(
            chunk_id="apex:p1:c0",
            doc_id="apex_01",
            filename="text_invoice.pdf",
            page_number=1,
            chunk_index=0,
            text="APEX CLOUD SOLUTIONS INC. Total: $864.00.",
        )
    ])
    retriever = Retriever(vector_store=store)
    passages = retriever.retrieve(
        query="What is the total amount?",
        filenames=["ghost_invoice_999.pdf"],
    )
    assert passages == []


# Scenario 8: Contradictory Documents
def test_scenario_8_contradictory_documents(isolated_env):
    """Scenario 8: Synthetic conflicting invoices are detected and cited with discrepancy."""
    store = isolated_env["vector_store"]
    chunks = [
        DocumentChunk(
            chunk_id="docA:p1:c0",
            doc_id="doc_A",
            filename="invoice_v1.pdf",
            page_number=1,
            chunk_index=0,
            text="Invoice INV-2024-001. Issued October 15, 2024. Total Amount Due: $864.00.",
        ),
        DocumentChunk(
            chunk_id="docB:p1:c0",
            doc_id="doc_B",
            filename="invoice_v2_conflicting.pdf",
            page_number=1,
            chunk_index=0,
            text="Invoice INV-2024-001. Revised October 18, 2024. Total Amount Due: $1,250.00.",
        ),
    ]
    store.add_chunks(chunks)
    retriever = Retriever(vector_store=store, relevance_threshold=0.25)

    mock_gemini = MagicMock()
    mock_gemini.generate_content.return_value = (
        "There is a contradiction between documents for Invoice INV-2024-001: "
        "[invoice_v1.pdf, Page 1] states the total is $864.00, while "
        "[invoice_v2_conflicting.pdf, Page 1] states the total is $1,250.00."
    )

    rag = RAGPipeline(retriever=retriever, gemini_client=mock_gemini)
    resp = rag.answer_question("What is the total amount for Invoice INV-2024-001?")

    assert len(resp.sources) == 2
    assert "contradiction" in resp.answer.lower()
    assert "$864.00" in resp.answer
    assert "$1,250.00" in resp.answer


# Scenario 9: Invalid Input Handling
def test_scenario_9_invalid_input():
    """Scenario 9: Rejection of unsupported extensions, empty files, and empty questions."""
    # 1. Unsupported file format
    resp1 = client.post(
        "/documents/upload",
        files=[("files", ("malware.exe", b"MZ\x00\x00", "application/octet-stream"))],
    )
    assert resp1.status_code == 400
    assert "Unsupported file type" in resp1.json()["detail"]

    # 2. Empty file
    resp2 = client.post(
        "/documents/upload",
        files=[("files", ("zero_bytes.pdf", b"", "application/pdf"))],
    )
    assert resp2.status_code == 400
    assert "empty" in resp2.json()["detail"].lower()

    # 3. Empty question
    resp3 = client.post("/chat", json={"question": "   "})
    assert resp3.status_code == 400
    assert "Question cannot be empty" in resp3.json()["detail"]


# Scenario 10: API Failure Handling
def test_scenario_10_api_failure():
    """Scenario 10: LLM failure after retries returns 503 without Python tracebacks."""
    with patch("backend.app.main.get_rag_pipeline") as mock_get_rag:
        mock_rag = MagicMock()
        mock_rag.answer_question.side_effect = GeminiServiceUnavailableError(
            "Gemini service unavailable (503 / High Demand) across all attempted models."
        )
        mock_get_rag.return_value = mock_rag

        resp = client.post("/chat", json={"question": "What is the tax rate?"})
        assert resp.status_code == 503
        data = resp.json()
        assert "AI service busy, try again" in data["detail"]
        assert "Traceback" not in str(data)
        assert "File \"" not in str(data)
