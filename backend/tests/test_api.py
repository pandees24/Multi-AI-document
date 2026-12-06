"""FastAPI API tests using TestClient.

Tests:
- Uploading valid document (PDF/image)
- Uploading invalid file types (.exe, empty file)
- Chat QA with grounded evidence
- Empty question validation
- Gemini failure (503 / 429) returning clear 503 JSON without stack trace
- Health and clear endpoints
- Document listing, extraction inspection, and deletion

Mocks are used ONLY inside tests, never in production app code.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient

from backend.app.config import get_settings
from backend.app.document_loader import reset_known_hashes
from backend.app.document_store import DocumentStore, get_document_store
from backend.app.exceptions import GeminiServiceUnavailableError
from backend.app.main import app
from backend.app.retriever import get_retriever
from backend.app.schemas import (
    ExtractedFinancialData,
    RAGResponse,
    RetrievedPassage,
    ValidationResult,
)
from backend.app.vector_store import VectorStore, get_vector_store

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_test_environment(monkeypatch, tmp_path):
    """Isolates vector store, document store, and upload directory in a temp folder."""
    reset_known_hashes()

    isolated_vector_store = VectorStore(ephemeral=True, collection_name=f"test_col_{tmp_path.name}")
    isolated_doc_store = DocumentStore(storage_path=tmp_path / "documents_meta.json")
    isolated_upload_dir = tmp_path / "uploads"
    isolated_upload_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("backend.app.vector_store.get_vector_store", lambda *args, **kwargs: isolated_vector_store)
    monkeypatch.setattr("backend.app.main.get_vector_store", lambda *args, **kwargs: isolated_vector_store)
    monkeypatch.setattr("backend.app.document_store.get_document_store", lambda *args, **kwargs: isolated_doc_store)
    monkeypatch.setattr("backend.app.main.get_document_store", lambda *args, **kwargs: isolated_doc_store)

    settings = get_settings()
    monkeypatch.setattr(settings, "upload_directory", isolated_upload_dir)

    get_retriever(force_new=True, vector_store=isolated_vector_store, document_store=isolated_doc_store)

    yield

    reset_known_hashes()


def test_health_check_endpoint():
    """GET /health returns 200 and system status without exposing secrets."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "gemini_model" in data
    assert "embedding_provider" in data
    assert "retrieval_relevance_threshold" in data
    # Ensure raw secret key is never leaked
    assert "gemini_api_key" not in data
    assert "API_KEY" not in str(data)


def test_upload_invalid_file_type():
    """POST /documents/upload rejects unsupported file extension with HTTP 400."""
    response = client.post(
        "/documents/upload",
        files=[("files", ("malicious.exe", b"MZ\x90\x00\x03\x00\x00\x00", "application/octet-stream"))],
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_upload_empty_file():
    """POST /documents/upload rejects empty 0-byte file with HTTP 400."""
    response = client.post(
        "/documents/upload",
        files=[("files", ("empty.pdf", b"", "application/pdf"))],
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


@patch("backend.app.main.extract_financial_data")
def test_upload_valid_document(mock_extract):
    """POST /documents/upload successfully ingests a valid document."""
    mock_extract.return_value = ExtractedFinancialData(
        vendor="APEX CLOUD SOLUTIONS INC.",
        total=864.0,
        subtotal=800.0,
        tax=64.0,
        currency="USD",
    )

    sample_path = Path(__file__).resolve().parent.parent.parent / "sample_documents" / "text_invoice.pdf"
    if not sample_path.exists():
        pytest.skip("Sample text_invoice.pdf not found on disk.")

    with open(sample_path, "rb") as f:
        file_bytes = f.read()

    response = client.post(
        "/documents/upload",
        files=[("files", ("test_text_invoice.pdf", file_bytes, "application/pdf"))],
    )
    assert response.status_code == 200
    data = response.json()
    assert "uploaded" in data
    assert len(data["uploaded"]) == 1

    uploaded_doc = data["uploaded"][0]
    assert uploaded_doc["filename"] == "test_text_invoice.pdf"
    assert uploaded_doc["status"] in ("processed", "processed_without_extraction")
    assert uploaded_doc["chunk_count"] >= 1
    assert uploaded_doc["extraction"]["vendor"] == "APEX CLOUD SOLUTIONS INC."
    assert uploaded_doc["extraction"]["total"] == 864.0

    doc_id = uploaded_doc["id"]

    # Verify document appears in GET /documents
    list_resp = client.get("/documents")
    assert list_resp.status_code == 200
    doc_ids = [d["id"] for d in list_resp.json()]
    assert doc_id in doc_ids

    # Verify extraction can be fetched via GET /documents/{id}/extraction
    ext_resp = client.get(f"/documents/{doc_id}/extraction")
    assert ext_resp.status_code == 200
    assert ext_resp.json()["vendor"] == "APEX CLOUD SOLUTIONS INC."

    # Clean up via DELETE /documents/{id}
    del_resp = client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["status"] == "deleted"


def test_chat_empty_question():
    """POST /chat returns HTTP 400 when question is blank or whitespace."""
    response = client.post("/chat", json={"question": "   "})
    assert response.status_code == 400
    assert "Question cannot be empty" in response.json()["detail"]


@patch("backend.app.main.get_rag_pipeline")
def test_chat_successful_answer(mock_get_rag):
    """POST /chat returns structured answer, sources, and evidence status."""
    mock_rag = MagicMock()
    mock_rag.answer_question.return_value = RAGResponse(
        question="What is the invoice total?",
        answer="The total amount due is $864.00 [text_invoice.pdf, Page 1].",
        sources=[
            RetrievedPassage(
                chunk_id="apex:p1:c0",
                doc_id="d1",
                filename="text_invoice.pdf",
                page_number=1,
                passage="APEX CLOUD SOLUTIONS INC. Total Amount Due: $864.00.",
                relevance_score=0.88,
            )
        ],
        evidence_quality="HIGH",
        validation=ValidationResult(
            is_grounded=True,
            citations_valid=True,
            has_unconfirmed_claims=False,
            validation_notes=["Grounding audit passed."],
        ),
    )
    mock_get_rag.return_value = mock_rag

    response = client.post(
        "/chat",
        json={
            "question": "What is the invoice total?",
            "document_ids": None,
            "history": [],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == "The total amount due is $864.00 [text_invoice.pdf, Page 1]."
    assert data["evidence_status"] == "HIGH"
    assert len(data["sources"]) == 1
    assert data["sources"][0]["filename"] == "text_invoice.pdf"
    assert data["sources"][0]["page"] == 1
    assert data["is_grounded"] is True


@patch("backend.app.main.get_rag_pipeline")
def test_chat_gemini_503_handled_gracefully(mock_get_rag):
    """POST /chat returns clear 503 JSON without stack trace when Gemini is unavailable."""
    mock_rag = MagicMock()
    mock_rag.answer_question.side_effect = GeminiServiceUnavailableError(
        "Gemini service unavailable (503 / High Demand) across all attempted models."
    )
    mock_get_rag.return_value = mock_rag

    response = client.post(
        "/chat",
        json={"question": "What was the tax amount?"},
    )
    assert response.status_code == 503
    data = response.json()
    assert "AI service busy, try again" in data["detail"]
    # Ensure no Python traceback is leaked in response
    assert "Traceback" not in str(data)
    assert "File \"" not in str(data)


def test_clear_chat_endpoint():
    """POST /chat/clear resets the conversation session."""
    response = client.post("/chat/clear")
    assert response.status_code == 200
    assert response.json()["status"] == "cleared"


def test_get_nonexistent_document_extraction():
    """GET /documents/{id}/extraction returns 404 for unknown ID."""
    response = client.get("/documents/non_existent_id_999/extraction")
    assert response.status_code == 404

