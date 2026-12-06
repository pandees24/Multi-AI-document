"""Live integration tests requiring actual Gemini API connectivity.

Marked with @pytest.mark.live and skipped by default during normal offline testing.
To execute live tests:
    pytest -m live
"""

from pathlib import Path
import pytest

from backend.app.config import get_settings
from backend.app.document_loader import load_from_path
from backend.app.financial_extractor import extract_financial_data
from backend.app.pdf_processor import extract_text_from_pdf
from backend.app.rag_pipeline import get_rag_pipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture(scope="module")
def check_gemini_available():
    """Skips live test if GEMINI_API_KEY is unset or default placeholder."""
    settings = get_settings()
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        pytest.skip("Skipping live Gemini tests: GEMINI_API_KEY not configured.")


@pytest.mark.live
def test_live_extraction_missing_tax(check_gemini_available):
    """Executes live extraction on invoice_missing_tax.pdf to verify tax is None."""
    sample_path = PROJECT_ROOT / "sample_documents" / "invoice_missing_tax.pdf"
    if not sample_path.exists():
        pytest.skip("Sample document invoice_missing_tax.pdf not found.")

    doc_info = load_from_path(sample_path, check_duplicates=False)
    pdf_res = extract_text_from_pdf(doc_info.content, filename=doc_info.filename)

    extracted = extract_financial_data(
        document_text=pdf_res.full_text,
        filename=doc_info.filename,
    )

    assert extracted.vendor is not None
    assert "Northwest" in extracted.vendor or "NORTHWEST" in extracted.vendor.upper()
    assert extracted.total == 2000.00
    # Rule 2: tax must be null/None
    assert extracted.tax is None


@pytest.mark.live
def test_live_rag_question(check_gemini_available):
    """Executes a full live RAG query against the sample invoice."""
    pipeline = get_rag_pipeline()
    response = pipeline.answer_question(
        question="What is the subtotal, tax rate, and total due on invoice INV-2024-001?",
    )

    assert response.answer is not None
    assert len(response.answer) > 0
    assert response.validation.is_grounded is True

