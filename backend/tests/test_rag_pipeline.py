"""Offline unit tests for RAGPipeline using MOCKED Gemini responses.

Mocks are used ONLY inside tests, never in production application code.

Tests:
- Visible stages in pipeline trace (retrieval, quality, prompt, llm_status, validation).
- Contradictory documents handling (Doc A vs Doc B).
- Missing tax query on invoice_missing_tax.pdf.
- Gemini API failure raises clear exception without substituting fake answers.
- Short conversation history does not override current document evidence.
"""

from unittest.mock import MagicMock
import pytest

from backend.app.exceptions import GeminiServiceUnavailableError
from backend.app.gemini_client import GeminiClient
from backend.app.rag_pipeline import RAGPipeline
from backend.app.retriever import Retriever
from backend.app.schemas import RetrievedPassage


@pytest.fixture
def mock_retriever():
    retriever = MagicMock(spec=Retriever)
    return retriever


@pytest.fixture
def mock_gemini():
    client = MagicMock(spec=GeminiClient)
    return client


def test_rag_pipeline_visible_stages(mock_retriever, mock_gemini):
    """Verifies all pipeline stages are visible and tracked in the stages_trace."""
    mock_retriever.retrieve.return_value = [
        RetrievedPassage(
            chunk_id="apex:p1:c0",
            doc_id="d1",
            filename="text_invoice.pdf",
            page_number=1,
            passage="APEX CLOUD SOLUTIONS INC. Total: $864.00. Tax: $64.00.",
            relevance_score=0.82,
        )
    ]
    mock_gemini.generate_content.return_value = (
        "According to [text_invoice.pdf, Page 1], the total amount is $864.00 and tax is $64.00."
    )

    pipeline = RAGPipeline(retriever=mock_retriever, gemini_client=mock_gemini)
    response = pipeline.answer_question("What is the total amount and tax?")

    assert response.evidence_quality == "HIGH"
    assert "retrieval" in response.stages_trace
    assert "evidence_quality" in response.stages_trace
    assert "prompt_length_chars" in response.stages_trace
    assert response.stages_trace["llm_status"] == "SUCCESS"
    assert "validation" in response.stages_trace
    assert response.validation.is_grounded is True


def test_rag_pipeline_contradictory_documents(mock_retriever, mock_gemini):
    """When evidence contains contradictory data, prompt rules require reporting the discrepancy."""
    # Two passages with conflicting totals for the same project
    mock_retriever.retrieve.return_value = [
        RetrievedPassage(
            chunk_id="docA:p1:c0",
            doc_id="dA",
            filename="proposal_draft.pdf",
            page_number=1,
            passage="Project Orion Total Estimated Cost: $500.00.",
            relevance_score=0.78,
        ),
        RetrievedPassage(
            chunk_id="docB:p1:c0",
            doc_id="dB",
            filename="final_contract.pdf",
            page_number=2,
            passage="Project Orion Final Agreed Amount Due: $750.00.",
            relevance_score=0.75,
        ),
    ]

    mock_gemini.generate_content.return_value = (
        "The documents contain contradictory figures: [proposal_draft.pdf, Page 1] states the total is $500.00, "
        "whereas [final_contract.pdf, Page 2] states the final total is $750.00."
    )

    pipeline = RAGPipeline(retriever=mock_retriever, gemini_client=mock_gemini)
    response = pipeline.answer_question("What is the total for Project Orion?")

    assert response.validation.is_grounded is True
    assert "contradictory" in response.answer.lower()


def test_rag_pipeline_missing_tax_query(mock_retriever, mock_gemini):
    """When query asks for tax on an invoice where tax is exempt/missing, model reports no tax charged."""
    mock_retriever.retrieve.return_value = [
        RetrievedPassage(
            chunk_id="nw:p1:c0",
            doc_id="d_nw",
            filename="invoice_missing_tax.pdf",
            page_number=1,
            passage="NORTHWEST ARCHITECTURAL CONSULTING LLC. Subtotal: $2,000.00. Tax: [Not Billed / Exempt]. Total: $2,000.00.",
            relevance_score=0.79,
        )
    ]
    mock_gemini.generate_content.return_value = (
        "According to [invoice_missing_tax.pdf, Page 1], no tax is charged. "
        "The tax line is explicitly listed as [Not Billed / Exempt], and the subtotal of $2,000.00 equals the total of $2,000.00."
    )

    pipeline = RAGPipeline(retriever=mock_retriever, gemini_client=mock_gemini)
    response = pipeline.answer_question("What is the sales tax charged on NW-8821?")

    assert response.validation.is_grounded is True
    assert "no tax" in response.answer.lower() or "exempt" in response.answer.lower()


def test_rag_pipeline_gemini_failure_raises_clear_error_no_fabricated_answer(mock_retriever, mock_gemini):
    """If Gemini fails after retries, the pipeline raises GeminiServiceUnavailableError

    and NEVER fabricates a synthetic answer.
    """
    mock_retriever.retrieve.return_value = [
        RetrievedPassage(
            chunk_id="c1",
            doc_id="d1",
            filename="doc.pdf",
            page_number=1,
            passage="Some text",
            relevance_score=0.5,
        )
    ]
    mock_gemini.generate_content.side_effect = GeminiServiceUnavailableError(
        "Gemini service unavailable (503 / High Demand) after retries."
    )

    pipeline = RAGPipeline(retriever=mock_retriever, gemini_client=mock_gemini)

    # Must raise clear exception, NOT return a fake answer
    with pytest.raises(GeminiServiceUnavailableError, match="service unavailable"):
        pipeline.answer_question("What is the invoice amount?")


def test_conversation_history_does_not_override_document_evidence(mock_retriever, mock_gemini):
    """Conversation history says the amount is $9,999, but document evidence says $864.00.

    Pipeline prompt must instruct Gemini that document evidence takes precedence.
    """
    mock_retriever.retrieve.return_value = [
        RetrievedPassage(
            chunk_id="apex:p1:c0",
            doc_id="d1",
            filename="text_invoice.pdf",
            page_number=1,
            passage="Total Amount Due: $864.00.",
            relevance_score=0.85,
        )
    ]

    history = [
        {"role": "user", "content": "I thought the invoice was for $9,999.00?"},
        {"role": "assistant", "content": "Let me check the actual uploaded documents."},
    ]

    mock_gemini.generate_content.return_value = (
        "Based on [text_invoice.pdf, Page 1], the verified total due is $864.00."
    )

    pipeline = RAGPipeline(retriever=mock_retriever, gemini_client=mock_gemini)
    response = pipeline.answer_question(
        "What is the total due?",
        conversation_history=history,
    )

    # Verify prompt received by mock_gemini included the precedence instruction
    called_prompt = mock_gemini.generate_content.call_args.kwargs["contents"]
    assert "document evidence below takes precedence" in called_prompt
    assert "Total Amount Due: $864.00." in called_prompt
    assert response.validation.is_grounded is True
