"""Offline unit tests for AnswerValidator anti-hallucination guardrails.

Tests:
- Grounded answer with citations and matching numbers passes validation.
- Unconfirmed financial numbers (fabricated figures) are detected.
- Proper handling of explicit missing-evidence declarations.
- Speculative phrasing detection.
"""

import pytest
from backend.app.answer_validator import AnswerValidator
from backend.app.schemas import RetrievedPassage


@pytest.fixture
def sample_passages():
    return [
        RetrievedPassage(
            chunk_id="c1",
            doc_id="d1",
            filename="text_invoice.pdf",
            page_number=1,
            passage="APEX CLOUD SOLUTIONS INC. Subtotal: $800.00. Tax: $64.00. Total Amount Due: $864.00.",
            relevance_score=0.85,
        ),
    ]


def test_validator_grounded_answer(sample_passages):
    validator = AnswerValidator()
    answer = "The total amount due is $864.00 and tax is $64.00 [text_invoice.pdf, Page 1]."

    result = validator.validate(answer=answer, retrieved_passages=sample_passages)

    assert result.is_grounded is True
    assert result.citations_valid is True
    assert result.has_unconfirmed_claims is False


def test_validator_detects_unconfirmed_fabricated_amounts(sample_passages):
    validator = AnswerValidator()
    # Model hallucinated $999.00 and $1,500.00 which appear nowhere in the evidence
    answer = "The total amount due is $999.00 with a late fee of $1500.00 [text_invoice.pdf, Page 1]."

    result = validator.validate(answer=answer, retrieved_passages=sample_passages)

    assert result.is_grounded is False
    assert result.has_unconfirmed_claims is True
    assert any("Anti-hallucination alert" in note for note in result.validation_notes)


def test_validator_handles_missing_evidence_declaration():
    validator = AnswerValidator()
    answer = "The provided documents do not contain any information about international wire fees."

    # Even with empty retrieved passages, an explicit statement of missing info is grounded
    result = validator.validate(answer=answer, retrieved_passages=[])

    assert result.is_grounded is True
    assert result.has_unconfirmed_claims is False
    assert any("Correctly reported that no evidence was available" in note for note in result.validation_notes)


def test_validator_flags_speculative_phrasing(sample_passages):
    validator = AnswerValidator()
    answer = "The total is $864.00 [text_invoice.pdf, Page 1]. It probably means cloud server maintenance is included."

    result = validator.validate(answer=answer, retrieved_passages=sample_passages)

    # Numbers match, but speculative language was used
    assert any("Style alert" in note for note in result.validation_notes)

