"""Offline unit tests for Financial Extractor using MOCKED Gemini responses.

Mocks are used ONLY inside tests, never in production application code.

Tests:
- Missing tax produces tax = None (null), never fabricated.
- Malformed JSON handling and recovery.
- Validation errors on unparseable outputs.
- Preservation of source snippets for grounding.
"""

from unittest.mock import MagicMock
import pytest

from backend.app.exceptions import ExtractionValidationError
from backend.app.financial_extractor import extract_financial_data
from backend.app.gemini_client import GeminiClient


def test_extraction_missing_tax_must_be_null():
    """Validates that for an invoice with missing/exempt tax, tax is None (null)."""
    mock_client = MagicMock(spec=GeminiClient)
    # Mock LLM returning tax: null as instructed for invoice_missing_tax.pdf
    mock_client.generate_content.return_value = """{
        "vendor": "Northwest Architectural Consulting LLC",
        "date": "October 22, 2024",
        "invoice_number": "NW-8821",
        "line_items": [
            {
                "description": "Structural Feasibility Advisory",
                "quantity": 8.0,
                "unit_price": 150.0,
                "total_price": 1200.0
            },
            {
                "description": "Zoning Compliance Documentation Review",
                "quantity": 4.0,
                "unit_price": 200.0,
                "total_price": 800.0
            }
        ],
        "subtotal": 2000.00,
        "tax": null,
        "total": 2000.00,
        "currency": "USD",
        "source_snippets": {
            "vendor": "NORTHWEST ARCHITECTURAL CONSULTING LLC",
            "tax": "Tax: [Not Billed / Exempt]",
            "total": "Total Due: $2,000.00"
        }
    }"""

    doc_text = "NORTHWEST ARCHITECTURAL CONSULTING LLC\nTax: [Not Billed / Exempt]\nTotal: $2,000.00"
    extracted = extract_financial_data(
        document_text=doc_text,
        filename="invoice_missing_tax.pdf",
        gemini_client=mock_client,
    )

    assert extracted.vendor == "Northwest Architectural Consulting LLC"
    assert extracted.subtotal == 2000.00
    assert extracted.total == 2000.00
    # CRITICAL INVARIANT: tax must be None
    assert extracted.tax is None
    assert extracted.source_snippets.get("tax") == "Tax: [Not Billed / Exempt]"


def test_extraction_handles_markdown_code_blocks():
    """Handles responses wrapped in ```json ... ``` markdown fences."""
    mock_client = MagicMock(spec=GeminiClient)
    mock_client.generate_content.return_value = """```json
    {
        "vendor": "QuickMart Grocery",
        "date": "2024-10-18",
        "invoice_number": null,
        "line_items": [
            {"description": "Organic Whole Milk", "quantity": 1, "unit_price": 3.49, "total_price": 3.49}
        ],
        "subtotal": 21.47,
        "tax": 1.07,
        "total": 22.54,
        "currency": "$",
        "source_snippets": {"total": "TOTAL AMOUNT: $22.54"}
    }
    ```"""

    extracted = extract_financial_data("Receipt text", "receipt.png", gemini_client=mock_client)
    assert extracted.vendor == "QuickMart Grocery"
    assert extracted.tax == 1.07
    assert extracted.total == 22.54


def test_extraction_malformed_json_raises_validation_error():
    """When the model outputs unparseable text, raises ExtractionValidationError."""
    mock_client = MagicMock(spec=GeminiClient)
    mock_client.generate_content.return_value = "Sorry, I am unable to extract this data because ..."

    with pytest.raises(ExtractionValidationError, match="did not contain valid JSON"):
        extract_financial_data("Some text", "doc.pdf", gemini_client=mock_client)


def test_extraction_empty_document_raises_validation_error():
    """Empty document text must fail early without making LLM calls."""
    mock_client = MagicMock(spec=GeminiClient)
    with pytest.raises(ExtractionValidationError, match="document text is empty"):
        extract_financial_data("", "empty.pdf", gemini_client=mock_client)

    mock_client.generate_content.assert_not_called()

