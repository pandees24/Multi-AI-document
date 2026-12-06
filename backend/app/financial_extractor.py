"""Financial Document Extraction Module.

Extracts structured financial records (vendor, invoice number, date, line items,
subtotal, tax, total, currency) using Gemini LLM with strict grounding constraints.

Key Invariants:
1. Anti-Fabrication: Missing or exempt fields MUST be null (None).
   Values must NEVER be guessed, inferred, or calculated.
2. Source Grounding: Verbatim text snippets are preserved for key fields
   in 'source_snippets' to enable audit trails.
3. Resilience: Cleans markdown formatting, handles malformed JSON gracefully,
   and raises ExtractionValidationError if schema validation fails.
"""

import json
import logging
import re
from typing import Optional

from backend.app.exceptions import ExtractionValidationError, LLMError
from backend.app.gemini_client import GeminiClient, get_gemini_client
from backend.app.schemas import ExtractedFinancialData

logger = logging.getLogger(__name__)

FINANCIAL_EXTRACTION_SYSTEM_PROMPT = """You are an expert financial document audit assistant.
Your task is to extract structured financial data from the provided document text into strict JSON format.

CRITICAL FINANCIAL EXTRACTION RULES:
1. NEVER INVENT, GUESS, OR FABRICATE any values, dates, vendor names, or amounts.
2. If any field is not explicitly present in the document text, return null for that field.
3. TAX FIELD: If tax is NOT explicitly billed, is exempt, or is absent (e.g. consulting tax-exempt invoices), you MUST set "tax": null. Do NOT calculate tax from subtotal and total.
4. AMOUNTS: Return amounts as plain numbers (float or integer, e.g. 864.00), not strings with currency symbols.
5. SOURCE SNIPPETS: For key fields ("vendor", "date", "invoice_number", "subtotal", "tax", "total"), provide the EXACT verbatim snippet of text from the document that confirms the value.
6. Return ONLY valid raw JSON matching the required schema. Do NOT wrap in markdown fences if possible, and do not add conversational preamble or postscript.

JSON SCHEMA:
{
  "vendor": string or null,
  "date": string or null,
  "invoice_number": string or null,
  "line_items": [
    {
      "description": string or null,
      "quantity": number or null,
      "unit_price": number or null,
      "total_price": number or null
    }
  ],
  "subtotal": number or null,
  "tax": number or null,
  "total": number or null,
  "currency": string or null,
  "source_snippets": {
    "vendor": string or null,
    "date": string or null,
    "invoice_number": string or null,
    "subtotal": string or null,
    "tax": string or null,
    "total": string or null
  }
}
"""


def clean_json_response(raw_text: str) -> str:
    """Strips markdown code fences and extraneous text from LLM response."""
    text = raw_text.strip()
    # Match markdown code block ```json ... ``` or ``` ... ```
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    return text


def extract_financial_data(
    document_text: str,
    filename: Optional[str] = None,
    gemini_client: Optional[GeminiClient] = None,
) -> ExtractedFinancialData:
    """Extracts structured financial fields from extracted document text.

    Args:
        document_text: Raw or OCR extracted text from document.
        filename: Optional filename for logging context.
        gemini_client: Optional GeminiClient instance (uses singleton if None).

    Returns:
        Validated ExtractedFinancialData object.

    Raises:
        ExtractionValidationError: If text is empty, output is malformed, or schema fails.
        GeminiServiceUnavailableError: If Gemini 503 persists after all retries and fallbacks.
        LLMError: If Gemini encounters another fatal error.
    """
    if not document_text or not document_text.strip():
        raise ExtractionValidationError(
            f"Cannot extract financial data: document text is empty for file '{filename or 'unknown'}'."
        )

    client = gemini_client or get_gemini_client()

    prompt = (
        f"DOCUMENT FILENAME: {filename or 'Unknown'}\n\n"
        f"DOCUMENT TEXT TO ANALYZE:\n{document_text}\n\n"
        "Extract the financial data as strict JSON following all rules."
    )

    logger.info("Requesting financial data extraction for '%s'...", filename or "document")
    raw_response = client.generate_content(
        contents=prompt,
        system_instruction=FINANCIAL_EXTRACTION_SYSTEM_PROMPT,
        temperature=0.0,
        response_mime_type="application/json",
    )

    cleaned_json = clean_json_response(raw_response)

    try:
        data_dict = json.loads(cleaned_json)
    except json.JSONDecodeError as err:
        logger.error("Failed to parse JSON from Gemini response for '%s': %s", filename, err)
        # Attempt minimal repair: extract outermost braces if present
        brace_match = re.search(r"\{[\s\S]*\}", cleaned_json)
        if brace_match:
            try:
                data_dict = json.loads(brace_match.group(0))
            except Exception:
                raise ExtractionValidationError(
                    f"Malformed JSON returned by extraction model for '{filename}': {err}"
                ) from err
        else:
            raise ExtractionValidationError(
                f"Model response did not contain valid JSON for '{filename}': {err}"
            ) from err

    if not isinstance(data_dict, dict):
        raise ExtractionValidationError(
            f"Extraction model did not return a JSON dictionary for '{filename}'."
        )

    try:
        extracted = ExtractedFinancialData.model_validate(data_dict)
    except Exception as validation_err:
        raise ExtractionValidationError(
            f"Extraction output failed schema validation for '{filename}': {validation_err}"
        ) from validation_err

    return extracted

