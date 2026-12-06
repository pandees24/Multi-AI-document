"""Pydantic data schemas for financial extraction, chunking, and RAG pipeline.

Adheres strictly to the rule of never fabricating financial numbers:
missing or exempt fields must default to None (null in serialized JSON).
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ---------------- Financial Extraction Schemas ----------------

class LineItem(BaseModel):
    """Individual line item or service billed on an invoice or receipt."""
    description: Optional[str] = Field(
        default=None,
        description="Description of the product or service billed",
    )
    quantity: Optional[float] = Field(
        default=None,
        description="Quantity of units or hours billed",
    )
    unit_price: Optional[float] = Field(
        default=None,
        description="Unit price or hourly rate",
    )
    total_price: Optional[float] = Field(
        default=None,
        description="Total line item amount",
    )


class ExtractedFinancialData(BaseModel):
    """Structured financial fields extracted from documents.

    All fields must be None if not explicitly present in the document.
    Under NO circumstances should values or tax amounts be guessed.
    """
    vendor: Optional[str] = Field(
        default=None,
        description="Vendor, issuer, merchant, or service provider name",
    )
    date: Optional[str] = Field(
        default=None,
        description="Document date, transaction date, or invoice date",
    )
    invoice_number: Optional[str] = Field(
        default=None,
        description="Invoice number, trip ID, or reference identifier",
    )
    line_items: List[LineItem] = Field(
        default_factory=list,
        description="List of purchased items or billed services",
    )
    subtotal: Optional[float] = Field(
        default=None,
        description="Pre-tax subtotal amount",
    )
    tax: Optional[float] = Field(
        default=None,
        description="Tax amount charged. MUST be None (null) if missing or exempt.",
    )
    total: Optional[float] = Field(
        default=None,
        description="Total final amount billed or charged",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Currency code or symbol (e.g., 'USD', '$', 'EUR')",
    )
    source_snippets: Dict[str, Optional[str]] = Field(
        default_factory=dict,
        description="Verbatim text snippets from the document that ground each key field",
    )


# ---------------- Document Chunking & Retrieval Schemas ----------------

class DocumentChunk(BaseModel):
    """A semantic chunk of document text preserving provenance metadata."""
    chunk_id: str = Field(description="Unique identifier for this chunk (e.g. doc_id:p1:c0)")
    doc_id: str = Field(description="Identifier or hash of the parent document")
    filename: str = Field(description="Original filename of the document")
    page_number: int = Field(description="1-based page number where chunk text appears")
    chunk_index: int = Field(description="Index of this chunk within the document or page")
    text: str = Field(description="The text content of the chunk")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional chunk metadata (char offsets, extraction method, etc.)",
    )


class RetrievedPassage(BaseModel):
    """A retrieved chunk with similarity score for RAG context and citation."""
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    passage: str
    relevance_score: float = Field(
        description="Normalized similarity score (0.0 to 1.0; higher is more relevant)"
    )


# ---------------- RAG Pipeline & Validator Schemas ----------------

class ValidationResult(BaseModel):
    """Grounding and anti-hallucination validation report for generated answer."""
    is_grounded: bool = Field(description="True if facts in the answer are supported by retrieved passages")
    citations_valid: bool = Field(description="True if cited document filenames and pages exist in evidence")
    has_unconfirmed_claims: bool = Field(description="True if unverified claims or guessed numbers were detected")
    validation_notes: List[str] = Field(
        default_factory=list,
        description="Specific diagnostic notes, citations, or warning flags",
    )


class RAGResponse(BaseModel):
    """Complete traceable response from RAG pipeline."""
    question: str
    answer: str
    sources: List[RetrievedPassage] = Field(default_factory=list)
    evidence_quality: str = Field(
        description="Quality level of retrieved evidence: 'HIGH', 'MODERATE', 'LOW', or 'INSUFFICIENT'"
    )
    validation: ValidationResult
    stages_trace: Dict[str, Any] = Field(
        default_factory=dict,
        description="Audit trace of pipeline stages (retrieval stats, prompt size, model used)",
    )

