"""FastAPI Backend Application for Multimodal Financial Document Assistant.

Exposes RESTful endpoints for:
- Document upload, chunking, and financial data extraction
- Document listing, deletion, and extraction review
- Grounded conversational QA (RAG) with provenance citations and anti-hallucination validation
- Health and configuration verification (no secrets)
"""

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from backend.app.chunking import ChunkingEngine
from backend.app.config import get_settings
from backend.app.document_loader import (
    CorruptDocumentError,
    DuplicateDocumentError,
    FileSizeExceededError,
    InvalidFileTypeError,
    load_and_validate_file,
    unregister_hash,
)
from backend.app.document_store import DocumentRecord, get_document_store
from backend.app.exceptions import (
    ExtractionValidationError,
    GeminiServiceUnavailableError,
    LLMError,
    RateLimitError,
)
from backend.app.financial_extractor import extract_financial_data
from backend.app.ocr_processor import extract_text_from_image
from backend.app.pdf_processor import extract_text_from_pdf
from backend.app.rag_pipeline import get_rag_pipeline
from backend.app.schemas import ExtractedFinancialData
from backend.app.vector_store import get_vector_store

logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Multimodal Financial Document Assistant API",
    description="Backend API for financial document extraction and grounded RAG.",
    version="1.0.0",
)

# CORS configuration for Vite dev server and common frontend hosts
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "*",  # Safe in development
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------------
# Global Exception Handlers (Clean User-Friendly JSON, No Stack Traces)
# -----------------------------------------------------------------------------

@app.exception_handler(InvalidFileTypeError)
async def handle_invalid_file_type(request: Request, exc: InvalidFileTypeError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


@app.exception_handler(FileSizeExceededError)
async def handle_file_size_exceeded(request: Request, exc: FileSizeExceededError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


@app.exception_handler(CorruptDocumentError)
async def handle_corrupt_document(request: Request, exc: CorruptDocumentError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


@app.exception_handler(DuplicateDocumentError)
async def handle_duplicate_document(request: Request, exc: DuplicateDocumentError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


@app.exception_handler(GeminiServiceUnavailableError)
async def handle_gemini_unavailable(request: Request, exc: GeminiServiceUnavailableError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "AI service busy, try again. The service is currently experiencing high demand."},
    )


@app.exception_handler(RateLimitError)
async def handle_rate_limit(request: Request, exc: RateLimitError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": "AI service busy, try again. Quota limit reached; please retry shortly."},
    )


@app.exception_handler(Exception)
async def handle_general_exception(request: Request, exc: Exception):
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"An internal server error occurred: {str(exc)}"},
    )


# -----------------------------------------------------------------------------
# Request & Response Schemas
# -----------------------------------------------------------------------------

class DocumentSummary(BaseModel):
    id: str
    filename: str
    size_bytes: int
    page_count: int
    chunk_count: int
    upload_time: str
    status: str
    vendor: Optional[str] = None
    total: Optional[float] = None
    currency: Optional[str] = None
    has_extraction: bool = False


class UploadResultItem(BaseModel):
    id: str
    filename: str
    status: str
    size_bytes: int
    page_count: int
    chunk_count: int
    extraction: Optional[ExtractedFinancialData] = None
    error: Optional[str] = None


class UploadResponse(BaseModel):
    uploaded: List[UploadResultItem]


class ChatMessage(BaseModel):
    role: str = Field(description="'user' or 'assistant'")
    content: str = Field(description="Message text")


class ChatRequest(BaseModel):
    question: str = Field(description="User financial question")
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval to",
    )
    history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Recent conversation turns",
    )


class SourcePassage(BaseModel):
    filename: str
    page: int
    passage: str
    relevance_score: float


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourcePassage]
    evidence_status: str
    is_grounded: bool
    citations_valid: bool
    has_unconfirmed_claims: bool
    validation_notes: List[str]


# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health_check():
    """Returns application health and configuration check without exposing secrets."""
    settings = get_settings()
    vector_store = get_vector_store()
    tesseract_available = settings.resolve_tesseract_path() is not None

    return {
        "status": "healthy",
        "gemini_model": settings.gemini_model,
        "fallback_models": settings.gemini_fallback_models,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "retrieval_relevance_threshold": settings.retrieval_relevance_threshold,
        "vector_store_chunks": vector_store.count(),
        "ocr_available": tesseract_available,
        "has_api_key": bool(settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here"),
    }


@app.post("/documents/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_documents(files: List[UploadFile] = File(...)):
    """Uploads one or more financial documents (PDF or image).

    Validates files, parses text via native PDF reader or OCR, chunks text,
    indexes into Chroma vector store, and extracts structured financial data.
    """
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No files were provided.")

    settings = get_settings()
    doc_store = get_document_store()
    vector_store = get_vector_store()
    chunker = ChunkingEngine(chunk_size=450, chunk_overlap=80)

    results: List[UploadResultItem] = []

    for file_obj in files:
        filename = file_obj.filename or "uploaded_file"
        try:
            content = await file_obj.read()
            if not content:
                raise CorruptDocumentError(f"Uploaded file '{filename}' is empty (0 bytes).")

            # 1. Validation (extension, size, integrity, duplicate)
            doc_info = load_and_validate_file(filename=filename, file_bytes=content, check_duplicates=True)
            doc_id = doc_info.file_hash[:16]

            # 2. Save physical file to disk
            save_path = settings.upload_directory / f"{doc_id}_{filename}"
            save_path.write_bytes(content)

            # 3. Text Extraction
            pages_text: List[tuple[int, str]] = []
            full_text_list: List[str] = []

            if doc_info.is_pdf:
                pdf_res = extract_text_from_pdf(content, filename=filename)
                for p in pdf_res.pages:
                    pages_text.append((p.page_number, p.text))
                    full_text_list.append(p.text)
            elif doc_info.is_image:
                ocr_res = extract_text_from_image(content)
                pages_text.append((1, ocr_res.text))
                full_text_list.append(ocr_res.text)

            combined_text = "\n\n".join(full_text_list).strip()

            # 4. Chunking and Vector Indexing
            chunks = chunker.chunk_document_pages(
                pages_text=pages_text,
                doc_id=doc_id,
                filename=filename,
            )
            vector_store.add_chunks(chunks)

            # 5. Financial Data Extraction (LLM)
            extraction_data: Optional[ExtractedFinancialData] = None
            extraction_error: Optional[str] = None

            if combined_text:
                try:
                    extraction_data = extract_financial_data(
                        document_text=combined_text,
                        filename=filename,
                    )
                except (GeminiServiceUnavailableError, RateLimitError) as llm_busy_err:
                    logger.warning("Gemini unavailable during extraction of '%s': %s", filename, llm_busy_err)
                    extraction_error = "AI service busy for extraction; document indexed for search."
                except Exception as extract_err:
                    logger.error("Extraction failed for '%s': %s", filename, extract_err)
                    extraction_error = f"Extraction failed: {extract_err}"

            # 6. Save record
            record = DocumentRecord(
                id=doc_id,
                filename=filename,
                size_bytes=doc_info.size_bytes,
                file_hash=doc_info.file_hash,
                page_count=len(pages_text),
                chunk_count=len(chunks),
                upload_time=datetime.now(timezone.utc).isoformat(),
                status="processed" if not extraction_error else "processed_without_extraction",
                extraction=extraction_data,
                error_message=extraction_error,
            )
            doc_store.add_document(record)

            results.append(
                UploadResultItem(
                    id=doc_id,
                    filename=filename,
                    status=record.status,
                    size_bytes=doc_info.size_bytes,
                    page_count=record.page_count,
                    chunk_count=record.chunk_count,
                    extraction=extraction_data,
                    error=extraction_error,
                )
            )

        except (InvalidFileTypeError, FileSizeExceededError, CorruptDocumentError, DuplicateDocumentError) as val_err:
            # Re-raise so the global exception handler returns clear 400
            raise val_err
        except Exception as e:
            logger.error("Failed processing file '%s': %s", filename, e)
            results.append(
                UploadResultItem(
                    id="error",
                    filename=filename,
                    status="error",
                    size_bytes=len(content) if "content" in locals() else 0,
                    page_count=0,
                    chunk_count=0,
                    extraction=None,
                    error=str(e),
                )
            )

    return UploadResponse(uploaded=results)


@app.get("/documents", response_model=List[DocumentSummary], tags=["Documents"])
async def list_documents():
    """Lists all uploaded documents with summary stats and extraction status."""
    doc_store = get_document_store()
    records = doc_store.list_documents()

    summaries = []
    for r in records:
        vendor = r.extraction.vendor if r.extraction else None
        total = r.extraction.total if r.extraction else None
        currency = r.extraction.currency if r.extraction else None

        summaries.append(
            DocumentSummary(
                id=r.id,
                filename=r.filename,
                size_bytes=r.size_bytes,
                page_count=r.page_count,
                chunk_count=r.chunk_count,
                upload_time=r.upload_time,
                status=r.status,
                vendor=vendor,
                total=total,
                currency=currency,
                has_extraction=r.extraction is not None,
            )
        )
    return summaries


@app.get("/documents/{document_id}/extraction", response_model=Optional[ExtractedFinancialData], tags=["Documents"])
async def get_document_extraction(document_id: str):
    """Retrieves structured financial extraction for a specific document."""
    doc_store = get_document_store()
    record = doc_store.get_document(document_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found.",
        )
    if not record.extraction:
        # Return null or empty structure
        return None
    return record.extraction


@app.delete("/documents/{document_id}", tags=["Documents"])
async def delete_document(document_id: str):
    """Deletes a document from the metadata store, vector database, and file storage."""
    doc_store = get_document_store()
    record = doc_store.get_document(document_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found.",
        )

    # 1. Delete from vector store
    vector_store = get_vector_store()
    vector_store.delete_by_doc_id(document_id)
    vector_store.delete_by_filename(record.filename)

    # 2. Delete physical file from disk
    settings = get_settings()
    file_path = settings.upload_directory / f"{document_id}_{record.filename}"
    if file_path.exists():
        try:
            file_path.unlink()
        except Exception as e:
            logger.warning("Could not delete physical file '%s': %s", file_path, e)

    # 3. Unregister hash from known duplicate tracker
    unregister_hash(record.file_hash)

    # 4. Remove from doc store
    doc_store.delete_document(document_id)

    return {
        "status": "deleted",
        "id": document_id,
        "filename": record.filename,
    }


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """Answers financial questions using grounded RAG pipeline.

    Enforces evidence grounding, cites document filename and page numbers,
    and returns audit report of answer validation.
    """
    clean_question = request.question.strip()
    if not clean_question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    rag = get_rag_pipeline()

    # Convert conversation history
    conv_history: Optional[List[Dict[str, str]]] = None
    if request.history:
        conv_history = [{"role": h.role, "content": h.content} for h in request.history]

    # Execute RAG pipeline
    rag_response = rag.answer_question(
        question=clean_question,
        doc_ids=request.document_ids if request.document_ids else None,
        conversation_history=conv_history,
        top_k=5,
    )

    sources = [
        SourcePassage(
            filename=p.filename,
            page=p.page_number,
            passage=p.passage,
            relevance_score=p.relevance_score,
        )
        for p in rag_response.sources
    ]

    return ChatResponse(
        answer=rag_response.answer,
        sources=sources,
        evidence_status=rag_response.evidence_quality,
        is_grounded=rag_response.validation.is_grounded,
        citations_valid=rag_response.validation.citations_valid,
        has_unconfirmed_claims=rag_response.validation.has_unconfirmed_claims,
        validation_notes=rag_response.validation.validation_notes,
    )


@app.post("/chat/clear", tags=["Chat"])
async def clear_chat():
    """Resets the conversation session."""
    return {
        "status": "cleared",
        "message": "Chat conversation cleared successfully.",
    }

