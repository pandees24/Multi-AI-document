# Multimodal AI Financial Document Assistant — System Architecture

This document details the architectural design, pipeline stages, technological choices, and error-handling strategies of the Multimodal AI Financial Document Assistant.

---

## 1. High-Level Data Flow

```
[ User UI (React + Vite) ]
          │
          │ 1. Multipart File Upload (.pdf, .png, .jpg)
          ▼
[ FastAPI Backend (/documents/upload) ]
          │
          │ 2. Integrity & Format Validation (Pydantic, PyMuPDF, Pillow)
          ▼
┌───────────────────────────────────────────────┐
│        Stage 1: Document Text Ingestion       │
│  - Native Digital PDF: PyMuPDF stream extract │
│  - Scanned PDF/Image: 300 DPI Render + OCR   │
└───────────────────────┬───────────────────────┘
                        │
                        │ 3. Full Text Stream & Page-Indexed Texts
                        ▼
┌───────────────────────────────────────────────┐
│        Stage 2: Chunking & Local Embeddings   │
│  - Semantic Chunker (400-char, 80 overlap)   │
│  - Local CPU Embeddings (all-MiniLM-L6-v2)    │
└───────────────────────┬───────────────────────┘
                        │
                        │ 4. Dense Vectors & Provenance Metadatas
                        ▼
┌───────────────────────────────────────────────┐
│          Stage 3: Vector Indexing             │
│  - ChromaDB Persistent / Ephemeral Store      │
│  - Cosine Distance Metric (HNSW)              │
│  - DocStore Metadata Registration             │
└───────────────────────┬───────────────────────┘
                        │
                        │ 5. User Question via /chat
                        ▼
┌───────────────────────────────────────────────┐
│         Stage 4: Dynamic Retrieval            │
│  - Query Embedding on Local CPU (MiniLM)      │
│  - Cosine Similarity & Threshold (>0.35)      │
│  - Dynamic Vendor/Doc Targeting (DocStore)    │
│  - Unrelated Document Pruning                 │
└───────────────────────┬───────────────────────┘
                        │
                        │ 6. Top-K Grounded Passages + Evidence Quality
                        ▼
┌───────────────────────────────────────────────┐
│      Stage 5: Grounded Prompt & Gemini LLM    │
│  - Anti-Fabrication Boundary Constraints      │
│  - Resilient Wrapper (2s, 5s Exponential)     │
│  - Fallback Models on 503 / 429               │
│  - Zero Invention of Reasons or Missing Tax   │
└───────────────────────┬───────────────────────┘
                        │
                        │ 7. Raw Answer Text
                        ▼
┌───────────────────────────────────────────────┐
│       Stage 6: Answer Validation Audit        │
│  - Citation Provenance Audit [file, page]     │
│  - Anti-Hallucination & Number Verification   │
│  - Unconfirmed Claims Flagging                │
└───────────────────────┬───────────────────────┘
                        │
                        │ 8. JSON Response (Answer, Sources, Evidence Status)
                        ▼
[ React Frontend UI (Chat Timeline, Evidence Cards, Extraction Panel) ]
```

---

## 2. Pipeline Stages in Detail

### Stage 1: Document Processing & Selective OCR
- **Native PDF Parsing**: Digital PDFs with selectable text are extracted page-by-page using PyMuPDF (`fitz`). This is fast (sub-10ms per page) and preserves exact numeric characters.
- **Selective OCR Fallback**: If a PDF page contains zero or near-zero native text (e.g. scanned expense slips or photo bitmaps), the system renders the page at 300 DPI into high-contrast image buffers and executes Tesseract OCR only on that specific page. Pure image files (`.png`, `.jpg`, `.jpeg`) go directly to OCR with contrast optimization.

### Stage 2: Semantic Chunking Engine
- **Why Chunking is Necessary**:
  1. *Retrieval Granularity*: Embedding entire multi-page documents dilutes specific line-item numbers across thousands of words. Small chunks pin down exact financial values.
  2. *Lost in the Middle Mitigation*: LLMs suffer recall degradation when relevant facts are buried in massive prompt context windows.
  3. *Verifiable Citations*: Attaching 1-based page numbers and document IDs to each chunk guarantees audit-traceable citations `[filename, Page X]`.
- **Boundary Preservation**: The chunker respects a hierarchy of natural split points: `\n\n` (paragraphs) -> `\n` (table line items) -> sentence ends -> word spaces. Financial figures (like `$1,200.00`) are never split across chunks.

### Stage 3: Local Dense Embeddings & ChromaDB
- **Local CPU Embeddings (`all-MiniLM-L6-v2`)**: Retrieval embedding runs 100% locally on CPU via Sentence-Transformers / ONNX. This eliminates cloud latency, cuts cloud API costs to zero for search, and ensures retrieval remains functional even during total Gemini API downtime.
- **ChromaDB**: Persisted in SQLite/Parquet or in-memory (`EphemeralClient`). Configured with cosine similarity (`hnsw:space = "cosine"`). Distances are mapped to a normalized `[0.0, 1.0]` similarity scale:
  $$\text{Similarity} = 1.0 - \text{Cosine Distance}$$

### Stage 4: Dynamic Retrieval & Entity Awareness
- **Configurable Thresholding**: A tightened default relevance threshold (`RETRIEVAL_RELEVANCE_THRESHOLD=0.35`) prunes noise.
- **Dynamic Entity Targeting**:
  - The retriever queries `document_store` dynamically to inspect each uploaded document's extracted vendor name and filename.
  - When the user asks a question naming a specific vendor or document (e.g. *"Apex Cloud Solutions invoice"*), chunks matching that document are ranked first, and **passages from unrelated documents are excluded from evidence**.
  - No vendor names are hardcoded in the codebase.

### Stage 5: Grounded Prompt Construction & Resilient LLM Wrapper
- **Grounding Invariants**:
  - The system prompt forbids using outside pre-training knowledge.
  - Missing fields (e.g. tax on exempt consulting invoices) MUST be stated as absent or null.
  - Reasons for charges not explicitly stated (e.g. airport access fees) must NEVER be invented.
- **Resilient Gemini Wrapper**:
  - Intercepts transient HTTP 503 (high demand) and HTTP 429 (rate limits).
  - Performs up to 2 retries per model with exponential backoff (2s, 5s).
  - Automatically transitions across fallback models (`gemini-3.5-flash` -> `gemini-3.5-flash-lite` -> `gemini-3.6-flash` -> `gemini-flash-lite-latest`).
  - Never leaks API keys in logs or exceptions.

### Stage 6: Post-Generation Answer Validation
- An algorithmic auditor inspects the LLM answer before returning it to the user:
  - Cites only documents and page numbers actually present in the evidence.
  - Detects hedge words, unconfirmed guesses, or unsupported numeric inventions.
  - Tags evidence quality as `HIGH`, `MODERATE`, `LOW`, or `INSUFFICIENT`.

---

## 3. Technology Choices & Justification

| Technology | Role | Why Chosen |
|---|---|---|
| **FastAPI** | Backend Framework | Async high-performance REST API, automatic OpenAPI documentation, Pydantic v2 validation, zero bloat. |
| **PyMuPDF (`fitz`)** | PDF Parsing & Rendering | 10x-20x faster than PyPDF2; high-fidelity 300 DPI rasterization for OCR. |
| **Tesseract OCR** | OCR Engine | Proven open-source optical character recognition for receipts and scanned bitmaps without cloud dependencies. |
| **all-MiniLM-L6-v2** | Local Embedding Model | Lightweight 384-dimensional dense vectors running on standard CPU with ~15ms inference latency. |
| **ChromaDB** | Vector Database | Serverless embedded vector store, native cosine HNSW indexing, metadata filtering, easy in-memory test isolation. |
| **Google Gemini API** | Multimodal LLM | State-of-the-art reasoning, structured JSON extraction schemas, high speed with Flash tier models. |
| **React + Vite** | Frontend Interface | Instant HMR development, lightweight bundle (<170 KB gzip), clean responsive CSS without bulky UI framework dependencies. |

---

## 4. Error Handling Strategy

1. **Client / Input Validation**:
   - Unsupported file extensions (.exe, .zip), corrupt images, 0-byte uploads, and blank questions return clean HTTP 400 Bad Request responses with human-readable error descriptions.
2. **AI Service Outages (503 / 429)**:
   - When Gemini experiences high demand or rate limits, the wrapper handles backoff and fallback models. If all models are exhausted, the API returns a clean HTTP 503 JSON: `{"detail": "AI service busy, try again"}`.
   - Stack traces and Python internals are never leaked to clients.
3. **Audit Trail**:
   - All pipeline stages log diagnostic traces to logging streams while strictly masking sensitive API credentials.
