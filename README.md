# Multimodal AI Financial Document Assistant

A local, multimodal AI document assistant engineered to ingest, extract, analyze, and query complex financial records (PDF invoices, receipts, tax statements, scanned forms, and images) with **strict evidence grounding** and **page-level citations**.

> [!NOTE]
> This is a local desktop developer prototype engineered for demonstration and evaluation. It is not currently deployed to the cloud nor intended as a hardened production SaaS application.

---

## 🛠️ Stack Overview

| Layer | Technologies |
|---|---|
| **Backend** | Python 3.11, FastAPI, Uvicorn, Pydantic v2 |
| **Document Ingestion** | PyMuPDF (`pymupdf`) for digital text streams |
| **OCR Engine** | Tesseract OCR (`pytesseract` + `Pillow`) with contrast optimization |
| **Chunking Engine** | Custom hierarchical semantic chunker (450 char target, 80 char overlap) |
| **Embedding Engine** | Local CPU sentence-transformers (`all-MiniLM-L6-v2`) via HuggingFace |
| **Vector Store** | ChromaDB with Cosine Distance (`hnsw:space = "cosine"`) |
| **LLM & Reasoning** | Google Gemini API (`gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.6-flash`) |
| **Validation Layer** | Multi-pass grounding and citation verification engine |
| **Frontend UI** | React 18, Vite, Tailwind CSS, Lucide Icons |
| **Testing & Evaluation** | pytest, pytest-asyncio, automated 6-metric evaluation framework |

---

## 📋 Prerequisites on Windows

1. **Python 3.11+**:
   Verify in PowerShell:
   ```powershell
   python --version
   ```

2. **Node.js (v20+) & npm**:
   Verify in PowerShell:
   ```powershell
   node --version
   npm --version
   ```

3. **Tesseract OCR (Windows 64-bit)**:
   - Download and install the official Windows 64-bit installer from UB-Mannheim:
     [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
   - Standard installation directory: `C:\Program Files\Tesseract-OCR\tesseract.exe`
   - The application automatically detects this default location. If installed elsewhere, specify the path in `.env` using `TESSERACT_CMD`.

---

## 🚀 Installation & Setup

### 1. Backend Setup
From the project root:
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install backend dependencies
pip install -r backend/requirements.txt
```

### 2. Frontend Setup
From the project root:
```powershell
cd frontend
npm install
cd ..
```

### 3. Environment Configuration (`.env`)
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```

Open `.env` in your editor and configure your variables:
```env
# Gemini API Key (Get yours free from https://aistudio.google.com/)
GEMINI_API_KEY=your_gemini_api_key_here

# Gemini Model Selection (Configurable; models evolve frequently)
GEMINI_MODEL=gemini-3.5-flash
GEMINI_FALLBACK_MODELS=gemini-3.5-flash-lite,gemini-3.6-flash,gemini-flash-lite-latest

# Storage Paths
CHROMA_PERSIST_DIRECTORY=./data/chroma_db
UPLOAD_DIRECTORY=./data/uploads
MAX_UPLOAD_SIZE_MB=10

# OCR Executable Path
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe

# Local CPU Embeddings (Zero Gemini dependency for retrieval)
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=all-MiniLM-L6-v2

# Dynamic Retrieval Settings
RETRIEVAL_RELEVANCE_THRESHOLD=0.35
```

> [!IMPORTANT]
> **Gemini Free-Tier Quota & Availability Caveats**:
> - Free-tier keys from Google AI Studio face aggressive rate limiting (15 requests per minute) and frequent temporary unavailability (`503 Service Unavailable` / High Demand).
> - The application implements a resilient client wrapper with automatic exponential backoff (2s, 5s) and automatic model fallback across `GEMINI_FALLBACK_MODELS`.
> - If Google changes model availability, you can update `GEMINI_MODEL` and `GEMINI_FALLBACK_MODELS` in `.env` without modifying application code.

---

## 🖥️ Running the Application

### 1. Start the FastAPI Backend
```powershell
.\.venv\Scripts\uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
API Documentation will be available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
Health check endpoint: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health).

### 2. Start the React Frontend
In a separate terminal:
```powershell
cd frontend
npm run dev
```
Open your browser to [http://127.0.0.1:5173](http://127.0.0.1:5173).

---

## 🧪 Testing

The test suite covers unit logic, full scenario handling, isolated API endpoints, and anti-fabrication constraints. All tests execute inside temporary sandboxes and never touch persistent `data/` directories.

```powershell
# Run the complete test suite (68 tests)
.\.venv\Scripts\python.exe -m pytest backend/tests/ -v

# Run Phase 3 end-to-end integration verification in isolated temp storage
.\.venv\Scripts\python.exe backend/verify_phase3.py
```

### Covered Test Scenarios (10 Scenarios)
1. **Text PDF**: Native text extraction without invoking OCR.
2. **Scanned PDF**: Selective OCR triggered only on non-text pages.
3. **Receipt Image**: High-contrast preprocessing and OCR on PNG/JPG.
4. **Missing Tax**: Zero fabrication; invoices without tax yield `tax = null`.
5. **Answer Present**: High-confidence retrieval with page-level citations.
6. **Answer Absent**: Refusal to hallucinate when information is not in the text.
7. **Non-Uploaded Document**: Clean refusal with explanation.
8. **Contradictory Documents**: Detection and citation of conflicting records.
9. **Invalid Inputs**: Strict HTTP 400 rejection of corrupt, empty, or unsupported files.
10. **API Resilience**: Mocked 503/429 handling with clear service-busy error responses.

---

## 📊 Live Evaluation Results

The evaluation harness (`evaluation/evaluate.py`) tests the system end-to-end against 21 curated ground-truth questions and 4 sample financial documents (text invoice, scanned expense receipt, supermarket receipt, and tax-exempt consulting invoice).

### Evaluation Metrics (Live Gemini Run)

| Metric | Score | Details |
|---|---|---|
| **Field Extraction Accuracy** | **100.0%** | 19 / 19 financial fields correctly parsed |
| **Retrieval Relevance Rate** | **100.0%** | 21 / 21 queries retrieved relevant passages |
| **Answer Correctness Rate** | **100.0%** | 21 / 21 ground-truth facts verified in answers |
| **Source Citation Accuracy** | **100.0%** | 21 / 21 citations verified against retrieved pages |
| **Missing-Evidence Handling** | **100.0%** | Correctly refused to hallucinate absent fields / docs |
| **Total Processing Failures** | **0** | No crashes or unhandled exceptions |
| **Evaluation Execution Time** | **324.6s** | Included exponential backoff retries on rate limits |

> [!NOTE]
> During the live evaluation run, the primary `gemini-3.5-flash` model encountered rate limiting (`429 Too Many Requests`). The resilient client wrapper automatically retried with exponential backoff and fell back to `gemini-3.5-flash-lite`, completing all 21 questions without data corruption or failure.

To rerun the evaluation suite:
```powershell
.\.venv\Scripts\python.exe evaluation/evaluate.py
```
Detailed per-question results are recorded in `evaluation/evaluation_results.json`.

---

## ⚠️ Known Limitations

1. **Free-Tier API Rate Limits**: Free Google AI Studio API keys have strict requests-per-minute limits. Rapid back-to-back uploads or queries can trigger 429 errors.
2. **Local Desktop Architecture**: The application is designed to run locally on a single machine. It does not include multi-tenant user authentication, session persistence across restarts, or encrypted at-rest storage.
3. **Local Vector Database Scale**: ChromaDB operates embedded in SQLite/HNSW. While ideal for desktop use with hundreds of documents, it does not support distributed clustering for enterprise-scale corpora.
4. **OCR Resolution Sensitivity**: Tesseract performance depends heavily on scan clarity, DPI, and lighting. Heavily crumpled or low-resolution receipts may experience character recognition drops.
5. **Complex Table Layouts**: Line items spanning complex merged cells or non-standard multi-column tables are extracted as text blocks; spatial column association is approximate.

---

## 🔮 Future Improvements

- **User Authentication & RBAC**: JWT-based session auth and multi-tenant document isolation.
- **Enterprise Vector Storage**: Migration option to pgvector, Pinecone, or Qdrant for distributed multi-node indexing.
- **Streaming Responses**: Server-Sent Events (SSE) for real-time progressive response rendering in the React UI.
- **Layout-Aware Vision Models**: Direct multimodal vision processing for complex tables and diagrams.
- **Multi-Language OCR**: Automated language detection with multilingual Tesseract dictionaries.
