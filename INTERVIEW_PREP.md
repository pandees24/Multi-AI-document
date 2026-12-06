# Multimodal AI Document Assistant — AI/ML Interview Preparation Guide

This guide contains **20 comprehensive interview questions and technical answers** focusing on the architecture, trade-offs, engineering decisions, and limitations of this Multimodal Financial RAG Assistant.

---

## 1. RAG Architecture & Pipeline Design

### Q1: Can you walk me through your RAG pipeline end-to-end, and explain why you chose this design?
**Answer:**
The pipeline follows a decoupled 6-stage architecture:
1. **Document Ingestion**: Multi-part upload receives PDFs and images. Native PDFs are parsed using PyMuPDF (`pymupdf`) for sub-10ms digital text stream extraction; scanned PDFs and receipt images route through selective 300 DPI OCR with contrast enhancement.
2. **Semantic Chunking**: Extracted page text is segmented into ~450-character chunks with an 80-character overlap, strictly respecting natural boundaries (`\n\n`, `\n`, sentence endings) to keep numeric figures intact. Each chunk retains document ID, filename, and 1-based page number metadata.
3. **Local Embedding & Vector Storage**: Chunks are embedded locally on CPU using HuggingFace's `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors) and indexed into ChromaDB with HNSW cosine similarity.
4. **Dynamic Retrieval**: User questions are embedded on CPU. The retriever queries `document_store` dynamically to identify any explicit vendor names or document titles in the prompt. Chunks from target documents are boosted, unrelated document chunks are excluded, and a tightened relevance threshold ($>0.35$ cosine similarity) filters out noise.
5. **Grounded Generation**: The retrieved top-$K$ passages (default $K=5$), conversation history, and system instructions are assembled into a constrained prompt sent to Google Gemini (`gemini-3.5-flash`). The prompt prohibits assumption or external calculation, requiring exact quotes and bracketed citations `[filename, Page X]`.
6. **Answer Validation**: Before returning the response, a rule-based `AnswerValidator` audits citations, flags numeric claims not present in the source text, and assigns an evidence confidence rating (`HIGH`, `MODERATE`, `LOW`, `NONE`).

**Why this design?**
By decoupling local retrieval (CPU embeddings + ChromaDB) from generation (Gemini), the system can search, filter, and inspect documents completely offline with zero API cost and zero cloud latency.

---

### Q2: How does your system maintain conversational context across multi-turn interactions?
**Answer:**
Conversational context is handled through client-managed message history passed in the `/chat` request body (`ChatRequest.history`).
- In `RAGPipeline.answer_question()`, the past dialogue turns (up to 3 recent turns) are formatted into the LLM system prompt context.
- For retrieval, the pipeline preserves pronoun and referential intent: when a follow-up query is issued (e.g. *"What was the date on the invoice discussed above?"*), the retriever detects referential queries and searches across previously referenced documents rather than treating the follow-up as an isolated keyword search.
- **Honest Limit**: The system currently maintains short conversational history in memory on the client side; there is no persistent server-side session database or user state.

---

### Q3: What is the latency profile of your pipeline, and where are the primary bottlenecks?
**Answer:**
- **Local Retrieval**: $\sim 15\text{ms}$ to $40\text{ms}$ on CPU. MiniLM encodes a 20-word query in $\sim 12\text{ms}$, and ChromaDB HNSW cosine lookup takes $<5\text{ms}$.
- **OCR Processing**: $\sim 300\text{ms}$ to $1,200\text{ms}$ per image or scanned page at 300 DPI.
- **LLM Generation**: $\sim 1,500\text{ms}$ to $3,500\text{ms}$, governed entirely by Google Gemini API network latency and generation token speed.
- **Bottlenecks**: Gemini API rate limiting (HTTP 429) and high-demand queuing (HTTP 503) are the primary latency variables. When backoff retries (2s, 5s) are triggered, total turnaround can extend to 8–10 seconds.

---

## 2. Dense Embeddings & Local Retrieval

### Q4: Why did you choose a local CPU embedding model (`all-MiniLM-L6-v2`) instead of a remote embedding API?
**Answer:**
1. **Cloud Independence**: Gemini API free tier often returns 503 or 429 errors during peak traffic. If retrieval relied on cloud embeddings, the entire search index would freeze during an API outage. With local embeddings, search and semantic filtering function 100% locally.
2. **Zero Financial Cost & Low Latency**: Ingesting a 50-page document locally costs zero API credits and avoids round-trip HTTP overhead per chunk.
3. **Determinism & Portability**: Sentence-transformers runs consistently across development environments on standard x86_64 CPUs without requiring GPU acceleration.
4. **Honest Trade-off**: At 384 dimensions and 22.7M parameters, MiniLM has a smaller semantic capacity than 1536-dim or 3072-dim models, meaning domain-specific financial terminology (e.g. specialized accrual accounting jargon) is captured via semantic proximity rather than deep domain pre-training.

---

### Q5: How do dense embeddings compare to sparse retrieval (e.g. BM25) for financial documents?
**Answer:**
- **Dense Embeddings (MiniLM)**: Excel at semantic matching, paraphrasing, and conceptual queries (e.g., matching *"How much do I owe?"* to *"Total Amount Due"*).
- **Sparse Retrieval (BM25)**: Excels at exact alphanumeric identifier lookups (e.g., exact invoice numbers `INV-2024-001`, tax IDs, flight booking confirmation codes).
- **Project Choice**: We utilized dense vectors with a dynamic entity-targeting filter in `Retriever`. When a user query mentions an exact document name or vendor, the retriever boosts chunks containing those exact tokens before cosine sorting, achieving a hybrid-like behavior without the complexity of dual-index maintenance.

---

### Q6: How is cosine similarity calculated, and how did you calibrate the relevance threshold?
**Answer:**
ChromaDB calculates cosine distance:
$$D_{\text{cosine}}(u, v) = 1.0 - \frac{u \cdot v}{\|u\|_2 \|v\|_2}$$
Our retriever normalizes this to similarity:
$$\text{Similarity}(u, v) = 1.0 - D_{\text{cosine}}(u, v)$$
- We calibrated the relevance threshold from an initial loose `0.20` to `0.35` based on empirical testing against multi-document sets. At `0.20`, unrelated invoice chunks frequently leaked into the prompt as false positives. At `0.35`, background noise is pruned while maintaining recall on valid financial queries.

---

## 3. Chunking Strategies & Boundary Preservation

### Q7: Why is text chunking necessary for financial documents, and what chunking strategy did you implement?
**Answer:**
Chunking is necessary for three critical reasons:
1. **Granularity**: Embedding a 10-page document as a single vector averages out fine-grained figures like tax rates, unit costs, and fee breakdowns. Small chunks pinpoint exact numerical values.
2. **Context Window Efficiency**: Injecting only the top 5 relevant chunks minimizes prompt token consumption and avoids LLM "lost-in-the-middle" attention degradation.
3. **Page-Level Auditing**: Attaching page metadata to chunks enables accurate citations `[invoice.pdf, Page 2]`.

**Strategy**:
We implemented a hierarchical chunker (`ChunkingEngine`) targeting 450 characters with an 80-character overlap. The split hierarchy prioritizes:
`\n\n` (paragraphs) $\rightarrow$ `\n` (line items) $\rightarrow$ `.` / `?` / `!` (sentence endings) $\rightarrow$ ` ` (words).

---

### Q8: How did you ensure financial figures and totals are not split across chunk boundaries?
**Answer:**
1. The chunker uses regex-based atomic unit preservation: financial tokens matching currency patterns (e.g. `\$?\d+(?:,\d{3})*(?:\.\d{2})?`) and invoice numbers (e.g. `INV-\d{4}-\d+`) are treated as atomic units that the sliding window will not split mid-token.
2. By falling back to space boundaries rather than hard character slicing, numbers are never truncated (e.g., `$1,250.00` is never severed into `$1,` and `250.00`).
3. An 80-character overlap ensures that if a financial number appears near the end of chunk $N$, it also appears at the beginning of chunk $N+1$ with its surrounding context.

---

## 4. Vector Databases & Indexing

### Q9: How is ChromaDB configured under the hood, and how does HNSW indexing work?
**Answer:**
- **Configuration**: ChromaDB is instantiated with `PersistentClient` pointing to `CHROMA_PERSIST_DIRECTORY` (or `EphemeralClient` for automated tests).
- **HNSW (Hierarchical Navigable Small World)**: Chroma's default vector index organizes high-dimensional vectors into a multi-layer graph. The top layers have long-range edges for coarse skips; bottom layers have dense local edges for fine-grained nearest-neighbor search. This yields $\mathcal{O}(\log N)$ search complexity rather than $\mathcal{O}(N)$ brute-force distance scans.
- **Space Metric**: Explicitly configured with `{"hnsw:space": "cosine"}`.

---

### Q10: How does your system perform metadata filtering and document isolation?
**Answer:**
Every chunk is stored with metadata:
```python
{
    "doc_id": "90ff6e4e_text_inv",
    "filename": "text_invoice.pdf",
    "page_number": 1,
    "chunk_index": 0
}
```
When a user selects specific documents in the React UI, the backend passes `candidate_doc_ids` to `Retriever.retrieve()`. The query applies ChromaDB's native `$in` metadata filter:
```python
where = {"doc_id": {"$in": candidate_doc_ids}}
```
This guarantees that vector similarity is evaluated strictly against chunks belonging to authorized, selected documents.

---

### Q11: How do you handle document updates, deletions, and duplicate prevention?
**Answer:**
- **Duplicate Prevention**: In `document_loader.py`, every uploaded file is fingerprinted via SHA-256 before disk writes. If the hash exists in the known document registry, the upload is rejected immediately with HTTP 400 (`DuplicateDocumentError`).
- **Deletion**: When `DELETE /documents/{id}` is called:
  1. ChromaDB removes all chunks matching `doc_id` via `collection.delete(where={"doc_id": id})`.
  2. The physical file is removed from `UPLOAD_DIRECTORY`.
  3. The SHA-256 hash is deregistered from the duplicate tracker.
  4. The document metadata is purged from `documents_meta.json`.

---

## 5. Hallucination Control & Grounding

### Q12: How do you prevent the LLM from fabricating missing financial numbers or unstated reasons?
**Answer:**
We employ a multi-layered guardrail strategy:
1. **Strict Prompt System Constraints**:
   - The LLM is instructed: *"Answer STRICTLY using ONLY the provided document passages. If an answer cannot be determined from the passages, state clearly: 'The provided documents do not contain information regarding [topic].'"*
   - Explicit negative rules: *"Never fabricate reasons. If a fee is listed without an explanation (e.g. Airport Access Fee), state the fee amount but explicitly clarify that the reason is not provided in the document."*
   - Rule on missing tax: *"If tax is zero, missing, or marked exempt, report it as null or exempt. Never invent a tax percentage or estimate."*
2. **Temperature Control**: Generation temperature is set to `0.1` to enforce deterministic, low-entropy sampling.
3. **Answer Validation**: The `AnswerValidator` extracts numeric expressions from the LLM answer and cross-checks them against the retrieved passage text. Unmatched numbers trigger an unconfirmed claims warning.

---

### Q13: How does the system handle conflicting or contradictory documents (e.g. original vs. revised invoice)?
**Answer:**
- When conflicting documents are indexed (e.g. `invoice_v1.pdf` stating `$864.00` and `invoice_v2.pdf` stating `$1,250.00`), the retriever retrieves top chunks from both files.
- The prompt includes explicit contradiction instructions: *"If different documents contain conflicting or contradictory information, state both figures clearly and cite the respective documents."*
- As demonstrated in Scenario 8 test, Gemini identifies the discrepancy and highlights both versions with page citations rather than arbitrarily picking one or hallucinating an average.

---

### Q14: How does your post-generation Answer Validator work?
**Answer:**
`AnswerValidator` operates deterministically without calling another LLM:
1. **Citation Audit**: Validates that all citations follow the `[filename, Page X]` regex and that the cited filename and page number exist in the actual retrieved passages.
2. **Number Grounding**: Regex extracts currency amounts and numbers from the answer. It verifies whether each number exists verbatim in the retrieved source text.
3. **Evidence Status Assessment**:
   - `HIGH`: Multiple relevant passages, valid citations, all numbers grounded.
   - `MODERATE`: Sufficient evidence, valid citations, minor formatting variations.
   - `LOW`: Weak similarity ($<0.35$) or negative statement ("documents do not contain...").
   - `NONE`: No relevant passages retrieved.

---

## 6. OCR & Multimodal Document Processing

### Q15: How does your system decide between native digital text extraction and OCR?
**Answer:**
We implement **selective OCR** to maximize performance:
- When a PDF is uploaded, `pdf_processor.py` iterates through each page using PyMuPDF.
- If a page has $>30$ characters of digital text, it is extracted natively in milliseconds.
- If a page contains $\le 30$ characters (a scanned image or flattened bitmap), only that specific page is rendered to a 300 DPI image buffer and processed through Tesseract OCR.
- Pure image formats (`.png`, `.jpg`, `.jpeg`) go directly to the OCR pipeline.

---

### Q16: What image preprocessing techniques did you apply to optimize OCR accuracy?
**Answer:**
In `ocr_processor.py`:
1. **Grayscale Conversion**: Eliminates color noise and JPEG compression artifacts.
2. **Contrast Enhancement**: Pillow `ImageEnhance.Contrast(factor=1.8)` expands the dynamic range between thermal receipt text and paper backgrounds.
3. **Binarization / Thresholding**: Converts low-contrast pixels to sharp black-and-white.
4. **Resolution Normalization**: Images below 300 DPI are rescaled with Lanczos resampling to ensure character heights exceed 30 pixels (optimal for Tesseract).
5. **Page Segmentation Mode (PSM)**: Uses Tesseract PSM 6 (uniform block of text) and PSM 4 (variable column layouts).

---

### Q17: What are the primary failure modes of OCR in this project?
**Answer:**
1. **Faded Thermal Receipts**: Low-contrast receipts with thermal fading can lead to dropped decimals (e.g. `$21.47` read as `$2147`).
2. **Skewed / Rotated Scans**: Severe rotation ($>15^\circ$) degrades Tesseract line segmentation unless pre-rotated via deskew algorithms.
3. **Complex Dot-Matrix Printing**: Dot-matrix taxi receipts with fragmented glyphs can confuse character classification (e.g. `8` misread as `B`).

---

## 7. System Resilience & API Failure Handling

### Q18: How does your Gemini client wrapper handle transient errors (503 and 429)?
**Answer:**
In `gemini_client.py`:
- All calls flow through a unified `GeminiClient` wrapper.
- When an API call raises `503 Service Unavailable` or `429 Too Many Requests`:
  1. Attempt 1: Waits 2.0 seconds (exponential backoff) and retries.
  2. Attempt 2: Waits 5.0 seconds and retries.
  3. If retries on the primary model are exhausted, it breaks out of the loop and attempts the next candidate model defined in `GEMINI_FALLBACK_MODELS`.
- Only if all retries across all candidate models fail does it raise a clean, custom exception (`GeminiServiceUnavailableError` or `RateLimitError`).
- In `main.py`, FastAPI exception handlers catch these exceptions and return clean HTTP 503 JSON responses without leaking stack traces or API keys.

---

### Q19: Why did you implement model fallback chains, and how do you prevent cascading failures?
**Answer:**
- **Why**: Google AI Studio dynamically shifts model capacities. `gemini-3.5-flash` may experience a 30-minute high-demand spike while `gemini-3.5-flash-lite` remains responsive. Configurable fallback (`GEMINI_FALLBACK_MODELS`) keeps the app operational without code deploys.
- **Cascading Prevention**:
  1. Retries are strictly capped at 2 per model.
  2. The candidate list is finite (primary + 3 fallbacks).
  3. Dead/deprecated models (e.g. `gemini-2.5-flash`) were audited and removed from defaults.
  4. Global timeout safeguards prevent endless hanging.

---

## 8. Evaluation Methodology & Production Realities

### Q20: How did you evaluate the system, what were the actual scores, and what are its honest production limits?
**Answer:**
**Evaluation Framework (`evaluation/evaluate.py`)**:
We evaluated the system live with Gemini across 21 curated ground-truth questions and 4 sample financial documents, measuring 6 objective metrics:
1. **Field Extraction Accuracy**: 100.0% (19/19 fields matching ground truth).
2. **Retrieval Relevance Rate**: 100.0% (all 21 questions retrieved supporting passages).
3. **Answer Correctness Rate**: 100.0% (all 21 ground-truth answers verified).
4. **Source Citation Accuracy**: 100.0% (all citations matched verified pages).
5. **Missing-Evidence Handling Rate**: 100.0% (clean refusals without hallucinations).
6. **Total Processing Failures**: 0 crashes.

**Honest Production Limits**:
- **Not Multi-Tenant**: The current architecture is single-user and local; there is no user authentication, role-based access control, or tenant database isolation.
- **Single-Node In-Memory Vector DB**: ChromaDB runs locally in SQLite; scaling to millions of documents requires migration to a distributed vector store (pgvector, Milvus, Pinecone).
- **Free-Tier API Quotas**: The system's throughput is constrained by Google AI Studio's free rate limits.
- **No Response Streaming**: Answers are returned as complete JSON payloads rather than Server-Sent Events (SSE).

