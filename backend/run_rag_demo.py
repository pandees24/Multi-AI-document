"""CLI Demo Script for Phase 2: Ingestion, Local Vector Retrieval, and RAG Pipeline.

Demonstrates:
1. Ingestion and chunking of all documents in sample_documents/.
2. Persistent local storage in ChromaDB using local CPU embeddings.
3. Query retrieval with relevance scores and provenance displayed BEFORE generation.
4. Calling Gemini via the resilient wrapper.
5. Graceful degradation: If Gemini is unavailable (e.g. HTTP 503 high demand),
   prints the full retrieval results and scores, followed by a clear diagnostic message.

Usage:
    python backend/run_rag_demo.py [--question "Your question here"]
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.chunking import ChunkingEngine
from backend.app.document_loader import load_from_path, reset_known_hashes
from backend.app.exceptions import GeminiServiceUnavailableError, LLMError, RateLimitError
from backend.app.ocr_processor import extract_text_from_image
from backend.app.pdf_processor import extract_text_from_pdf
from backend.app.rag_pipeline import RAGPipeline, get_rag_pipeline
from backend.app.retriever import get_retriever
from backend.app.vector_store import get_vector_store


def ingest_sample_documents(sample_dir: Path, vector_store, chunker):
    """Loads, extracts, chunks, and stores all sample documents."""
    reset_known_hashes()
    sample_files = [
        sample_dir / "text_invoice.pdf",
        sample_dir / "scanned_expense.pdf",
        sample_dir / "receipt_image.png",
        sample_dir / "invoice_missing_tax.pdf",
    ]

    print("\n" + "=" * 70)
    print(" STAGE 1: INGESTION & LOCAL VECTOR INDEXING ")
    print("=" * 70)

    total_chunks_stored = 0

    for file_path in sample_files:
        if not file_path.exists():
            print(f"[WARN] File not found: {file_path.name}")
            continue

        doc_info = load_from_path(file_path, check_duplicates=False)
        print(f"\n-> Loading: {doc_info.filename} ({doc_info.size_bytes:,} bytes)")

        pages_data = []

        if doc_info.is_pdf:
            pdf_result = extract_text_from_pdf(doc_info.content, filename=doc_info.filename)
            for page in pdf_result.pages:
                pages_data.append((page.page_number, page.text))
            print(f"   Extracted {len(pages_data)} page(s) via PDF parser / selective OCR.")

        elif doc_info.is_image:
            ocr_result = extract_text_from_image(doc_info.content)
            pages_data.append((1, ocr_result.text))
            print("   Extracted text via Tesseract OCR.")

        # Chunk pages
        chunks = chunker.chunk_document_pages(
            pages_text=pages_data,
            doc_id=doc_info.file_hash[:16],
            filename=doc_info.filename,
        )

        # Store in vector store
        chunk_ids = vector_store.add_chunks(chunks)
        total_chunks_stored += len(chunk_ids)
        print(f"   Indexed {len(chunk_ids)} semantic chunk(s) into local ChromaDB.")

    print(f"\n[DONE] Ingestion complete. Total chunks in vector store: {vector_store.count()}")
    return total_chunks_stored


def run_demo(question: str):
    """Executes the demonstration query."""
    sample_dir = PROJECT_ROOT / "sample_documents"
    vector_store = get_vector_store()
    chunker = ChunkingEngine(chunk_size=400, chunk_overlap=80)
    retriever = get_retriever()
    rag_pipeline = get_rag_pipeline()

    # Step 1: Ingest sample documents into ChromaDB
    ingest_sample_documents(sample_dir, vector_store, chunker)

    print("\n" + "=" * 70)
    print(" STAGE 2: RETRIEVAL (BEFORE GENERATION) ")
    print("=" * 70)
    print(f"QUESTION: '{question}'\n")

    # Step 2: Retrieve chunks and display BEFORE generation
    print("Executing dense similarity search via local CPU embeddings (all-MiniLM-L6-v2)...")
    passages = retriever.retrieve(query=question, top_k=4)

    if not passages:
        print("\n[RESULT] No passages met the relevance threshold.")
    else:
        print(f"\nFound {len(passages)} relevant passage(s):\n")
        for i, p in enumerate(passages, start=1):
            print(f"[{i}] Document: {p.filename} | Page: {p.page_number} | Relevance Score: {p.relevance_score:.4f}")
            print(f"    Passage Preview: \"{p.passage.replace(chr(10), ' ')[:160]}...\"")
            print("-" * 70)

    # Step 3: LLM Answer Generation
    print("\n" + "=" * 70)
    print(" STAGE 3: GROUNDED LLM GENERATION ")
    print("=" * 70)
    print("Attempting generation via Gemini wrapper (with backoff & fallback models)...\n")

    try:
        response = rag_pipeline.answer_question(question=question, top_k=4)

        print("[SUCCESS] Gemini generated grounded response:\n")
        print(response.answer)
        print("\n" + "-" * 70)
        print(f"Evidence Quality : {response.evidence_quality}")
        print(f"Grounding Status : {'GROUNDED' if response.validation.is_grounded else 'UNCONFIRMED CLAIMS DETECTED'}")
        print(f"Citations Valid  : {'YES' if response.validation.citations_valid else 'NO'}")
        if response.validation.validation_notes:
            print("Validation Notes :")
            for note in response.validation.validation_notes:
                print(f"  - {note}")
        print("=" * 70)

    except (GeminiServiceUnavailableError, RateLimitError, LLMError) as e:
        print("\n" + "!" * 70)
        print(" [LLM CALL FAILED — DEMO DEGRADED GRACEFULLY] ")
        print("!" * 70)
        print(f"Failure Reason : {type(e).__name__}")
        print(f"Details        : {e}")
        print("\nDIAGNOSTIC NOTICE:")
        print("1. Local retrieval SUCCEEDED completely above without needing Gemini.")
        print("   All document chunks, relevance scores, and metadata were computed locally on CPU.")
        print("2. The LLM generation failed because Google Gemini currently returned HTTP 503")
        print("   (high demand / service unavailable) or quota limits, despite backoff retries.")
        print("3. As required by Phase 2 rules, NO fake AI output was substituted.")
        print("   When Gemini traffic decreases or an active key is reached, generation will complete.")
        print("!" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal Financial RAG Pipeline Demo")
    parser.add_argument(
        "--question",
        type=str,
        default="What is the total amount due and tax on the Apex Cloud Solutions invoice?",
        help="Financial question to run through the RAG pipeline",
    )
    args = parser.parse_args()
    run_demo(args.question)

