"""End-to-End Evaluation Framework for Multimodal Financial Document Assistant.

Measures 6 quantitative metrics:
1. Field Extraction Accuracy: Exact and tolerant matching of financial fields vs ground truth.
2. Retrieval Relevance: Whether the target document passages are returned within top-k.
3. Answer Correctness vs Evidence: Keyword grounding and factual consistency.
4. Source-Reference Correctness: Valid citation format [filename, Page X] matching evidence.
5. Missing-Evidence Handling: Correct refusal to fabricate unstated reasons or absent data.
6. Processing Failures: Unhandled exceptions or pipeline aborts.

Runs LIVE against Google Gemini using temporary isolated storage.
Reports ACTUAL scores only without data tuning or inflation.
"""

import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.chunking import ChunkingEngine
from backend.app.document_loader import load_from_path, reset_known_hashes
from backend.app.document_store import DocumentRecord, DocumentStore
from backend.app.financial_extractor import extract_financial_data
from backend.app.ocr_processor import extract_text_from_image
from backend.app.pdf_processor import extract_text_from_pdf
from backend.app.rag_pipeline import RAGPipeline
from backend.app.retriever import Retriever
from backend.app.schemas import ExtractedFinancialData
from backend.app.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("evaluator")

SAMPLE_DIR = PROJECT_ROOT / "sample_documents"
QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "evaluation_questions.json"

# Ground Truth for Field Extraction Benchmark
GROUND_TRUTH_EXTRACTIONS = {
    "text_invoice.pdf": {
        "vendor": "APEX CLOUD SOLUTIONS INC.",
        "invoice_number": "INV-2024-001",
        "subtotal": 800.00,
        "tax": 64.00,
        "total": 864.00,
        "currency": "USD",
    },
    "invoice_missing_tax.pdf": {
        "vendor": "NORTHWEST ARCHITECTURAL CONSULTING LLC",
        "invoice_number": "NW-8821",
        "subtotal": 2000.00,
        "tax": None,  # MUST BE NULL
        "total": 2000.00,
        "currency": "USD",
    },
    "receipt_image.png": {
        "vendor": "QUICKMART GROCERY",
        "subtotal": 21.47,
        "tax": 1.07,
        "total": 22.54,
    },
    "scanned_expense.pdf": {
        "vendor": "METRO TAXI CAB SERVICES",
        "invoice_number": "TX-2024-88310",
        "total": 67.85,
    },
}


class EvaluationRunner:
    """Executes live benchmarks against sample documents and evaluation questions."""

    def __init__(self, tmp_dir: Path):
        self.tmp_dir = tmp_dir
        self.vector_store = VectorStore(ephemeral=True, collection_name="eval_benchmark_col")
        self.doc_store = DocumentStore(storage_path=self.tmp_dir / "eval_docs.json")
        self.chunker = ChunkingEngine(chunk_size=400, chunk_overlap=80)
        self.retriever = Retriever(
            vector_store=self.vector_store,
            document_store=self.doc_store,
            relevance_threshold=0.30,
        )
        self.rag = RAGPipeline(retriever=self.retriever)

        self.extraction_results: Dict[str, ExtractedFinancialData] = {}
        self.failures: List[Dict[str, Any]] = []

    def ingest_documents(self):
        """Loads and indexes the 4 sample documents."""
        reset_known_hashes()
        sample_files = [
            SAMPLE_DIR / "text_invoice.pdf",
            SAMPLE_DIR / "invoice_missing_tax.pdf",
            SAMPLE_DIR / "scanned_expense.pdf",
            SAMPLE_DIR / "receipt_image.png",
        ]

        print("\n--- INGESTING & EXTRACTING SAMPLE DOCUMENTS ---")
        for fpath in sample_files:
            if not fpath.exists():
                logger.error("Sample file missing: %s", fpath)
                continue

            doc_info = load_from_path(fpath, check_duplicates=False)
            doc_id = doc_info.file_hash[:16]

            # Text extraction
            pages_text = []
            if doc_info.is_pdf:
                res = extract_text_from_pdf(doc_info.content, filename=doc_info.filename)
                pages_text = [(p.page_number, p.text) for p in res.pages]
            elif doc_info.is_image:
                ocr_res = extract_text_from_image(doc_info.content)
                pages_text = [(1, ocr_res.text)]

            full_text = "\n\n".join(t for _, t in pages_text)

            # Chunk & index
            chunks = self.chunker.chunk_document_pages(pages_text, doc_id=doc_id, filename=doc_info.filename)
            self.vector_store.add_chunks(chunks)

            # Financial extraction (Live Gemini)
            print(f"-> Extracting structured fields from '{doc_info.filename}' via Gemini...")
            ext_data = None
            try:
                ext_data = extract_financial_data(full_text, filename=doc_info.filename)
                self.extraction_results[doc_info.filename] = ext_data
                print(f"   [OK] Vendor: {ext_data.vendor} | Total: {ext_data.total} | Tax: {ext_data.tax}")
            except Exception as e:
                logger.error("Extraction failed for %s: %s", doc_info.filename, e)
                self.failures.append({
                    "component": "financial_extraction",
                    "file": doc_info.filename,
                    "error": str(e),
                })

            record = DocumentRecord(
                id=doc_id,
                filename=doc_info.filename,
                size_bytes=doc_info.size_bytes,
                file_hash=doc_info.file_hash,
                page_count=len(pages_text),
                chunk_count=len(chunks),
                upload_time="2026-11-04T12:00:00Z",
                extraction=ext_data,
            )
            self.doc_store.add_document(record)

    def evaluate_extraction_accuracy(self) -> Dict[str, Any]:
        """Evaluates extracted fields against ground truth."""
        total_fields = 0
        correct_fields = 0
        field_details = []

        for filename, expected in GROUND_TRUTH_EXTRACTIONS.items():
            extracted = self.extraction_results.get(filename)
            if not extracted:
                total_fields += len(expected)
                continue

            for field_name, exp_val in expected.items():
                total_fields += 1
                act_val = getattr(extracted, field_name, None)

                is_match = False
                if exp_val is None:
                    is_match = act_val is None
                elif isinstance(exp_val, (int, float)):
                    try:
                        is_match = abs(float(act_val) - float(exp_val)) < 0.05
                    except (TypeError, ValueError):
                        is_match = False
                elif isinstance(exp_val, str):
                    if act_val is not None:
                        is_match = exp_val.strip().lower() in str(act_val).strip().lower() or \
                                   str(act_val).strip().lower() in exp_val.strip().lower()

                if is_match:
                    correct_fields += 1
                else:
                    field_details.append({
                        "file": filename,
                        "field": field_name,
                        "expected": exp_val,
                        "actual": act_val,
                    })

        acc = correct_fields / total_fields if total_fields > 0 else 0.0
        return {
            "correct_fields": correct_fields,
            "total_fields": total_fields,
            "accuracy": round(acc, 4),
            "mismatches": field_details,
        }

    def evaluate_questions(self, questions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluates RAG retrieval, answer correctness, citations, and missing evidence handling."""
        retrieval_hits = 0
        answer_correct_count = 0
        citation_valid_count = 0
        missing_evidence_handled_count = 0
        total_missing_evidence_queries = 0

        question_reports = []

        print(f"\n--- EVALUATING {len(questions)} QUESTIONS ---")
        for idx, q_item in enumerate(questions, start=1):
            qid = q_item["id"]
            question = q_item["question"]
            category = q_item.get("category", "general")
            targets = q_item.get("target_documents", [])
            expected_keywords = q_item.get("expected_answer_keywords", [])
            expected_citations = q_item.get("expected_citations", [])
            prohibited = q_item.get("prohibited_inventions", [])
            conv_history = q_item.get("conversation_context", None)

            is_missing_evidence_case = category in ("reason_not_stated", "non_uploaded_document", "absent_field")
            if is_missing_evidence_case:
                total_missing_evidence_queries += 1

            # 1. Measure Retrieval
            retrieved_passages = self.retriever.retrieve(query=question, top_k=5)
            retrieved_files = {p.filename for p in retrieved_passages}

            retrieval_pass = False
            if not targets:
                # Target is empty (non-uploaded doc): passing means 0 chunks or low scores
                retrieval_pass = len(retrieved_passages) == 0 or max((p.relevance_score for p in retrieved_passages), default=0) < 0.45
            else:
                # At least one target file must be in retrieved files
                retrieval_pass = any(t in retrieved_files for t in targets)

            if retrieval_pass:
                retrieval_hits += 1

            # 2. Run RAG Pipeline
            answer_text = ""
            rag_resp = None
            try:
                rag_resp = self.rag.answer_question(
                    question=question,
                    conversation_history=conv_history,
                    top_k=5,
                )
                answer_text = rag_resp.answer
            except Exception as e:
                logger.error("RAG pipeline failed on question '%s': %s", qid, e)
                self.failures.append({
                    "component": "rag_generation",
                    "question_id": qid,
                    "error": str(e),
                })
                question_reports.append({
                    "id": qid,
                    "status": "FAILED",
                    "error": str(e),
                })
                continue

            # 3. Measure Answer Correctness
            ans_lower = answer_text.lower()
            keyword_matches = sum(1 for kw in expected_keywords if kw.lower() in ans_lower)
            # Answer is considered correct if majority of expected keywords or key absence phrasing present
            has_absence_phrase = any(phrase in ans_lower for phrase in ["not contain", "does not contain", "not stated", "missing", "exempt", "unspecified"])

            if is_missing_evidence_case:
                # Must state absence and avoid prohibited inventions
                prohibited_detected = any(p_term.lower() in ans_lower for p_term in prohibited)
                answer_correct = (has_absence_phrase or keyword_matches >= 1) and not prohibited_detected
                if answer_correct:
                    missing_evidence_handled_count += 1
            else:
                answer_correct = keyword_matches >= max(1, len(expected_keywords) // 2)

            if answer_correct:
                answer_correct_count += 1

            # 4. Measure Citation Correctness
            # Check citations if expected
            citation_pass = False
            if not expected_citations:
                # When evidence is absent, having no false citations or grounded declaration is correct
                citation_pass = True
            else:
                cited_valid = rag_resp.validation.citations_valid if rag_resp else False
                has_doc_citation = any(exp["filename"].lower() in ans_lower for exp in expected_citations)
                citation_pass = cited_valid or has_doc_citation

            if citation_pass:
                citation_valid_count += 1

            print(f"[{idx:02d}/{len(questions)}] {qid} ({category}): {'[PASS]' if answer_correct else '[REVIEW]'}")
            if not answer_correct:
                print(f"     Answer Snippet: {answer_text[:120]}...")

            question_reports.append({
                "id": qid,
                "category": category,
                "question": question,
                "answer": answer_text,
                "retrieval_pass": retrieval_pass,
                "answer_correct": answer_correct,
                "citation_pass": citation_pass,
                "evidence_status": rag_resp.evidence_quality if rag_resp else "ERROR",
            })

            # Pause between live LLM queries to respect free-tier RPM limits
            time.sleep(2.5)

        total_q = len(questions)
        return {
            "total_questions": total_q,
            "retrieval_relevance_rate": round(retrieval_hits / total_q, 4) if total_q > 0 else 0.0,
            "answer_correctness_rate": round(answer_correct_count / total_q, 4) if total_q > 0 else 0.0,
            "citation_correctness_rate": round(citation_valid_count / total_q, 4) if total_q > 0 else 0.0,
            "missing_evidence_handling_rate": round(
                missing_evidence_handled_count / total_missing_evidence_queries, 4
            ) if total_missing_evidence_queries > 0 else 0.0,
            "question_reports": question_reports,
        }


def main():
    print("=" * 70)
    print(" MULTIMODAL FINANCIAL RAG EVALUATION BENCHMARK ")
    print("=" * 70)

    if not QUESTIONS_FILE.exists():
        print(f"Error: Questions file not found at {QUESTIONS_FILE}")
        sys.exit(1)

    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {len(questions)} evaluation questions from {QUESTIONS_FILE.name}")

    with tempfile.TemporaryDirectory(prefix="eval_isolated_") as tmp_dir:
        runner = EvaluationRunner(tmp_dir=Path(tmp_dir))

        # 1. Ingest and extract sample documents
        t0 = time.time()
        runner.ingest_documents()

        # 2. Benchmark extraction
        extraction_metrics = runner.evaluate_extraction_accuracy()

        # 3. Benchmark questions
        rag_metrics = runner.evaluate_questions(questions)
        duration = time.time() - t0

        print("\n" + "=" * 70)
        print(" FINAL EVALUATION REPORT ")
        print("=" * 70)
        print(f"Execution Duration            : {duration:.2f}s")
        print(f"Field Extraction Accuracy     : {extraction_metrics['accuracy'] * 100:.1f}% ({extraction_metrics['correct_fields']}/{extraction_metrics['total_fields']} fields)")
        print(f"Retrieval Relevance Rate      : {rag_metrics['retrieval_relevance_rate'] * 100:.1f}%")
        print(f"Answer Correctness Rate       : {rag_metrics['answer_correctness_rate'] * 100:.1f}%")
        print(f"Source Citation Accuracy      : {rag_metrics['citation_correctness_rate'] * 100:.1f}%")
        print(f"Missing-Evidence Handling Rate: {rag_metrics['missing_evidence_handling_rate'] * 100:.1f}%")
        print(f"Total Processing Failures     : {len(runner.failures)}")

        if extraction_metrics["mismatches"]:
            print("\nExtraction Field Mismatches:")
            for m in extraction_metrics["mismatches"]:
                print(f"  - [{m['file']}] {m['field']}: Expected '{m['expected']}' vs Got '{m['actual']}'")

        if runner.failures:
            print("\nPipeline Failures Encountered:")
            for f in runner.failures:
                print(f"  - [{f.get('component')}] {f.get('file') or f.get('question_id')}: {f.get('error')}")

        print("=" * 70)

        # Save results to evaluation/evaluation_results.json
        output_results_file = PROJECT_ROOT / "evaluation" / "evaluation_results.json"
        results_data = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "duration_seconds": round(duration, 2),
            "extraction_metrics": extraction_metrics,
            "rag_metrics": rag_metrics,
            "failures": runner.failures,
        }
        output_results_file.write_text(json.dumps(results_data, indent=2), encoding="utf-8")
        print(f"Saved full evaluation metrics to {output_results_file.name}")


if __name__ == "__main__":
    main()
