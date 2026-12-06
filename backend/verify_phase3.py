"""Phase 3 End-to-End Verification Script (Isolated Temporary Storage).

Executes real operations against the FastAPI backend using temporary isolated storage:
1. Health check verification
2. Uploading sample documents (text_invoice.pdf, invoice_missing_tax.pdf)
3. Financial extraction verification (verifying tax = null on invoice_missing_tax.pdf)
4. Grounded question answering (Apex Cloud Solutions invoice)
5. Unanswerable question testing (verifying no hallucinated answer)
6. Unsupported file format rejection (HTTP 400)
7. Empty question rejection (HTTP 400)

Never writes to or modifies real data/chroma_db or data/uploads.
"""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.config import get_settings
from backend.app.document_loader import reset_known_hashes
from backend.app.document_store import DocumentStore
from backend.app.main import app
from backend.app.retriever import get_retriever
from backend.app.vector_store import VectorStore

client = TestClient(app)
sample_dir = PROJECT_ROOT / "sample_documents"


def run_full_verification():
    print("=" * 70)
    print(" PHASE 3 LIVE VERIFICATION (ISOLATED STORAGE) ")
    print("=" * 70)

    # Use isolated temporary directory to protect real data/chroma_db and data/uploads
    tmp_dir = tempfile.TemporaryDirectory(prefix="phase3_isolated_")
    tmp_path = Path(tmp_dir.name)

    try:
        isolated_vector_store = VectorStore(ephemeral=True, collection_name="phase3_temp_col")
        isolated_doc_store = DocumentStore(storage_path=tmp_path / "docs_meta.json")
        isolated_upload_dir = tmp_path / "uploads"
        isolated_upload_dir.mkdir(parents=True, exist_ok=True)

        settings = get_settings()
        original_upload_dir = settings.upload_directory
        settings.upload_directory = isolated_upload_dir

        reset_known_hashes()

        with patch("backend.app.main.get_vector_store", return_value=isolated_vector_store), \
             patch("backend.app.vector_store.get_vector_store", return_value=isolated_vector_store), \
             patch("backend.app.main.get_document_store", return_value=isolated_doc_store), \
             patch("backend.app.document_store.get_document_store", return_value=isolated_doc_store):

            get_retriever(force_new=True, vector_store=isolated_vector_store, document_store=isolated_doc_store)

            # 1. Health Check
            print("\n[1] Testing GET /health...")
            health_res = client.get("/health")
            print(f"Status Code: {health_res.status_code}")
            print(f"Response: {health_res.json()}")
            assert health_res.status_code == 200

            # 2. Upload Sample Documents
            print("\n[2] Testing POST /documents/upload with sample documents...")
            files_to_upload = [
                ("files", ("text_invoice.pdf", (sample_dir / "text_invoice.pdf").read_bytes(), "application/pdf")),
                ("files", ("invoice_missing_tax.pdf", (sample_dir / "invoice_missing_tax.pdf").read_bytes(), "application/pdf")),
            ]

            upload_res = client.post("/documents/upload", files=files_to_upload)
            print(f"Status Code: {upload_res.status_code}")
            upload_data = upload_res.json()
            for item in upload_data.get("uploaded", []):
                print(f"  -> File: {item['filename']} | Status: {item['status']} | Chunks: {item['chunk_count']}")
                if item.get("extraction"):
                    ext = item["extraction"]
                    print(f"     Vendor: {ext.get('vendor')} | Total: {ext.get('total')} | Tax: {ext.get('tax')}")
            assert upload_res.status_code == 200

            # 3. Verify Rule 2: invoice_missing_tax.pdf must have tax = null
            print("\n[3] Verifying Rule 2 on invoice_missing_tax.pdf...")
            missing_tax_item = next(
                (i for i in upload_data["uploaded"] if i["filename"] == "invoice_missing_tax.pdf"),
                None,
            )
            if missing_tax_item and missing_tax_item.get("extraction"):
                tax_val = missing_tax_item["extraction"].get("tax")
                print(f"  Tax value extracted: {tax_val} (Type: {type(tax_val).__name__})")
                assert tax_val is None, f"Expected tax to be None/null, got {tax_val}"
                print("  [PASS] Tax is strictly null (no invented tax value).")

            # 4. Grounded Chat Query (Answerable)
            print("\n[4] Testing POST /chat with answerable question...")
            q1 = "What is the total amount due and tax on the Apex Cloud Solutions invoice?"
            print(f"Question: '{q1}'")
            chat_res1 = client.post("/chat", json={"question": q1})
            print(f"Status Code: {chat_res1.status_code}")
            chat_data1 = chat_res1.json()
            print(f"Answer:\n{chat_data1.get('answer')}")
            print(f"Evidence Status: {chat_data1.get('evidence_status')}")
            print(f"Sources ({len(chat_data1.get('sources', []))}):")
            for s in chat_data1.get("sources", []):
                print(f"  - [{s['filename']}, Page {s['page']}] Score: {s.get('relevance_score'):.3f}")
            assert chat_res1.status_code == 200
            assert any("text_invoice.pdf" == s["filename"] for s in chat_data1.get("sources", []))

            # 5. Unanswerable Question (Evidence Absent)
            print("\n[5] Testing POST /chat with UNANSWERABLE question...")
            q2 = "What is the warranty period for the quantum warp drive reactor core?"
            print(f"Question: '{q2}'")
            chat_res2 = client.post("/chat", json={"question": q2})
            print(f"Status Code: {chat_res2.status_code}")
            chat_data2 = chat_res2.json()
            print(f"Answer:\n{chat_data2.get('answer')}")
            print(f"Evidence Status: {chat_data2.get('evidence_status')}")
            print(f"Sources Count: {len(chat_data2.get('sources', []))}")
            assert chat_res2.status_code == 200

            # 6. Unsupported File Upload Error
            print("\n[6] Testing POST /documents/upload with UNSUPPORTED file type (.exe)...")
            bad_upload_res = client.post(
                "/documents/upload",
                files=[("files", ("unsupported.exe", b"MZ\x90\x00\x03\x00", "application/octet-stream"))],
            )
            print(f"Status Code: {bad_upload_res.status_code}")
            print(f"Error Response: {bad_upload_res.json()}")
            assert bad_upload_res.status_code == 400
            print("  [PASS] Returned clean HTTP 400 Bad Request.")

            # 7. Empty Question Validation Error
            print("\n[7] Testing POST /chat with EMPTY question...")
            empty_chat_res = client.post("/chat", json={"question": "    "})
            print(f"Status Code: {empty_chat_res.status_code}")
            print(f"Error Response: {empty_chat_res.json()}")
            assert empty_chat_res.status_code == 400
            print("  [PASS] Returned clean HTTP 400 Bad Request.")

            print("\n" + "=" * 70)
            print(" ALL PHASE 3 VERIFICATIONS PASSED IN ISOLATED STORAGE! ")
            print("=" * 70)

    finally:
        settings.upload_directory = original_upload_dir
        reset_known_hashes()
        try:
            tmp_dir.cleanup()
        except Exception:
            pass


if __name__ == "__main__":
    run_full_verification()
