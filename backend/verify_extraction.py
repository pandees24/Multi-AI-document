"""Script to run and display actual extraction results for all sample documents.

Extracts text from:
- text_invoice.pdf (Native digital PDF)
- scanned_expense.pdf (Pure bitmap scanned PDF requiring selective OCR fallback)
- receipt_image.png (Image OCR via Tesseract with preprocessing)
- invoice_missing_tax.pdf (Digital invoice testing missing tax field handling)
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.document_loader import load_from_path, reset_known_hashes
from backend.app.ocr_processor import extract_text_from_image
from backend.app.pdf_processor import extract_text_from_pdf


def verify_all_samples():
    reset_known_hashes()
    sample_dir = PROJECT_ROOT / "sample_documents"
    samples = [
        sample_dir / "text_invoice.pdf",
        sample_dir / "scanned_expense.pdf",
        sample_dir / "receipt_image.png",
        sample_dir / "invoice_missing_tax.pdf",
    ]

    print("=" * 70)
    print(" VERIFICATION: EXTRACTION ON ALL SAMPLE DOCUMENTS ")
    print("=" * 70)

    for doc_path in samples:
        if not doc_path.exists():
            print(f"[MISSING] Sample file not found: {doc_path.name}")
            continue

        doc_info = load_from_path(doc_path, check_duplicates=False)
        print(f"\n Document: {doc_info.filename}")
        print(f" File Size: {doc_info.size_bytes:,} bytes")
        print(f" SHA-256  : {doc_info.file_hash[:16]}...")

        if doc_info.is_pdf:
            extracted = extract_text_from_pdf(doc_info.content, filename=doc_info.filename)
            print(f" Pages    : {extracted.total_pages}")
            for p in extracted.pages:
                print(f"   -> Page {p.page_number}: Method = {p.extraction_method.upper()}, Confidence = {p.confidence}%, Length = {p.char_count} chars")
            print("\n--- EXTRACTED CONTENT PREVIEW ---")
            print(extracted.full_text)
            print("-" * 70)

        elif doc_info.is_image:
            ocr_result = extract_text_from_image(doc_info.content)
            print(" Type     : Direct Image (Tesseract OCR + Image Enhancement)")
            print(f" Quality  : Poor={ocr_result.is_poor_quality}, Confidence={ocr_result.confidence}%")
            print("\n--- EXTRACTED CONTENT PREVIEW ---")
            print(ocr_result.text)
            print("-" * 70)


if __name__ == "__main__":
    verify_all_samples()
