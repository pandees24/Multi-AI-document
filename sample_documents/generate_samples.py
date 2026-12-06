"""Script to generate realistic synthetic financial sample documents.

Produces:
1. text_invoice.pdf: Digital PDF with searchable text, line items, tax, and total.
2. scanned_expense.pdf: Scanned PDF page (pure bitmap image) requiring OCR.
3. receipt_image.png: Retail store receipt image (.png) with subtotal and tax.
4. invoice_missing_tax.pdf: Invoice where tax line is intentionally missing/unspecified (tests Rule 2: never invent financial values).
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import pymupdf as fitz


def create_text_invoice(output_path: Path):
    """Creates a clean digital PDF invoice with native selectable text."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)  # Standard US Letter

    # Draw border header
    page.draw_rect(fitz.Rect(50, 40, 562, 100), color=(0.1, 0.2, 0.4), fill=(0.94, 0.96, 1.0))
    page.insert_text(fitz.Point(65, 75), "APEX CLOUD SOLUTIONS INC.", fontsize=18, color=(0.1, 0.2, 0.5))
    page.insert_text(fitz.Point(65, 92), "100 Tech Park Drive, Suite 400, San Jose, CA 95110", fontsize=9, color=(0.3, 0.3, 0.3))

    # Invoice Details Block
    page.insert_text(fitz.Point(50, 135), "INVOICE", fontsize=16, color=(0.1, 0.1, 0.1))
    page.insert_text(fitz.Point(50, 155), "Invoice Number: INV-2024-001", fontsize=10)
    page.insert_text(fitz.Point(50, 170), "Invoice Date: October 15, 2024", fontsize=10)
    page.insert_text(fitz.Point(50, 185), "Due Date: November 15, 2024", fontsize=10)

    page.insert_text(fitz.Point(360, 135), "BILLED TO:", fontsize=11, color=(0.1, 0.1, 0.1))
    page.insert_text(fitz.Point(360, 155), "Global Logistics Corp", fontsize=10)
    page.insert_text(fitz.Point(360, 170), "Attn: Accounts Payable", fontsize=10)
    page.insert_text(fitz.Point(360, 185), "450 Industrial Way, Seattle, WA 98101", fontsize=10)

    # Table Header
    page.draw_rect(fitz.Rect(50, 215, 562, 235), fill=(0.2, 0.3, 0.5))
    page.insert_text(fitz.Point(60, 229), "Description", fontsize=10, color=(1, 1, 1))
    page.insert_text(fitz.Point(320, 229), "Hours / Qty", fontsize=10, color=(1, 1, 1))
    page.insert_text(fitz.Point(420, 229), "Rate", fontsize=10, color=(1, 1, 1))
    page.insert_text(fitz.Point(500, 229), "Amount", fontsize=10, color=(1, 1, 1))

    # Items
    items = [
        ("Cloud Infrastructure Hosting (AWS Enterprise)", "1 Month", "$150.00", "$150.00"),
        ("Quarterly Security & Penetration Audit", "3 Hours", "$150.00", "$450.00"),
        ("PostgreSQL Database Optimization & Tuning", "2 Hours", "$100.00", "$200.00"),
    ]

    y = 260
    for desc, qty, rate, amt in items:
        page.insert_text(fitz.Point(60, y), desc, fontsize=10)
        page.insert_text(fitz.Point(330, y), qty, fontsize=10)
        page.insert_text(fitz.Point(420, y), rate, fontsize=10)
        page.insert_text(fitz.Point(500, y), amt, fontsize=10)
        page.draw_line(fitz.Point(50, y + 8), fitz.Point(562, y + 8), color=(0.85, 0.85, 0.85))
        y += 30

    # Summary Totals
    y += 20
    page.insert_text(fitz.Point(380, y), "Subtotal:", fontsize=11)
    page.insert_text(fitz.Point(500, y), "$800.00", fontsize=11)

    y += 20
    page.insert_text(fitz.Point(380, y), "Tax (8.0%):", fontsize=11)
    page.insert_text(fitz.Point(500, y), "$64.00", fontsize=11)

    y += 25
    page.draw_rect(fitz.Rect(370, y - 16, 562, y + 10), fill=(0.93, 0.95, 0.98))
    page.insert_text(fitz.Point(380, y), "Total Amount Due:", fontsize=12, color=(0.1, 0.2, 0.5))
    page.insert_text(fitz.Point(500, y), "$864.00", fontsize=12, color=(0.1, 0.2, 0.5))

    doc.save(str(output_path))
    doc.close()
    print(f"Generated text invoice: {output_path}")


def create_receipt_image(output_path: Path):
    """Creates a high-contrast store receipt PNG image."""
    img = Image.new("RGB", (700, 950), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=20)

    lines = [
        "========================================",
        "          QUICKMART GROCERY             ",
        "        Store #402 - Boston, MA         ",
        "         Tel: (617) 555-0199            ",
        "========================================",
        "DATE: 2024-10-18       TIME: 14:32:05   ",
        "CASHIER: Sarah M.      REGISTER: 03     ",
        "----------------------------------------",
        "ITEM                   QTY      AMOUNT  ",
        "----------------------------------------",
        "Organic Whole Milk 1G   1        $3.49  ",
        "Sourdough Loaf          1        $2.99  ",
        "Artisan Coffee Beans    1       $14.99  ",
        "----------------------------------------",
        "SUBTOTAL:                       $21.47  ",
        "MA SALES TAX (5.0%):             $1.07  ",
        "TOTAL AMOUNT:                   $22.54  ",
        "----------------------------------------",
        "PAYMENT METHOD: VISA CREDIT             ",
        "CARD NUMBER: ************4412           ",
        "AUTH CODE: 09831A      REF: 994821      ",
        "========================================",
        "       THANK YOU FOR SHOPPING!          ",
        "========================================",
    ]

    y = 35
    for line in lines:
        draw.text((40, y), line, fill=(10, 10, 10), font=font)
        y += 36

    img.save(str(output_path), "PNG")
    print(f"Generated receipt image: {output_path}")


def create_scanned_pdf(output_path: Path):
    """Creates a PDF containing an embedded raster image and NO selectable text.

    This triggers and tests the selective OCR fallback pipeline.
    """
    # 1. Create bitmap page image
    img = Image.new("RGB", (1200, 1500), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=32)

    lines = [
        "METRO TAXI CAB SERVICES - OFFICIAL TRIP RECEIPT",
        "TRIP ID: TX-2024-88310",
        "DATE: OCTOBER 20, 2024",
        "PICKUP: Logan International Airport, Terminal B",
        "DROPOFF: 100 Financial Center, Boston, MA",
        "DRIVER: Michael R. (ID #4492)",
        "",
        "METER FARE: $48.50",
        "AIRPORT ACCESS FEE: $3.25",
        "TOLL ROAD SURCHARGE: $5.75",
        "TIP (18%): $10.35",
        "TOTAL EXPENSE: $67.85",
        "",
        "PAYMENT TYPE: CORPORATE AMEX",
        "STATUS: APPROVED AND CHARGED",
    ]

    y = 80
    for line in lines:
        draw.text((80, y), line, fill=(20, 20, 20), font=font)
        y += 65

    # Save temporary image in memory
    import io
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format="PNG")
    img_bytes = img_byte_arr.getvalue()

    # 2. Insert image into PDF with NO text stream
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(fitz.Rect(0, 0, 612, 792), stream=img_bytes)
    doc.save(str(output_path))
    doc.close()
    print(f"Generated scanned PDF (image only): {output_path}")


def create_invoice_missing_tax(output_path: Path):
    """Creates an invoice where the tax amount and tax rate are explicitly absent.

    Tests Rule 2: 'Never invent financial values or reasons for a charge.
    If evidence is insufficient, say so. Use null for missing fields.'
    """
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    page.draw_rect(fitz.Rect(50, 40, 562, 95), fill=(0.95, 0.95, 0.95))
    page.insert_text(fitz.Point(65, 75), "NORTHWEST ARCHITECTURAL CONSULTING LLC", fontsize=16, color=(0.1, 0.1, 0.1))

    page.insert_text(fitz.Point(50, 135), "CONSULTING INVOICE", fontsize=15, color=(0.2, 0.2, 0.2))
    page.insert_text(fitz.Point(50, 155), "Invoice Number: NW-8821", fontsize=10)
    page.insert_text(fitz.Point(50, 170), "Invoice Date: October 22, 2024", fontsize=10)
    page.insert_text(fitz.Point(50, 185), "Payment Terms: Net 30 Days", fontsize=10)

    page.insert_text(fitz.Point(360, 135), "CLIENT:", fontsize=11)
    page.insert_text(fitz.Point(360, 155), "Summit Peak Development", fontsize=10)
    page.insert_text(fitz.Point(360, 170), "77 Horizon Blvd, Denver, CO", fontsize=10)

    # Table
    page.draw_rect(fitz.Rect(50, 215, 562, 235), fill=(0.3, 0.3, 0.3))
    page.insert_text(fitz.Point(60, 229), "Service Item", fontsize=10, color=(1, 1, 1))
    page.insert_text(fitz.Point(350, 229), "Hours", fontsize=10, color=(1, 1, 1))
    page.insert_text(fitz.Point(500, 229), "Total", fontsize=10, color=(1, 1, 1))

    page.insert_text(fitz.Point(60, 260), "Structural Feasibility Advisory", fontsize=10)
    page.insert_text(fitz.Point(360, 260), "8.0", fontsize=10)
    page.insert_text(fitz.Point(500, 260), "$1,200.00", fontsize=10)

    page.insert_text(fitz.Point(60, 290), "Zoning Compliance Documentation Review", fontsize=10)
    page.insert_text(fitz.Point(360, 290), "4.0", fontsize=10)
    page.insert_text(fitz.Point(500, 290), "$800.00", fontsize=10)

    page.draw_line(fitz.Point(50, 310), fitz.Point(562, 310), color=(0.8, 0.8, 0.8))

    # Explicit missing tax section
    y = 340
    page.insert_text(fitz.Point(360, y), "Subtotal:", fontsize=11)
    page.insert_text(fitz.Point(500, y), "$2,000.00", fontsize=11)

    y += 25
    page.insert_text(fitz.Point(360, y), "Tax:", fontsize=11, color=(0.5, 0.5, 0.5))
    page.insert_text(fitz.Point(500, y), "[Not Billed / Exempt]", fontsize=10, color=(0.5, 0.5, 0.5))

    y += 30
    page.draw_rect(fitz.Rect(350, y - 18, 562, y + 10), fill=(0.95, 0.95, 0.95))
    page.insert_text(fitz.Point(360, y), "Total Due:", fontsize=12, color=(0.1, 0.1, 0.1))
    page.insert_text(fitz.Point(500, y), "$2,000.00", fontsize=12, color=(0.1, 0.1, 0.1))

    page.insert_text(fitz.Point(50, 420), "Notes:", fontsize=10)
    page.insert_text(
        fitz.Point(50, 435),
        "Professional services rendered in jurisdictions where consulting services are tax-exempt.\n"
        "No tax rate is charged and no tax amount is collected.",
        fontsize=9,
        color=(0.4, 0.4, 0.4),
    )

    doc.save(str(output_path))
    doc.close()
    print(f"Generated invoice with missing tax: {output_path}")


def generate_all():
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    create_text_invoice(out_dir / "text_invoice.pdf")
    create_receipt_image(out_dir / "receipt_image.png")
    create_scanned_pdf(out_dir / "scanned_expense.pdf")
    create_invoice_missing_tax(out_dir / "invoice_missing_tax.pdf")


if __name__ == "__main__":
    generate_all()
