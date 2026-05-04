from __future__ import annotations

from pathlib import Path
import sys


def _is_bad_description(desc: str) -> bool:
    low = (desc or "").strip().lower()
    if not low or len(low) < 3:
        return True
    banned = [
        "invoice date",
        "due date",
        "total due",
        "bill to",
        "ship to",
        "billed to",
        "billed from",
        "address",
        "gstin",
        "pan",
        "consignor",
        "consignee",
        "place of origin",
        "destination",
        "registration",
        "goods carriage",
        "vehicle",
        "transport",
    ]
    return any(t in low for t in banned)


def main() -> int:
    # Allow running as a script from repo root.
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from app.services.ocr import run_ocr
    from app.services.text_cleaner import clean_text
    from app.services.classifier import detect_document_type, detect_document_subtype
    from app.services.invoice_extractor import parse_invoice

    uploads = Path("data") / "uploads"
    exts = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}
    files = [p for p in uploads.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    files.sort(key=lambda p: p.stat().st_size, reverse=True)

    print("Uploads:", uploads)
    print("Files:", len(files))

    invoices = 0
    failures = 0

    for p in files:
        page_texts, combined = run_ocr(p)
        txt = clean_text(combined)
        doc_type = detect_document_type(txt)
        subtype = detect_document_subtype(txt, doc_type)
        if doc_type != "invoice":
            continue

        invoices += 1
        result = parse_invoice(txt, subtype=subtype, pdf_path=p)
        items = result.get("line_items") or []
        charges = result.get("charges") or []

        critical_missing = []
        for f in ["invoice_number", "invoice_date", "total_amount", "seller_name"]:
            v = result.get(f)
            if v in (None, "", []):
                critical_missing.append(f)

        bad_rows = 0
        for row in items:
            desc = str(row.get("description") or row.get("item") or row.get("service") or "").strip()
            if _is_bad_description(desc):
                bad_rows += 1

        # Fail only on strong signals of "catastrophic" tables.
        # Small invoices can have 1-2 rows; don't over-trigger on one borderline row.
        catastrophic_rows = items and ((len(items) >= 4 and bad_rows / len(items) >= 0.5) or (len(items) >= 2 and bad_rows >= 2))
        no_rows = (not items) and (not charges)
        if catastrophic_rows or no_rows or critical_missing:
            failures += 1
            print("\nFAIL:", p)
            print(" subtype:", subtype, "pages:", len(page_texts))
            print(" source:", result.get("line_items_source"), "confidence:", result.get("line_items_confidence"))
            print(" bad_rows:", bad_rows, "/", len(items))
            if no_rows:
                print(" no_rows: True")
            if critical_missing:
                print(" missing_fields:", critical_missing)
            print(" sample:", items[:3])

    print("\nInvoices:", invoices, "Failures:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

