# Invoice Extractor - Pipeline Reference

This document explains:

1. Full processing flow for **invoice** and **bank statement** documents.
2. Detailed roles of files related to **invoice extraction**.
3. How data moves from upload to JSON + Excel output.

---

## 1) End-to-End System Flow (Common Path)

Entry point is `app/main.py` (`/upload` + `/extract`):

1. Client uploads file to `POST /upload`.
2. Server stores file in `data/uploads/` and returns `document_id`.
3. Client calls `POST /extract` with `document_id`.
4. File text is extracted via OCR (`run_ocr` or `run_ocr_with_yolo`).
5. OCR text is cleaned (`clean_text`).
6. Document type and subtype are predicted (`classifier`).
7. Routing:
   - `invoice` -> `parse_invoice(...)`
   - `bank_statement` -> `parse_bank_statement(...)`
8. Structured output is exported to Excel (`export_to_excel`) in `data/exports/`.
9. JSON + Excel path are returned to client.

---

## 2) Invoice Pipeline (Detailed)

Invoice route starts in `app/main.py`:

- `detect_document_type(cleaned_text)` must return `"invoice"`.
- `detect_document_subtype(cleaned_text, "invoice")` picks vendor family:
  - `invoice_amazon`, `invoice_flipkart`, `invoice_swiggy`, `invoice_zomato`, `invoice_generic`.
- Then:
  - `parse_invoice(cleaned_text, subtype, pdf_path=file_path)`.

### 2.1 OCR and Text Creation

Primary OCR lives in `app/services/ocr.py`:

- `run_ocr(path)`:
  - For PDFs: tries `pdfplumber` text first.
  - If PDF text is too sparse: renders pages and OCRs as images.
  - For images: OCR directly.
- Multi-engine support:
  - Tesseract (default), optional EasyOCR, optional Surya.
- Picks best OCR candidate using keyword + amount density scoring.
- `run_ocr_with_yolo(path)` optionally enriches text with YOLO-detected table crop OCR.

Image cleanup is done by `app/services/preprocess.py`:

- Deskew + denoise + threshold for OCR.
- Stronger variant `preprocess_for_table(...)` for table-like regions.

Text cleanup is in `app/services/text_cleaner.py`:

- Removes formfeed and normalizes whitespace/newlines.

### 2.2 Invoice Parsing Core

Main parser: `app/services/invoice_extractor.py`

What it does:

1. Optionally re-OCR image documents by layout regions (`LayoutParser`) for better structure.
2. Pulls PDF coordinate seed fields (`coordinate_extractor`) when available.
3. Extracts core fields with regex/heuristics:
   - `invoice_number`, `invoice_date`, `order_number`, `seller/customer`, `addresses`, `tax`, `total`.
4. Applies **hybrid scoring** for key fields:
   - `invoice_number`, `invoice_date`, `seller_name`, `total_amount`.
   - Candidate sources: regex + coordinate (+ context/distance scoring).
5. Runs line item extraction with safe fallback policy:
   - Candidate A: Camelot-derived table rows (PDF only).
   - Candidate B: existing text-based extractor.
   - Quality scoring chooses best; low-quality Camelot is rejected.
6. Applies subtype-specific parser overrides (`invoice_parsers/*`) when needed.
7. Adds explainability fields:
   - `invoice_number_confidence`, `invoice_date_confidence`, `seller_name_confidence`, `total_amount_confidence`
   - `line_items_source`, `line_items_confidence`
8. Returns normalized invoice payload for API + Excel export.

---

## 3) Bank Statement Pipeline (Detailed)

Bank route starts in `app/main.py`:

- `detect_document_type(cleaned_text)` returns `"bank_statement"`.
- Subtype is currently `bank_statement_generic`.
- Parser call:
  - `parse_bank_statement(cleaned_text, pdf_path=file_path)`.

Main parser: `app/services/bank_statement_parser.py`:

- Extracts account metadata (`account_holder`, `account_number`, period, balances).
- Uses multiple transaction parsers and scores them:
  - `dd_mon_yy`
  - slash-date format
  - named-month format
- Optionally seeds from PDF-native coordinate extractor:
  - `app/services/bank_coordinate_extractor.py`
- Produces `transactions` + statement summary.

Important: bank parsing is isolated from invoice logic.

---

## 4) Invoice-Related Files (Detailed Reference)

This section lists files that directly contribute to invoice extraction.

### `app/services/invoice_extractor.py` (Core orchestrator)

Role:
- Main invoice parser and coordinator.

Contributes:
- Field extraction heuristics and sanitization.
- Hybrid candidate scoring for key fields.
- Coordinate seed integration and override policy.
- Line-item source selection (Camelot vs fallback extractor).
- Confidence and source metadata.

Inputs:
- OCR text, subtype, optional `pdf_path`.

Outputs:
- Final invoice payload consumed by API response + Excel export.

### `app/services/table_extractor.py` (Fallback line-item extractor)

Role:
- Text/OCR-based line-item extraction fallback.

Contributes:
- Subtype-specific line-item parsing:
  - Amazon, Flipkart, Swiggy, Zomato, Blinkit/service/generic.
- Dedupe and row cleaning.

Used when:
- Camelot is unavailable, empty, or rejected by quality gates.

### `extractors/invoice_table_extractor.py` (Camelot extractor)

Role:
- PDF-native table extraction for invoice line items.

Contributes:
- Reads PDF tables using Camelot (`flavor="stream"`).
- Filters out key-value/header tables (invoice metadata tables).
- Header/column detection (`description`, `qty`, `price`, `amount`).
- Date-cell and unit-cell handling to avoid bad numeric parsing.
- Continuation-line merge for wrapped descriptions.
- Returns normalized rows for candidate selection.

### `extractors/invoice_hybrid.py` (Field scoring module)

Role:
- Hybrid scoring for key fields.

Contributes:
- Regex extractors:
  - invoice number regex
  - total amount regex
- Candidate scoring by source + value type + context + distance.
- Best-candidate selection with confidence score output.

Used by:
- `parse_invoice` for key field resolution.

### `app/services/coordinate_extractor.py` (PDF coordinate seed, invoice)

Role:
- Pulls invoice fields and possible line items from PDF coordinates/word positions.

Contributes:
- Label-anchor based field value pickup from nearby words.
- Validation and cleanup for GSTIN/PAN/date/doc IDs/party names.
- Optional table pickup from PDF-native tables.
- Multi-page merge logic.

Used as:
- Supplemental high-signal source before/alongside regex heuristics.

### `app/services/invoice_parsers/__init__.py` (Subtype registry)

Role:
- Dispatches to subtype-specific parser by invoice subtype.

Contributes:
- Central registry mapping subtype -> parser function.

### `app/services/invoice_parsers/amazon.py`

Role:
- Amazon-specific field corrections and totals/tax logic.

Contributes:
- Amazon invoice/date patterns.
- Amount-in-words numeric conversion.
- IGST/total tax inference.
- Seller/shipping cleanup for Amazon-style merged blocks.

### `app/services/invoice_parsers/flipkart.py`

Role:
- Flipkart-specific extraction corrections.

Contributes:
- Flipkart invoice/order/date patterns.
- Seller and address block parsing.
- Tax inference from extracted totals.
- Filling missing state/place fields for this layout style.

### `app/services/invoice_parsers/swiggy.py`

Role:
- Swiggy-specific field and amount adjustments.

Contributes:
- Swiggy invoice/order/date patterns.
- Swiggy total and GST-on-delivery fee extraction.

### `app/services/invoice_parsers/zomato.py`

Role:
- Zomato-specific extraction corrections.

Contributes:
- Zomato invoice/date patterns.
- Seller/customer/address extraction.
- Tax reconstruction from CGST/SGST or net-vs-total.

### `vision/invoice_layout.py` (LayoutParser detector)

Role:
- Detects text/table regions in invoice images using LayoutParser.

Contributes:
- Region buckets:
  - `tables`
  - `text_blocks`

Used by:
- `invoice_extractor` image-path enhancement for region-wise OCR.

### `app/services/ocr.py` + `app/services/preprocess.py` + `app/services/text_cleaner.py`

Role:
- Build clean OCR text from PDF/image input.

Contributes:
- OCR engine orchestration, PDF fallback rendering, table crop OCR.
- Image preprocessing for OCR quality.
- Text normalization before parsing.

### `app/services/classifier.py` (+ `ml/document_classifier.py`)

Role:
- Route to invoice parser and assign invoice subtype.

Contributes:
- Type decision (`invoice` vs `bank_statement`).
- Subtype selection for vendor parser and line-item heuristics.

### `app/services/exporter.py`

Role:
- Writes invoice output to Excel.

Contributes:
- `invoice_data` sheet from template fields.
- `line_items` sheet from parsed line item rows.

Important:
- Exporter does not invent line items; it writes parser output.

### `app/main.py`

Role:
- API orchestration.

Contributes:
- Upload -> Extract -> Route -> Export pipeline.
- Stores run results in memory and returns final response.

---

## 5) Where Accuracy Failures Usually Happen

Common weak points:

1. OCR ambiguity (scanned/blurred/rotated docs).
2. PDF table extractor picking metadata blocks as tables.
3. Vendor-specific layout drift over time.
4. Date strings being parsed as currency-like numbers.

Current protections already present:

- Hybrid field scoring with confidence.
- Camelot table normalization + rejection of key-value tables.
- Line-item quality scoring and fallback selection.
- Smoke regression script:
  - `scripts/smoke_invoices.py`

---

## 6) How to Validate Pipeline Before Release

Run from project root:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_invoices.py
```

Expected:

- Exit code `0`.
- Output similar to: `Invoices: <n> Failures: 0`.

If failures occur, the script prints file path + sample bad line items for debugging.

