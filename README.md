# Invoice Extractor API (FastAPI)

Extract **invoices** and **bank statements** from PDFs/images into structured JSON and export to Excel.

## What this project uses

- **API**: FastAPI + Uvicorn
- **Data models**: Pydantic (`app/models.py`)
- **UI (optional)**: Streamlit app (`streamlit_app.py`) that calls the FastAPI backend
- **OCR / Text extraction**:
  - **Tesseract** (primary OCR engine; must be installed on the system)
  - **pdfplumber** (native PDF text extraction when available)
  - **pypdfium2** (PDF raster rendering for OCR fallback)
  - Optional engines (if installed/configured): **EasyOCR**, **Surya**
- **Image preprocessing**: OpenCV/Pillow helpers in `app/services/preprocess.py`
- **Document classification**: TF‑IDF + Logistic Regression model (`app/services/classifier.py`, `ml/document_classifier.py`)
- **Invoice layout & tables (invoice-only improvements)**:
  - **LayoutParser** (`vision/invoice_layout.py`) for detecting text blocks / table regions on image-based invoices
  - **Camelot** (`extractors/invoice_table_extractor.py`) for extracting PDF tables as line items
  - **Hybrid field extraction + scoring** (`extractors/invoice_hybrid.py`) combining regex + coordinate + context scoring
- **Coordinate extraction**:
  - Invoices: `app/services/coordinate_extractor.py`
  - Bank statements: `app/services/bank_coordinate_extractor.py`
- **Excel export**: `app/services/exporter.py` writes outputs to `data/exports/`
- **GenAI / Chat (optional)**: `genai/`
  - `genai/simple_chatbot.py`: Groq (OpenAI-compatible) chat over extracted JSON, with a local heuristic fallback
  - `genai/rag_chatbot.py`: lightweight RAG using SentenceTransformers embeddings + FAISS retrieval + optional Groq LLM answering

## Project pipeline (short)

At a high level the pipeline is:

1. **Upload** → store file in `data/uploads/`
2. **OCR / text extraction**:
   - Try native PDF text (when available)
   - Otherwise rasterize pages and run OCR (optionally with preprocessing / layout assistance)
3. **Clean text** → normalize whitespace, remove artifacts (`app/services/text_cleaner.py`)
4. **Classify**:
   - Determine `document_type` (invoice vs bank statement)
   - For invoices, determine `document_subtype` (Amazon/Flipkart/Swiggy/Zomato/…)
5. **Parse**:
   - **Invoice**: hybrid fields + subtype overrides + line-items via Camelot (PDF) or fallback heuristics
   - **Bank statement**: metadata + transaction parsing with guardrails against numeric corruption
6. **Export** → write Excel and return JSON + `excel_path`

## Streamlit UI (optional)

This project includes a simple Streamlit front-end that talks to the FastAPI API.

```bash
streamlit run streamlit_app.py
```

Environment:
- `API_URL` (default `http://localhost:8000`)

## GenAI (optional)

The `genai/` package provides optional chat helpers:

- `simple_chatbot.py`: answers from extracted JSON converted to text context
- `rag_chatbot.py`: chunks + embeds extracted context, retrieves top‑K chunks, then answers (LLM optional)

If you set `GROQ_API_KEY`, both can call Groq via an OpenAI-compatible API:

- `GROQ_API_KEY`: Groq API key
- `GROQ_BASE_URL`: defaults to `https://api.groq.com/openai/v1`
- `GROQ_MODEL`: defaults to `llama-3.1-8b-instant`

## Invoice extraction (high-level)

- **Core invoice parser**: `app/services/invoice_extractor.py`
- **Subtype parsers**: `app/services/invoice_parsers/` (Amazon/Flipkart/Swiggy/Zomato)
- **Line items**:
  - Prefer Camelot on PDFs (`extractors/invoice_table_extractor.py`)
  - Fallback to heuristic extraction (`app/services/table_extractor.py`)
- **Layout-assisted OCR (image invoices)**:
  - LayoutParser detects tables first, then text blocks, to re-OCR high-signal regions (`vision/invoice_layout.py`)

## Bank statement extraction (high-level)

- **Parser**: `app/services/bank_statement_parser.py`
- Focuses on:
  - header/metadata extraction (account holder, statement period, opening balance, …)
  - robust transaction parsing with numeric sanity checks

## Current invoice brand/subtype support

- Amazon
- Flipkart
- Swiggy
- Zomato

## Project structure

```
app/
  main.py
  config.py
  models.py
  services/
    ocr.py
    preprocess.py
    text_cleaner.py
    classifier.py
    invoice_extractor.py
    table_extractor.py
    coordinate_extractor.py
    bank_statement_parser.py
    bank_coordinate_extractor.py
    exporter.py
    chat_service.py
    invoice_parsers/
      __init__.py
      amazon.py
      flipkart.py
      swiggy.py
      zomato.py
extractors/
  invoice_hybrid.py
  invoice_table_extractor.py
vision/
  invoice_layout.py
scripts/
  smoke_invoices.py
data/
  uploads/
  exports/
```

## Setup (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### System dependency: Tesseract

Install Tesseract OCR and ensure it’s on PATH (or configure your environment accordingly). Without it, OCR-based extraction won’t work.

## Run

```bash
uvicorn app.main:app --reload
```

API will be available at `http://127.0.0.1:8000` (Swagger docs at `/docs`).

## Endpoints

- `GET /health`
- `POST /upload` (form-data: `file`)
- `POST /extract` (JSON: `{"document_id":"..."}`)
- `POST /chat` (JSON: `{"document_id":"...", "question":"..."}`)

## Output notes

- **Uploads**: `data/uploads/`
- **Exports**: `data/exports/`
- `document_type`: invoice vs bank statement
- `document_subtype`: invoice vendor/layout family
- `excel_path`: generated Excel output path

## Smoke test invoices (optional)

Run a quick regression check across PDFs in `data/uploads/`:

```bash
python scripts/smoke_invoices.py
```


