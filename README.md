# Invoice Extractor API (FastAPI + Pydantic)

## Features

- Upload PDF or image documents
- Multi-page PDF OCR support
- OCR text cleaning pipeline
- Document type detection: invoice vs bank statement
- Document subtype detection for invoice brands
- Structured extraction into JSON
- Template-based Excel export for extracted data
- Simple chat endpoint over extracted result
- Brand parser registry for modular invoice extraction

## Current Invoice Brand Support

- Amazon
- Flipkart
- Swiggy
- Zomato

## Project Structure

```
app/
  main.py
  models.py
  config.py
  services/
    ocr.py
    preprocess.py
    text_cleaner.py
    classifier.py
    invoice_extractor.py
    invoice_parsers/
      __init__.py
      amazon.py
      flipkart.py
      swiggy.py
      zomato.py
    bank_statement_parser.py
    exporter.py
    chat_service.py
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload
```
In another terminal
```bash
streamlit run streamlit_app.py\
```

## Endpoints

- `GET /health`
- `POST /upload` (form-data: file)
- `POST /extract` (JSON: `{"document_id":"..."}`)
- `POST /chat` (JSON: `{"document_id":"...", "question":"..."}`)

### Extract Response Notes

- `document_type` identifies invoice vs bank statement
- `document_subtype` identifies vendor/layout family for invoices
- `excel_path` points to generated template output

## Notes

- Tesseract OCR binary must be installed and available in your system PATH.
- Uploaded files are stored in `data/uploads`.
- Excel exports are saved in `data/exports`.

