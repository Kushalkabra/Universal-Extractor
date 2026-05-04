from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from dotenv import load_dotenv

from app.config import EXPORT_DIR, UPLOAD_DIR
from app.models import (
    ChatRequest,
    ChatResponse,
    ExtractRequest,
    ExtractResponse,
    HealthResponse,
    UploadResponse,
)
from app.services.bank_statement_parser import parse_bank_statement
from app.services.chat_service import answer_question
from app.services.classifier import detect_document_subtype, detect_document_type
from app.services.exporter import export_to_excel
from app.services.invoice_extractor import parse_invoice
from app.services.ocr import run_ocr, run_ocr_with_yolo
from app.services.text_cleaner import clean_text
load_dotenv(override=True)

app = FastAPI(title="Document Processing API", version="1.0.0")

ALLOWED_TYPES = {"application/pdf", "image/png", "image/jpeg", "image/jpg", "image/webp"}
DOC_STORE: Dict[str, Dict] = {}
RESULT_STORE: Dict[str, Dict] = {}
stored_data: List[Dict] = []


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(timestamp=datetime.utcnow())


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported file type")

    document_id = str(uuid4())
    ext = Path(file.filename or "").suffix or ".bin"
    file_path = UPLOAD_DIR / f"{document_id}{ext}"

    content = await file.read()
    file_path.write_bytes(content)

    DOC_STORE[document_id] = {
        "filename": file.filename or file_path.name,
        "content_type": file.content_type,
        "path": str(file_path),
    }

    return UploadResponse(
        document_id=document_id,
        filename=file.filename or file_path.name,
        content_type=file.content_type,
        saved_path=str(file_path),
    )


@app.post("/extract", response_model=ExtractResponse)
def extract_data(payload: ExtractRequest) -> ExtractResponse:
    doc = DOC_STORE.get(payload.document_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    yolo_result: Dict = {}
    if payload.use_yolo:
        try:
            from vision.yolo_detect import run_yolo_on_document

            yolo_output_dir = EXPORT_DIR / "yolo_detections" / payload.document_id
            yolo_result = run_yolo_on_document(
                document_path=str(doc["path"]),
                output_dir=str(yolo_output_dir),
                confidence_threshold=0.25,
            )
        except Exception as exc:
            yolo_result = {"error": f"YOLO detection failed: {exc}"}

    ocr_path = Path(doc["path"])
    if payload.use_yolo and ocr_path.suffix.lower() == ".pdf":
        page_texts, combined_text = run_ocr_with_yolo(ocr_path)
    else:
        page_texts, combined_text = run_ocr(ocr_path)
    cleaned_text = clean_text(combined_text)
    document_type = detect_document_type(cleaned_text)
    document_subtype = detect_document_subtype(cleaned_text, document_type)

    if document_type == "invoice":
        extracted_data = parse_invoice(cleaned_text, subtype=document_subtype, pdf_path=Path(doc["path"]))
    elif document_type == "bank_statement":
        extracted_data = parse_bank_statement(cleaned_text, pdf_path=Path(doc["path"]))
        extracted_data["document_subtype"] = document_subtype
    else:
        extracted_data = {"raw_text": cleaned_text, "document_subtype": document_subtype}

    if payload.use_yolo:
        extracted_data["yolo_detection"] = yolo_result

    excel_path = export_to_excel(payload.document_id, document_type, extracted_data)

    # Store extracted data for cross-document chat (RAG).
    if document_type in {"invoice", "bank_statement"}:
        stored_data.append(extracted_data)

    RESULT_STORE[payload.document_id] = {
        "document_type": document_type,
        "document_subtype": document_subtype,
        "pages": len(page_texts),
        "text": cleaned_text,
        "data": extracted_data,
        "excel_path": excel_path,
    }

    preview = cleaned_text[:500]
    return ExtractResponse(
        document_id=payload.document_id,
        document_type=document_type,
        document_subtype=document_subtype,
        pages=len(page_texts),
        extracted_text_preview=preview,
        extracted_data=extracted_data,
        excel_path=excel_path,
    )


@app.post("/chat")
def chat(request: Dict) -> Dict:
    """
    Chat endpoint supports:
    - Per-document chat: {"document_id": "...", "question": "..."}
    - Cross-document RAG chat: {"question": "..."}
    """
    question = (request.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Missing question")

    document_id: Optional[str] = request.get("document_id")
    if document_id:
        result = RESULT_STORE.get(document_id)
        if not result:
            raise HTTPException(status_code=404, detail="No extracted result found for document_id")
        answer = answer_question(
            question=question,
            document_type=result["document_type"],
            data=result["data"],
        )
        return {"answer": answer, "mode": "per_document", "document_id": document_id}

    if not stored_data:
        return {"answer": "No documents uploaded yet.", "mode": "rag"}

    try:
        from genai.rag_chatbot import query_chatbot, store_documents

        store_documents(stored_data)
        answer = query_chatbot(question)
        return {"answer": answer, "mode": "rag"}
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", "dependency")
        return {
            "answer": (
                f"RAG dependency missing: {missing}. "
                "Install required packages in .venv: sentence-transformers faiss-cpu openai"
            ),
            "mode": "rag",
            "error": "missing_dependency",
        }
    except Exception as exc:
        return {
            "answer": f"RAG chat failed: {exc}",
            "mode": "rag",
            "error": "rag_runtime_error",
        }

