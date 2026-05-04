import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Callable, List, Tuple

import pypdfium2 as pdfium
import pytesseract
from PIL import Image
try:
    import pdfplumber
except ImportError:
    pdfplumber = None
try:
    from vision.yolo_detect import extract_regions_as_images
except Exception:
    extract_regions_as_images = None

from app.services.preprocess import preprocess_pil_image

_surya_cache = {}


def _configure_tesseract() -> None:
    """
    Configure tesseract binary path for Windows if PATH is not set.
    Priority:
    1) TESSERACT_CMD env var
    2) Common Windows install locations
    """
    env_value = os.environ.get("TESSERACT_CMD")
    if env_value:
        env_cmd = Path(env_value)
        if env_cmd.exists():
            pytesseract.pytesseract.tesseract_cmd = str(env_cmd)
            return

    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Users\Kushal\AppData\Local\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for candidate in candidates:
        if candidate.exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return


def _ocr_image_tesseract(image: Image.Image) -> List[str]:
    processed = preprocess_pil_image(image)
    raw_text = pytesseract.image_to_string(image, config="--oem 3 --psm 6")
    processed_text = pytesseract.image_to_string(processed, config="--oem 3 --psm 6")
    sparse_text = pytesseract.image_to_string(processed, config="--oem 3 --psm 11")
    return [raw_text, processed_text, sparse_text]


@lru_cache(maxsize=1)
def _easyocr_reader():
    import easyocr  # optional dependency

    langs = os.environ.get("OCR_LANGS", "en").split(",")
    langs = [l.strip() for l in langs if l.strip()]
    return easyocr.Reader(langs, gpu=False)


def _ocr_image_easyocr(image: Image.Image) -> List[str]:
    """
    EasyOCR returns word-level results; we join them into a text blob.
    """
    reader = _easyocr_reader()
    processed = preprocess_pil_image(image)
    results = reader.readtext(
        # EasyOCR prefers numpy array input
        __import__("numpy").array(processed.convert("RGB")),
        detail=0,
        paragraph=True,
    )
    if not results:
        return [""]
    if isinstance(results, list):
        return ["\n".join([str(x).strip() for x in results if str(x).strip()])]
    return [str(results)]


def _ocr_image_surya(image: Image.Image) -> List[str]:
    try:
        from surya.ocr import run_ocr as surya_run_ocr
        from surya.model.detection.segformer import load_det_model, load_det_processor
        from surya.model.recognition.model import load_rec_model
        from surya.model.recognition.processor import load_rec_processor

        if not _surya_cache:
            _surya_cache["det_model"] = load_det_model()
            _surya_cache["det_processor"] = load_det_processor()
            _surya_cache["rec_model"] = load_rec_model()
            _surya_cache["rec_processor"] = load_rec_processor()

        result = surya_run_ocr(
            [image],
            [["en"]],
            _surya_cache["rec_model"],
            _surya_cache["rec_processor"],
            _surya_cache["det_model"],
            _surya_cache["det_processor"],
        )
        lines = [ln.text for ln in (result[0].text_lines or []) if getattr(ln, "text", "").strip()]
        return ["\n".join(lines)]
    except Exception:
        return [""]


def _get_ocr_engines() -> List[tuple[str, Callable[[Image.Image], List[str]]]]:
    """
    Multi-OCR engine registry.

    Enable/disable engines via env var:
      OCR_ENGINES=tesseract,easyocr
    """
    engines_raw = os.environ.get("OCR_ENGINES", "tesseract").lower()
    engine_names = [e.strip() for e in engines_raw.split(",") if e.strip()]
    if not engine_names:
        engine_names = ["tesseract"]

    engines: List[tuple[str, Callable[[Image.Image], List[str]]]] = []
    if "tesseract" in engine_names:
        engines.append(("tesseract", _ocr_image_tesseract))
    if "easyocr" in engine_names:
        try:
            import easyocr  # noqa: F401
        except Exception:
            # If dependency isn't installed, skip gracefully.
            pass
        else:
            engines.append(("easyocr", _ocr_image_easyocr))
    if "surya" in engine_names:
        try:
            import surya  # noqa: F401
        except Exception:
            # If dependency isn't installed, skip gracefully.
            pass
        else:
            engines.append(("surya", _ocr_image_surya))
    return engines


def _ocr_image_multi(image: Image.Image) -> str:
    """
    Runs multiple OCR engines and returns the best-scoring candidate text.
    """
    candidates: List[str] = []
    for _, fn in _get_ocr_engines():
        try:
            candidates.extend(fn(image))
        except Exception:
            continue
    candidates = [c for c in candidates if c is not None]
    if not candidates:
        return ""
    return max(candidates, key=_ocr_quality_score)


def _ocr_quality_score(text: str) -> int:
    lower = text.lower()
    SCORE_KEYWORDS = [
        "invoice",
        "sold by",
        "billing address",
        "total",
        "tax",
        "order number",
        "account",
        "balance",
        "debit",
        "credit",
        "transaction",
        "statement",
        "withdrawal",
        "deposit",
        "neft",
    ]
    keyword_hits = sum(
        1
        for k in SCORE_KEYWORDS
        if k in lower
    )
    amount_hits = len(re.findall(r"\d{1,3}(?:,\d{3})*(?:\.\d{2})", text))
    line_count = len([ln for ln in text.splitlines() if ln.strip()])
    return keyword_hits * 20 + amount_hits * 5 + line_count


def _render_pdf_pages(path: Path) -> List[Image.Image]:
    pdf = pdfium.PdfDocument(str(path))
    pages: List[Image.Image] = []
    try:
        for idx in range(len(pdf)):
            page = pdf[idx]
            bitmap = page.render(scale=2.0)
            pil_image = bitmap.to_pil()
            pages.append(pil_image)
    finally:
        pdf.close()
    return pages


def run_ocr(path: Path) -> Tuple[List[str], str]:
    """
    Returns (page_texts, combined_text).
    Supports image and multi-page PDFs.
    """
    _configure_tesseract()
    suffix = path.suffix.lower()
    page_texts: List[str] = []

    if suffix == ".pdf":
        if pdfplumber is None:
            raise ImportError(
                "pdfplumber is required for PDF text extraction. "
                "Please install it with: pip install pdfplumber"
            )

        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                page_texts.append(page.extract_text(layout=True) or "")

        combined = "\n\n".join(page_texts)
        non_whitespace_chars = len(re.sub(r"\s+", "", combined))
        if non_whitespace_chars >= 50:
            return page_texts, combined

        # For scanned/image-based PDFs, fall back to the existing OCR pipeline.
        page_texts = []
        pages = _render_pdf_pages(path)
        for page_image in pages:
            page_texts.append(_ocr_image_multi(page_image))
    else:
        image = Image.open(path)
        page_texts.append(_ocr_image_multi(image))

    combined = "\n\n".join(page_texts)
    return page_texts, combined


def run_ocr_with_yolo(path: Path) -> Tuple[List[str], str]:
    try:
        from vision.yolo_detect import extract_regions_as_images as local_extract_regions_as_images
        from app.services.preprocess import preprocess_for_table

        regions = local_extract_regions_as_images(str(path))
        if not regions or "line_items_table" not in regions or not regions["line_items_table"]:
            return run_ocr(path)

        first_table_crop = regions["line_items_table"][0]
        preprocessed_table = preprocess_for_table(first_table_crop)
        table_text = _ocr_image_multi(preprocessed_table)

        _, full_page_text = run_ocr(path)
        merged = full_page_text + "\n\n--- TABLE REGION ---\n\n" + table_text
        return [merged], merged
    except Exception:
        return run_ocr(path)

