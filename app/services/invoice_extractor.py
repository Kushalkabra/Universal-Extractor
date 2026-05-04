import os
import re
from pathlib import Path
from typing import Dict, Optional

from app.models import InvoiceData
from app.services.invoice_parsers import apply_subtype_parser
from app.services.table_extractor import extract_line_items
from app.services.preprocess import preprocess_pil_image
try:
    from app.services.coordinate_extractor import extract_fields_from_pdf
except Exception:
    def extract_fields_from_pdf(_pdf_path: Path) -> Dict:
        return {}

STATE_CODE_MAP = {
    "andhra pradesh": "37",
    "arunachal pradesh": "12",
    "assam": "18",
    "bihar": "10",
    "chhattisgarh": "22",
    "goa": "30",
    "gujarat": "24",
    "haryana": "06",
    "himachal pradesh": "02",
    "jharkhand": "20",
    "karnataka": "29",
    "kerala": "32",
    "madhya pradesh": "23",
    "maharashtra": "27",
    "manipur": "14",
    "meghalaya": "17",
    "mizoram": "15",
    "nagaland": "13",
    "odisha": "21",
    "punjab": "03",
    "rajasthan": "08",
    "sikkim": "11",
    "tamil nadu": "33",
    "telangana": "36",
    "tripura": "16",
    "uttar pradesh": "09",
    "uttarakhand": "05",
    "west bengal": "19",
    "delhi": "07",
}


_GSTIN_RX = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]\b", flags=re.I)
_PAN_RX = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", flags=re.I)
_DATE_RX = re.compile(
    r"\b\d{1,2}[-/ ]?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/ ,]?\d{2,4}\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4}\b"
    r"|\b\d{4}[-/ ]?\d{1,2}[-/ ]?\d{1,2}\b",
    flags=re.I,
)
_ID_RX = re.compile(r"^[A-Z0-9][A-Z0-9\-/]{2,40}$", flags=re.I)


def _maybe_improve_invoice_text_with_layoutparser(text: str, image_path: Path) -> str:
    """
    Invoice-only enhancement: for image inputs, optionally use LayoutParser to detect
    text/table regions and re-OCR per region for a more structured text stream.

    This is best-effort and fully optional: if dependencies are missing or anything
    fails, we return the original `text`.
    """
    try:
        if not image_path or not image_path.exists():
            return text
        if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            return text

        from vision.invoice_layout import detect_invoice_layout
        import cv2
        import pytesseract
        from PIL import Image

        regions = detect_invoice_layout(str(image_path))
        tables = list(regions.get("tables") or [])
        texts = list(regions.get("text_blocks") or [])
        ordered_regions = tables + texts
        coords = ordered_regions
        if not coords:
            return text

        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            return text
        h, w = image_bgr.shape[:2]

        def _coord_to_box(c) -> tuple[int, int, int, int] | None:
            x1 = int(max(0, min(w - 1, getattr(c, "x_1", 0))))
            y1 = int(max(0, min(h - 1, getattr(c, "y_1", 0))))
            x2 = int(max(0, min(w, getattr(c, "x_2", w))))
            y2 = int(max(0, min(h, getattr(c, "y_2", h))))
            if x2 <= x1 or y2 <= y1:
                return None
            return x1, y1, x2, y2

        boxes: list[tuple[int, int, int, int]] = []
        for c in coords:
            box = _coord_to_box(c)
            if box:
                boxes.append(box)
        if not boxes:
            return text

        boxes.sort(key=lambda b: (b[1], b[0]))
        out_chunks: list[str] = []
        for (x1, y1, x2, y2) in boxes:
            crop_bgr = image_bgr[y1:y2, x1:x2]
            if crop_bgr.size == 0:
                continue
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(crop_rgb)
            pil_img = preprocess_pil_image(pil_img)
            chunk = pytesseract.image_to_string(pil_img, config="--oem 3 --psm 6").strip()
            if chunk:
                out_chunks.append(chunk)

        merged = "\n\n".join(out_chunks).strip()
        if len(re.sub(r"\s+", "", merged)) >= 80:
            return merged
        return text
    except Exception:
        return text


def _is_valid_gstin(value: object) -> bool:
    return bool(_GSTIN_RX.search(str(value or "").upper()))


def _is_valid_pan(value: object) -> bool:
    return bool(_PAN_RX.search(str(value or "").upper()))


def _is_valid_date(value: object) -> bool:
    s = str(value or "").strip()
    if not s:
        return False
    if "00" in s.replace(" ", "")[:6]:
        return False
    return bool(_DATE_RX.search(s))


def _extract_party_block_by_heading(text: str, heading: str) -> str | None:
    lines = [ln.strip() for ln in text.splitlines()]
    start = -1
    for i, ln in enumerate(lines):
        if re.fullmatch(rf"{heading}\s*:?", ln, flags=re.I):
            start = i + 1
            break
    if start < 0:
        return None
    collected = []
    stop_tokens = (
        "invoice number",
        "order number",
        "invoice date",
        "due date",
        "total due",
        "hrs/qty",
        "service",
        "subtotal",
        "tax",
        "total",
    )
    for ln in lines[start : start + 8]:
        low = ln.lower()
        if not ln:
            if collected:
                break
            continue
        if len(ln) == 1 and ln.isalpha():
            continue
        if any(tok in low for tok in stop_tokens):
            cut = ln
            for tok in stop_tokens:
                pos = low.find(tok)
                if pos > 0:
                    cut = ln[:pos].strip(" ,:-")
                    break
            if cut and len(cut) > 1:
                collected.append(cut)
            break
        collected.append(ln)
    if not collected:
        return None
    return ", ".join(collected)


def _is_valid_doc_id(value: object) -> bool:
    s = str(value or "").strip()
    if not s:
        return False
    if len(s) < 3 or len(s) > 40:
        return False
    if not any(ch.isdigit() for ch in s):
        return False
    if not _ID_RX.match(s.upper()):
        return False
    return True


def _is_valid_total_amount(value: object) -> bool:
    try:
        if value is None:
            return False
        f = float(value)
        return f > 0 and f < 1e9
    except Exception:
        return False


def _is_valid_invoice_type(value: object) -> bool:
    s = str(value or "").strip().lower()
    return s in {"tax invoice", "bill of supply"}


def _is_reasonable_party_name(value: object) -> bool:
    s = str(value or "").strip()
    if not s:
        return False
    if len(s) > 80:
        return False
    low = s.lower()
    if any(k in low for k in ["invoice", "tax", "total", "amount", "gst", "pan", "order", "number", "signature"]):
        return False
    # OCR noise often concatenates; reject if mostly numeric
    digits = sum(ch.isdigit() for ch in s)
    if digits > 4:
        return False
    return True


def _is_valid_place_of_supply(value: object) -> bool:
    s = str(value or "").strip()
    if not s or len(s) > 30:
        return False
    low = s.lower()
    if any(k in low for k in ["tax", "total", "amount", "invoice", "delivery", "supply state"]):
        return False
    if not any(ch.isalpha() for ch in s):
        return False
    return True


def _validate_coordinate_field(field: str, value: object) -> bool:
    if field in {"gst_registration_no"}:
        return _is_valid_gstin(value)
    if field in {"pan_registration_no"}:
        return _is_valid_pan(value)
    if field in {"invoice_number", "order_number"}:
        return _is_valid_doc_id(value)
    if field in {"invoice_date"}:
        return _is_valid_date(value)
    if field in {"total_amount"}:
        return _is_valid_total_amount(value)
    if field in {"invoice_type"}:
        return _is_valid_invoice_type(value)
    if field in {"seller_name", "customer_name"}:
        return _is_reasonable_party_name(value)
    if field in {"place_of_supply"}:
        return _is_valid_place_of_supply(value)
    return value is not None


def _validate_coordinate_line_items(value: object) -> list[dict] | None:
    if not isinstance(value, list) or not value:
        return None
    banned = {"supply state", "delivery and other", "authorised", "signatory"}
    out: list[dict] = []
    for row in value:
        if not isinstance(row, dict):
            continue
        desc = str(row.get("description") or row.get("item") or "").strip()
        if not desc:
            continue
        low = desc.lower()
        if any(b in low for b in banned):
            continue
        if len(desc) > 140:
            continue
        out.append(row)
    if len(out) < 2:
        return None
    return out

def _sanitize_party_address(value: str | None) -> str | None:
    if not value:
        return None
    # Remove PAN/GST lines that often get OCR-appended into address blocks.
    parts = []
    for token in re.split(r",|\n", value):
        t = token.strip()
        if not t:
            continue
        low = t.lower()
        if re.fullmatch(r"[\W_]+", t):
            continue
        if low in {"by", "/ seller", "seller", "ie", "oe", "a"}:
            continue
        if low.endswith("from:") or low in {"bill from", "ship from", "sip from"}:
            continue
        if "pan" in low and "no" in low:
            continue
        if "gst" in low and ("registration" in low or "gstin" in low):
            continue
        parts.append(t)
    out = ", ".join(parts)
    out = re.sub(r"\s+", " ", out).strip(" ,")
    return out or None


def _line_after_label(text: str, label_pattern: str) -> str | None:
    pattern = rf"{label_pattern}\s*:\s*(.+)"
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    value = m.group(1).strip()
    if not value:
        return None
    return value.splitlines()[0].strip()


def _extract_labeled_date(text: str, label_pattern: str) -> str | None:
    date_rx = (
        r"([0-9]{1,2}\s+[A-Za-z]{3,9}\s+[0-9]{2,4}"
        r"|[A-Za-z]{3,9}\s+[0-9]{1,2},?\s+[0-9]{2,4}"
        r"|[0-9]{4}[-/][0-9]{1,2}[-/][0-9]{1,2}(?:\s+[0-9:]{5,8})?"
        r"|[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{2,4})"
    )
    pattern = rf"{label_pattern}\s*:?\s*(?:\n\s*)?{date_rx}"
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(1)).strip()


def _extract_label_value(text: str, label_pattern: str, value_pattern: str) -> str | None:
    m = re.search(
        rf"{label_pattern}\s*:?\s*(?:\n\s*)?({value_pattern})",
        text,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(1)).strip()


def _extract_block_first_line(text: str, start_label: str, stop_labels: list[str]) -> str | None:
    stop = "|".join(stop_labels)
    pattern = rf"(?:{start_label})\s*:?\s*(.+?)(?:{stop}|$)"
    m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    block = m.group(1).strip()
    for ln in block.splitlines():
        cleaned = ln.strip(" -*\"\t ")
        if not cleaned:
            continue
        if cleaned in {":", "=", "-"}:
            continue
        low = cleaned.lower().strip()
        if low.endswith("from:") or low in {"bill from", "ship from", "sip from", "bill to", "ship to", "bill to/ ship to"}:
            continue
        if ("seller" in low or "sold by" in low) and len(low) <= 18:
            continue
        if "address" in cleaned.lower() and len(cleaned) < 30:
            continue
        if re.fullmatch(r"[\W_]+", cleaned):
            continue
        if re.search(r"[A-Za-z]{2,}", cleaned):
            return cleaned
    return None


def _extract_block_text(text: str, start_label: str, stop_labels: list[str]) -> str | None:
    stop = "|".join(stop_labels)
    pattern = rf"(?:{start_label})\s*:?\s*(.+?)(?:{stop}|$)"
    m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None

    lines: list[str] = []
    for raw in m.group(1).splitlines():
        cleaned = raw.strip(" -*\"\t ")
        if not cleaned:
            continue
        if cleaned in {":", "=", "-"}:
            continue
        if re.fullmatch(r"[\W_]+", cleaned):
            continue
        lines.append(cleaned)
    if not lines:
        return None
    return ", ".join(lines)


def _extract_labeled_amount(text: str, labels: list[str]) -> float | None:
    for label in labels:
        pattern = rf"{label}[^\d]{{0,30}}([0-9]{{1,6}}(?:[.,][0-9]{{3}})*(?:\.[0-9]{{1,3}})?)"
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if not m:
            continue
        raw = m.group(1).replace(",", "")
        if raw.count(".") > 1:
            parts = raw.split(".")
            raw = "".join(parts[:-1]) + "." + parts[-1]
        try:
            return float(raw)
        except ValueError:
            continue
    return None


def _extract_labeled_amount_from_line_tail(text: str, labels: list[str]) -> float | None:
    lines = text.splitlines()
    for line in lines:
        lower = line.lower()
        if not any(label.lower() in lower for label in labels):
            continue
        nums = re.findall(r"(\d{1,3}(?:[.,]\d{3})*(?:\.\d{1,2}))", line)
        if not nums:
            continue
        raw = nums[-1].replace(",", "")
        if raw.count(".") > 1:
            parts = raw.split(".")
            raw = "".join(parts[:-1]) + "." + parts[-1]
        try:
            return float(raw)
        except ValueError:
            continue
    return None


def _extract_gst_delivery_fee_amount(text: str) -> float | None:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "gst on delivery fee" not in line.lower():
            continue
        window = " ".join(lines[i:i + 4])
        m = re.search(r"([0-9]+\.[0-9]{1,2})", window)
        if not m:
            continue
        try:
            value = float(m.group(1))
            if value <= 100:
                return value
        except ValueError:
            continue
    return None


def _extract_amount_after_label(text: str, label: str, max_lines: int = 4) -> float | None:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if label.lower() not in line.lower():
            continue
        window = " ".join(lines[i:i + max_lines])
        candidates = re.findall(r"(\d{1,4}(?:\.\d{1,2})?)", window)
        if not candidates:
            continue
        for raw in reversed(candidates):
            try:
                value = float(raw)
                if value > 0:
                    return value
            except ValueError:
                continue
    return None


def _extract_swiggy_invoice_total(text: str) -> float | None:
    lines = text.splitlines()
    fee_idx = -1
    for i, line in enumerate(lines):
        if "fee breakup" in line.lower():
            fee_idx = i
            break
    if fee_idx < 0:
        return None

    for i in range(fee_idx, min(fee_idx + 25, len(lines))):
        if lines[i].strip().lower() != "total":
            continue
        window = " ".join(lines[i:i + 4])
        candidates = re.findall(r"(\d{1,4}(?:\.\d{1,2})?)", window)
        if not candidates:
            continue
        try:
            return float(candidates[-1])
        except ValueError:
            continue
    return None


def _clean_address_block(value: str | None) -> str | None:
    if not value:
        return None
    banned = (
        "registered office",
        "sac code",
        "gstin",
        "service tax",
        "invoice no",
        "fee breakup",
        "cancellation fee",
        "declaration",
        "registration number mentioned",
        "authorized signatory",
        "details of goods transported",
    )
    parts: list[str] = []
    for piece in [p.strip() for p in value.split(",")]:
        if not piece:
            continue
        if re.fullmatch(r"[\W_]+", piece):
            continue
        if any(b in piece.lower() for b in banned):
            continue
        parts.append(piece)
    if not parts:
        return None
    out = ", ".join(parts)
    out = re.sub(r"\s+", " ", out).strip(" ,")
    if len(out) > 280:
        return None
    return out


def _extract_float(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, flags=re.IGNORECASE)
    if not m:
        return None
    val = m.group(1).replace(",", "")
    try:
        return float(val)
    except ValueError:
        return None


def _extract_string(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def _extract_invoice_number(text: str) -> str | None:
    """
    Handle OCR where invoice number is split into two tokens:
    e.g. 'Invoice Number : C48231 4725186521' => 'C482314725186521'
    """
    m2 = re.search(
        r"invoice\s*(?:number|no\.?)\s*[:#]?\s*([A-Z0-9\-\/]{3,})\s+([0-9]{5,})",
        text,
        flags=re.IGNORECASE,
    )
    if m2:
        return (m2.group(1) + m2.group(2)).replace(" ", "")
    m1 = re.search(
        r"invoice\s*(?:number|#|no\.?)\s*[:#]?\s*([A-Z0-9\-\/]{6,})",
        text,
        flags=re.IGNORECASE,
    )
    if m1:
        return m1.group(1).replace(" ", "")
    return None


def _extract_total_gst_summary(text: str) -> float | None:
    """
    For layouts with summary like: 'Total ... 12.81 12.81 538.00'
    combine CGST+SGST when both are visible on/after Total line.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        if ln.lower() != "total":
            continue
        window = " ".join(lines[i : i + 8])
        vals = re.findall(r"\b(\d+\.\d{2})\b", window)
        nums = [float(v) for v in vals if float(v) < 1000]
        if len(nums) >= 3:
            # For this pattern, last is grand total, preceding two are GST sums.
            gst_candidates = nums[-3:-1]
            gst_total = round(sum(gst_candidates), 2)
            if 0 < gst_total < nums[-1]:
                return gst_total
    return None


def _state_to_code(state_name: str | None) -> str | None:
    if not state_name:
        return None
    key = re.sub(r"\s+", " ", state_name.strip().lower())
    return STATE_CODE_MAP.get(key)


def _extract_amount_in_words_text(text: str) -> str | None:
    m_global = re.search(
        r"([A-Za-z][A-Za-z \-]{5,}rupees[A-Za-z \-]{1,}(?:only|oniy|palsa only|paisa only))",
        text,
        flags=re.IGNORECASE,
    )
    if m_global:
        return re.sub(r"\s+", " ", m_global.group(1)).strip()

    lines = [ln.strip(" :\t") for ln in text.splitlines() if ln.strip()]
    for i, ln in enumerate(lines):
        low = ln.lower()
        if ("amount" in low and "words" in low) or low == "words":
            window = " ".join(lines[i : i + 4])
            m = re.search(
                r"([A-Za-z][A-Za-z \-]{8,}(?:only|oniy|palsa only|paisa only))",
                window,
                flags=re.IGNORECASE,
            )
            if m:
                return re.sub(r"\s+", " ", m.group(1)).strip()
    return None


def _extract_total_fallback(text: str) -> float | None:
    """
    OCR can break amount labels on marketplace invoices.
    As a fallback, pick the last plausible 2-decimal amount.
    """
    matches = re.findall(r"(?<!\d)(\d{1,6}(?:[.,]\d{3})*(?:\.\d{2,3}))(?!\d)", text)
    if not matches:
        return None
    nums: list[float] = []
    for val in matches:
        try:
            norm = val.replace(",", "")
            if norm.count(".") > 1:
                parts = norm.split(".")
                norm = "".join(parts[:-1]) + "." + parts[-1]
            f = float(norm)
            if f >= 10:
                nums.append(f)
        except ValueError:
            continue
    if not nums:
        return None
    return max(nums)


def _extract_amount_in_words_value(text: str) -> float | None:
    m = re.search(r"amount in words\s*:?[^\n\r]*[\n\r\s|]*([a-z\s\-]+)\s+only", text, flags=re.IGNORECASE)
    if not m:
        return None

    words = m.group(1).lower().replace("-", " ")
    units = {
        "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
        "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
        "seventy": 70, "eighty": 80, "ninety": 90,
    }
    multipliers = {"hundred": 100, "thousand": 1000, "lakh": 100000}

    current = 0
    total = 0
    for token in words.split():
        if token in units:
            current += units[token]
        elif token == "hundred":
            current *= multipliers[token]
        elif token in ("thousand", "lakh"):
            total += current * multipliers[token]
            current = 0
    total += current
    return float(total) if total > 0 else None


def _extract_tax_from_total_line(text: str) -> float | None:
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        lower = line.lower()
        if "total" not in lower and "fotal" not in lower:
            continue
        window = " ".join(lines[idx: idx + 3])
        vals = re.findall(r"(\d{1,3}(?:[.,]\d{3})*(?:\.\d{2}))", window)
        if not vals:
            continue
        parsed: list[float] = []
        for raw in vals:
            norm = raw.replace(",", "")
            if norm.count(".") > 1:
                parts = norm.split(".")
                norm = "".join(parts[:-1]) + "." + parts[-1]
            try:
                parsed.append(float(norm))
            except ValueError:
                continue
        if parsed:
            return min(parsed)
    return None


def parse_invoice(text: str, subtype: Optional[str] = None, pdf_path: Optional[Path] = None) -> Dict:
    if pdf_path is not None and pdf_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
        text = _maybe_improve_invoice_text_with_layoutparser(text, pdf_path)

    coord_seed: Dict = {}
    coord_success_count = 0
    if pdf_path is not None:
        try:
            coord_seed = extract_fields_from_pdf(pdf_path) or {}
        except Exception:
            coord_seed = {}
        coord_success_count = sum(
            1
            for field, value in coord_seed.items()
            if value is not None and not (isinstance(value, str) and not value.strip()) and _validate_coordinate_field(field, value)
        )

    invoice_number = _extract_invoice_number(text)
    invoice_date = _extract_labeled_date(text, "invoice date") or _extract_labeled_date(text, "bill of supply date") or _extract_string(
        r"invoice\s*[:\s]*([0-9]{1,2}-[A-Za-z]{3}-[0-9]{4})",
        text,
    ) or _extract_string(
        r"order delivered at[:\s]*([0-9\/\-. ,APMapm]+)",
        text,
    )
    due_date = _extract_labeled_date(text, "due date")

    vendor_name = _extract_block_first_line(
        text,
        "sold by",
        [
            "billing address",
            "shipping address",
            "pan no",
            "gst registration",
            "order number",
            "invoice to",
            "order id",
            "sr.no",
            "terms",
            "invoice number",
        ],
    ) or _extract_block_first_line(
        text,
        "ordered from",
        ["item name", "quantity", "price", "invoice for", "invoice no", "delivery service provider"],
    ) or _extract_block_first_line(
        text,
        r"bill from|ship from|billed from|shipped from",
        ["gstin", "gross", "qty", "total", "bill of supply", "declaration", "authorized signatory"],
    ) or _line_after_label(text, r"vendor") or _line_after_label(text, r"seller") or _extract_party_block_by_heading(text, "from")

    customer_name = _extract_string(
        r"thanks for choosing swiggy,\s*([A-Za-z ]+)!",
        text,
    ) or _extract_block_first_line(
        text,
        "billing address",
        ["shipping address", "state/ut code", "place of supply", "order number", "invoice number"],
    ) or _extract_block_first_line(
        text,
        "customer name",
        ["delivery service provider", "invoice no", "delivery address", "registered office"],
    ) or _extract_block_first_line(
        text,
        "delivery to",
        ["order placed at", "order delivered at", "order status", "ordered from", "item name"],
    ) or _extract_block_first_line(
        text,
        r"bill to\s*/\s*ship to|billed to|shipped to",
        ["customer type", "bill from", "ship from", "gross", "qty", "total", "declaration", "authorized signatory"],
    ) or _extract_string(r"name\s*[:\s]*([A-Za-z][A-Za-z .'-]{1,60})", text) or _line_after_label(text, r"bill to") or _line_after_label(text, r"customer") or _line_after_label(text, r"client") or _extract_party_block_by_heading(text, "to")

    if customer_name and vendor_name and customer_name.lower() == vendor_name.lower():
        shipping_name = _extract_block_first_line(
            text,
            "shipping address",
            ["state/ut code", "place of supply", "order number", "invoice number"],
        )
        if shipping_name:
            customer_name = shipping_name

    subtotal = _extract_labeled_amount(text, ["item total", "subtotal", "net amount", "taxable value"])
    tax = _extract_total_gst_summary(text) or _extract_gst_delivery_fee_amount(text) or _extract_labeled_amount_from_line_tail(text, ["gst on delivery fee"]) or _extract_float(
        r"(?:igst|cgst|sgst)[^\d]{0,12}([0-9,]+(?:\.[0-9]{2}))",
        text,
    ) or _extract_float(r"tax[:\s$%]*([0-9,]+(?:\.[0-9]{2}))", text) or _extract_tax_from_total_line(text)
    total_amount = (
        _extract_swiggy_invoice_total(text)
        if "invoice for swiggy charges" in text.lower()
        else None
    ) or (
        _extract_labeled_amount(text, ["grand total", "total amount", "amount payable", "total due"])
        or _extract_float(r"(?:total amount|total due|grand total|amount payable)[:\s$]*([0-9,]+(?:\.[0-9]{1,2})?)", text)
        or _extract_labeled_amount_from_line_tail(text, ["total"])
        or _extract_amount_in_words_value(text)
        or _extract_total_fallback(text)
    )

    # Hybrid extraction (invoice-only) for key fields.
    # Best-effort + backward compatible: if hybrid fails, we keep existing heuristics.
    inv_score = 0.0
    total_score = 0.0
    seller_score = 0.0
    date_score = 0.0
    order_score = 0.0
    gst_score = 0.0

    def _distance_from_label(context: str, labels: list[str], value: object) -> float | None:
        """
        Approximate 'distance from label' using OCR text positions.
        Returns minimum character distance between a label match and a value match.
        """
        if not context or value is None:
            return None
        ctx = context.lower()
        label_positions = []
        for lab in labels:
            lab_l = lab.lower()
            for m in re.finditer(re.escape(lab_l), ctx):
                label_positions.append(m.start())
        if not label_positions:
            return None

        value_str = str(value).strip()
        if not value_str:
            return None

        # For numeric totals, try matching both plain and comma-formatted variants.
        value_positions = []
        candidates = {value_str.lower()}
        try:
            f = float(str(value_str).replace(",", ""))
            candidates.add(f"{f:.2f}")
        except Exception:
            pass

        for cand in candidates:
            for m in re.finditer(re.escape(cand.lower()), ctx):
                value_positions.append(m.start())

        if not value_positions:
            return None

        return float(min(abs(lp - vp) for lp in label_positions for vp in value_positions))

    try:
        from extractors.invoice_hybrid import (
            extract_invoice_number_regex,
            extract_total_amount_regex,
            select_best,
        )

        # invoice_number
        inv_candidates = []
        regex_inv = extract_invoice_number_regex(text)
        if regex_inv:
            inv_candidates.append({"value": regex_inv, "source": "regex"})
        coord_inv = coord_seed.get("invoice_number") if coord_seed else None
        if coord_inv:
            inv_candidates.append(
                {
                    "value": coord_inv,
                    "source": "coordinate",
                    "distance": _distance_from_label(text, ["invoice no", "invoice number", "invoice #"], coord_inv),
                }
            )
        best_inv, inv_score = select_best(inv_candidates, text)
        if best_inv:
            invoice_number = best_inv

        # total_amount
        total_candidates = []
        regex_total = extract_total_amount_regex(text)
        if regex_total is not None:
            total_candidates.append({"value": float(regex_total), "source": "regex"})
        coord_total = coord_seed.get("total_amount") if coord_seed else None
        if coord_total is not None:
            total_candidates.append(
                {
                    "value": coord_total,
                    "source": "coordinate",
                    "distance": _distance_from_label(
                        text,
                        ["grand total", "total amount", "amount payable", "total due", "total"],
                        coord_total,
                    ),
                }
            )
        best_total, total_score = select_best(total_candidates, text)
        if best_total is not None:
            total_amount = best_total

        # seller_name (vendor_name)
        seller_candidates = []
        coord_seller = coord_seed.get("seller_name") if coord_seed else None
        if coord_seller:
            seller_candidates.append(
                {
                    "value": coord_seller,
                    "source": "coordinate",
                    "distance": _distance_from_label(text, ["sold by", "bill from", "seller"], coord_seller),
                }
            )
        best_seller, seller_score = select_best(seller_candidates, text)
        if best_seller:
            vendor_name = best_seller

        # invoice_date
        date_candidates = []
        coord_date = coord_seed.get("invoice_date") if coord_seed else None
        if coord_date:
            date_candidates.append(
                {
                    "value": coord_date,
                    "source": "coordinate",
                    "distance": _distance_from_label(text, ["invoice date", "date of invoice", "date"], coord_date),
                }
            )
        best_date, date_score = select_best(date_candidates, text)
        if best_date:
            invoice_date = best_date
    except Exception:
        inv_score = total_score = seller_score = date_score = order_score = gst_score = 0.0

    billing_address = _extract_block_text(
        text,
        r"bill to\s*/\s*ship to|billed to|bill to",
        ["customer type", "bill from", "ship from", "gross", "qty", "total", "bill of supply"],
    ) or _extract_string(
        r"address\s*[:\s]*([A-Za-z0-9, .'\-\/]+?)\s*(?:date|pin\s*code|state|place of|supply)",
        text,
    ) or _extract_block_text(
        text,
        "billing address",
        ["shipping address", "place of supply", "order number", "invoice number"],
    ) or _extract_block_text(
        text,
        "delivery address",
        ["registered office", "fee breakup", "invoice no", "service tax", "gstin"],
    ) or _extract_block_text(
        text,
        "delivery to",
        ["order placed at", "order delivered at", "order status", "ordered from", "item name"],
    )
    billing_address = _clean_address_block(billing_address)
    shipping_address = _extract_block_text(
        text,
        r"shipped to|ship to",
        ["gross", "taxable", "igst", "total", "details of goods transported", "declaration"],
    ) or _extract_block_text(
        text,
        "shipping address",
        ["state/ut code", "place of supply", "order number", "invoice number"],
    ) or _extract_block_text(
        text,
        "delivery address",
        ["registered office", "fee breakup", "invoice no", "service tax", "gstin"],
    )
    shipping_address = _clean_address_block(shipping_address)
    seller_info = _extract_block_text(
        text,
        r"bill from|ship from|billed from|shipped from",
        ["gstin", "gross", "qty", "total", "bill of supply", "declaration"],
    ) or _extract_block_text(
        text,
        "sold by",
        [
            "billing address",
            "shipping address",
            "pan no",
            "gst registration",
            "order number",
            "invoice to",
            "order id",
            "sr.no",
            "terms",
            "invoice number",
        ],
    ) or _extract_block_text(
        text,
        "delivery service provider",
        ["invoice no", "service tax", "registered office", "delivery address"],
    ) or _extract_block_text(
        text,
        "ordered from",
        ["item name", "quantity", "price", "invoice for", "invoice no"],
    )
    seller_pan = _extract_string(r"pan(?:\s*no)?[:\s]*([A-Z0-9]{10})", text)
    seller_gst = _extract_string(r"(?:gst\s*registration\s*no|gstin(?:\s*number)?)[:\s]*([A-Z0-9]{10,16})", text)
    fssai_license = _extract_string(r"fssai\s*license(?:\s*number|\s*no)?[:\s]*([A-Z0-9\-]{8,20})", text)
    cin = _extract_string(r"cin[:\s]*([A-Z0-9]{10,30})", text)
    order_number = _extract_string(r"order\s*(?:number|no|id)[:\s#]*([0-9\-]+)", text)
    order_date = _extract_labeled_date(text, "order date") or _extract_labeled_date(text, "invoice") or _extract_string(
        r"order placed at[:\s]*([0-9\/\-. ,APMapm]+)",
        text,
    )
    if not order_date and invoice_date:
        order_date = invoice_date
    invoice_details = _extract_string(r"invoice\s*details?[:\s]*([A-Z0-9\-\/]+)", text)
    place_of_supply = _extract_string(r"place\s*of\s*supply[:\s]*([A-Za-z ]{2,})", text)
    if not place_of_supply:
        place_of_supply = _extract_label_value(text, r"place\s*of\s*supply", r"[A-Za-z ]{2,}")
    place_of_delivery = _extract_string(r"place\s*of\s*delivery[:\s]*([A-Za-z ]+)", text)
    billing_state_code = _extract_string(
        r"billing\s*address.*?state\/?ut\s*code[:\s]*([0-9]{1,2})",
        text,
    ) or _extract_string(r"state\/?ut\s*code[:\s]*([0-9]{1,2})", text)
    shipping_state_code = _extract_string(
        r"shipping\s*address.*?state\/?ut\s*code[:\s]*([0-9]{1,2})",
        text,
    ) or _extract_string(r"state\/?ut\s*code[:\s]*([0-9]{1,2})", text)
    state_name = _extract_label_value(text, r"\bstate\b", r"[A-Za-z ]{2,}")
    if not place_of_supply:
        place_of_supply = state_name
    if not billing_state_code:
        billing_state_code = _state_to_code(place_of_supply) or _state_to_code(state_name)
    if not shipping_state_code:
        shipping_state_code = billing_state_code
    reverse_charge = _extract_string(
        r"reverse charge\s*[-:]\s*(yes|no)",
        text,
    )
    amount_in_words = _extract_string(r"amount\s*in\s*words[:\s]*([A-Za-z \-]+only)", text)
    if not amount_in_words:
        amount_in_words = _extract_label_value(text, r"amount\s*in\s*words", r"[A-Za-z \-]{8,}only")
    if not amount_in_words:
        amount_in_words = _extract_amount_in_words_text(text)

    # Hybrid extraction for additional structured fields with stable label/value patterns.
    try:
        from extractors.invoice_hybrid import select_best

        # order_number
        order_candidates = []
        if order_number:
            order_candidates.append({"value": order_number, "source": "regex"})
        coord_order = coord_seed.get("order_number") if coord_seed else None
        if coord_order:
            order_candidates.append(
                {
                    "value": coord_order,
                    "source": "coordinate",
                    "distance": _distance_from_label(text, ["order number", "order no", "order id"], coord_order),
                }
            )
        best_order, order_score = select_best(order_candidates, text)
        if best_order:
            order_number = str(best_order).strip()

        # gst_registration_no
        gst_candidates = []
        if seller_gst:
            gst_candidates.append({"value": seller_gst, "source": "regex"})
        coord_gst = coord_seed.get("gst_registration_no") if coord_seed else None
        if coord_gst:
            gst_candidates.append(
                {
                    "value": coord_gst,
                    "source": "coordinate",
                    "distance": _distance_from_label(text, ["gstin", "gst registration no", "gst registration"], coord_gst),
                }
            )
        best_gst, gst_score = select_best(gst_candidates, text)
        if best_gst:
            seller_gst = str(best_gst).strip()
    except Exception:
        order_score = 0.0
        gst_score = 0.0

    data = InvoiceData(
        invoice_number=invoice_number,
        invoice_date=invoice_date,
        due_date=due_date,
        vendor_name=vendor_name,
        customer_name=customer_name,
        subtotal=subtotal,
        tax=tax,
        total_amount=total_amount,
        currency=_extract_string(r"\b(usd|eur|inr|gbp|cad|aud)\b", text),
    )
    payload = data.model_dump()
    payload.update(
        {
            "document_subtype": subtype or "invoice_generic",
            "billing_address": billing_address,
            "shipping_address": shipping_address,
            "invoice_type": _extract_string(r"(tax invoice\/bill of supply\/cash memo|tax invoice|invoice)", text),
            "order_number": order_number,
            "order_date": order_date,
            "invoice_details": invoice_details,
            "seller_info": seller_info,
            "seller_pan": seller_pan,
            "seller_gst": seller_gst,
            "fssai_license": fssai_license,
            "cin": cin,
            "billing_state_code": billing_state_code,
            "shipping_state_code": shipping_state_code,
            "place_of_supply": place_of_supply,
            "place_of_delivery": place_of_delivery,
            "reverse_charge": reverse_charge,
            "amount_in_words": amount_in_words,
            "seller_name": vendor_name,
            "seller_address": seller_info,
            "total_tax": tax,
            "pan_registration_no": seller_pan,
            "gst_registration_no": seller_gst,
        }
    )
    # Optional confidence scores for explainability (backward compatible).
    if inv_score:
        payload["invoice_number_confidence"] = float(inv_score)
    if total_score:
        payload["total_amount_confidence"] = float(total_score)
    if seller_score:
        payload["seller_name_confidence"] = float(seller_score)
    if date_score:
        payload["invoice_date_confidence"] = float(date_score)
    if order_score:
        payload["order_number_confidence"] = float(order_score)
    if gst_score:
        payload["gst_registration_no_confidence"] = float(gst_score)
    if coord_seed:
        # Hybrid extraction may already have selected a best candidate. For these key fields,
        # avoid blindly overriding with coordinate values later in the pipeline.
        hybrid_locked_fields = {
            "invoice_number",
            "invoice_date",
            "total_amount",
            "seller_name",
            "order_number",
            "gst_registration_no",
        }
        coordinate_override_fields = {
            "invoice_number",
            "invoice_date",
            "order_number",
            "gst_registration_no",
            "pan_registration_no",
            "place_of_supply",
            "total_amount",
            "customer_name",
            "seller_name",
            "invoice_type",
        }
        for field, value in coord_seed.items():
            if field in coordinate_override_fields and _validate_coordinate_field(field, value):
                if field in hybrid_locked_fields and payload.get(field) not in (None, "", []):
                    continue
                if field == "order_number":
                    existing_order = str(payload.get("order_number") or "").strip()
                    existing_invoice = str(payload.get("invoice_number") or "").strip()
                    coord_order = str(value or "").strip()
                    if existing_order and existing_order != existing_invoice and coord_order == existing_invoice:
                        continue
                payload[field] = value

    def _normalize_line_item_amount(row: dict) -> float | None:
        def _to_float(v):
            if v is None:
                return None
            s = str(v).strip()
            if not s:
                return None
            s = s.replace("₹", "").replace("$", "").replace("Rs.", "").replace("Rs", "")
            s = re.sub(r"[,\s]+", "", s)
            m = re.search(r"(\d+(?:\.\d+)?)", s)
            if not m:
                return None
            try:
                return float(m.group(1))
            except Exception:
                return None

        for k in ["amount", "total", "net_amount", "net", "line_total", "subtotal", "sub_total"]:
            if k in row:
                f = _to_float(row.get(k))
                if f is not None:
                    return f
        return None

    def _is_charge_like_row(row: dict) -> bool:
        desc = str(row.get("description") or row.get("item") or row.get("service") or "").strip().lower()
        if not desc:
            return False
        charge_tokens = [
            "packaging",
            "delivery",
            "platform fee",
            "service fee",
            "handling",
            "convenience",
            "shipping",
            "courier",
            "other charge",
            "charge",
            "fee",
        ]
        return any(t in desc for t in charge_tokens)

    def _line_items_quality(items: list[dict], total_amount_value: object | None) -> float:
        if not items:
            return 0.0
        banned = ["bill to", "ship to", "billed", "invoice date", "due date", "total due", "address", "gstin", "pan", "consignor", "consignee"]
        good = 0
        amt_sum = 0.0
        amt_count = 0
        bad = 0
        structured = 0
        unstructured = 0
        for r in items:
            desc = str(r.get("description") or r.get("item") or r.get("service") or "").strip()
            low = desc.lower()
            if not desc or len(desc) < 3:
                bad += 1
                continue
            if any(t in low for t in banned):
                bad += 1
                continue
            if not any(ch.isalpha() for ch in desc):
                bad += 1
                continue
            amt = _normalize_line_item_amount(r)
            if amt is None or amt <= 0:
                bad += 1
                continue
            if amt > 1_000_000:
                bad += 1
                continue
            amt_sum += float(amt)
            amt_count += 1
            good += 1
            has_structure = any(
                (k in r and r.get(k) not in (None, "", []))
                for k in ["quantity", "qty", "price", "unit_price", "net_amount", "tax_amount", "tax_rate"]
            )
            if has_structure:
                structured += 1
            else:
                unstructured += 1

        if good == 0:
            return 0.0

        base = good * 2.0 + amt_count * 0.5 - bad * 1.5
        base += structured * 0.75
        base -= unstructured * 0.5

        # Consistency check vs extracted invoice total (if present).
        try:
            tot = float(total_amount_value) if total_amount_value is not None else None
        except Exception:
            tot = None
        if tot and tot > 0 and amt_sum > 0:
            ratio = amt_sum / tot
            # Perfect if within 15%; degrade smoothly if farther away.
            if 0.85 <= ratio <= 1.15:
                base += 3.0
            elif 0.5 <= ratio <= 1.5:
                base += 1.0
            else:
                # Don't hard-penalize mismatch: total_amount can be corrected later
                # by subtype-specific overrides, and invoice discounts/fees may differ.
                base += 0.0
        return base

    camelot_line_items: list[dict] | None = None
    if pdf_path is not None and pdf_path.suffix.lower() == ".pdf":
        try:
            from extractors.invoice_table_extractor import extract_invoice_tables

            table_groups = extract_invoice_tables(str(pdf_path))
            flattened: list[dict] = []
            for group in table_groups or []:
                if isinstance(group, list):
                    flattened.extend([row for row in group if isinstance(row, dict)])
            if flattened:
                camelot_line_items = flattened
        except Exception:
            camelot_line_items = None

    fallback_items = extract_line_items(text, payload.get("document_subtype") or (subtype or "invoice_generic")) or []

    chosen_items = fallback_items
    chosen_source = "fallback"
    chosen_score = _line_items_quality(fallback_items, total_amount)

    if camelot_line_items is not None:
        camelot_score = _line_items_quality(camelot_line_items, total_amount)
        # Accept Camelot only if it looks meaningfully better and non-trivial.
        if camelot_line_items and camelot_score >= max(2.5, chosen_score + 1.0):
            chosen_items = camelot_line_items
            chosen_source = "camelot"
            chosen_score = camelot_score
        else:
            chosen_source = "camelot_rejected" if camelot_line_items else "camelot_empty"

    payload["line_items"] = chosen_items or []
    payload["line_items_source"] = chosen_source
    payload["line_items_confidence"] = float(max(0.0, min(1.0, chosen_score / 10.0)))

    # Optional policy: move fee/charge rows out of line_items.
    split_charges = os.environ.get("INVOICE_SPLIT_CHARGES", "1").strip().lower() in {"1", "true", "yes"}
    if split_charges and payload.get("line_items"):
        regular_items: list[dict] = []
        charge_items: list[dict] = []
        for row in payload["line_items"]:
            if isinstance(row, dict) and _is_charge_like_row(row):
                charge_items.append(row)
            else:
                regular_items.append(row)
        payload["line_items"] = regular_items
        if charge_items:
            payload["charges"] = charge_items

    _apply_subtype_overrides(
        payload,
        text,
        subtype or "invoice_generic",
        pdf_path=pdf_path,
        coordinate_success_count=coord_success_count,
    )
    payload["seller_address"] = _sanitize_party_address(payload.get("seller_address"))
    payload["shipping_address"] = _sanitize_party_address(payload.get("shipping_address"))
    payload["billing_address"] = _sanitize_party_address(payload.get("billing_address"))
    payload["seller_info"] = _sanitize_party_address(payload.get("seller_info"))
    if not payload.get("seller_name") and payload.get("seller_info"):
        payload["seller_name"] = str(payload["seller_info"]).split(",")[0].strip()
        payload["vendor_name"] = payload["seller_name"]
    if payload.get("seller_name") in {"By", "/ Seller", "Seller"} and payload.get("seller_info"):
        payload["seller_name"] = str(payload["seller_info"]).split(",")[0].strip()
        payload["vendor_name"] = payload["seller_name"]
    if not payload.get("customer_name") and payload.get("billing_address"):
        payload["customer_name"] = str(payload["billing_address"]).split(",")[0].strip()
    if not payload.get("billing_address") and payload.get("shipping_address"):
        payload["billing_address"] = payload["shipping_address"]

    # Required field completeness + quality warnings for downstream consumers/export.
    quality_warnings: list[str] = []
    if not payload.get("invoice_number"):
        quality_warnings.append("Missing invoice_number")
    if not payload.get("invoice_date"):
        quality_warnings.append("Missing invoice_date")
    if payload.get("total_amount") in (None, "", 0):
        quality_warnings.append("Missing total_amount")

    if not payload.get("seller_name"):
        # Last-resort seller inference from seller_info/address.
        seller_fallback = str(payload.get("seller_info") or payload.get("seller_address") or "").split(",")[0].strip()
        if seller_fallback:
            payload["seller_name"] = seller_fallback
            payload["vendor_name"] = seller_fallback
        else:
            quality_warnings.append("Missing seller_name")

    if not (payload.get("line_items") or payload.get("charges")):
        quality_warnings.append("No invoice rows extracted")
    if payload.get("line_items_confidence", 0) < 0.2:
        quality_warnings.append("Low line_items_confidence")

    if quality_warnings:
        payload["quality_warnings"] = quality_warnings
    return payload


def _apply_subtype_overrides(
    payload: Dict,
    text: str,
    subtype: str,
    pdf_path: Optional[Path] = None,
    coordinate_success_count: int = 0,
) -> None:
    if pdf_path is not None and coordinate_success_count > 5:
        # Keep subtype overrides enabled when critical fields are still missing.
        critical_missing = any(
            payload.get(k) in (None, "", [])
            for k in ["seller_name", "invoice_number", "invoice_date", "total_amount"]
        )
        if not critical_missing:
            return
    apply_subtype_parser(
        payload=payload,
        text=text,
        subtype=subtype,
        helpers={
            "extract_string": _extract_string,
            "extract_labeled_amount": _extract_labeled_amount,
            "extract_swiggy_invoice_total": _extract_swiggy_invoice_total,
            "extract_gst_delivery_fee_amount": _extract_gst_delivery_fee_amount,
        },
    )

