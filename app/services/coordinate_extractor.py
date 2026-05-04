import os
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict

import pdfplumber

FIELD_LABELS = {
    "invoice_number": ["invoice no", "invoice number", "invoice #"],
    "invoice_date": ["invoice date", "date of invoice"],
    "order_number": ["order id", "order no", "order number"],
    "gst_registration_no": ["gstin", "gst registration no"],
    "pan_registration_no": ["pan", "pan no"],
    "place_of_supply": ["place of supply"],
    "total_amount": ["grand total", "total amount", "amount payable", "total due"],
    "customer_name": ["bill to", "billed to"],
    "seller_name": ["sold by", "bill from", "seller"],
}

TABLE_KEYWORDS = [
    "description",
    "item",
    "particulars",
    "qty",
    "price",
    "amount",
    "total",
]

DEBUG_COORD_EXTRACTOR = os.environ.get("DEBUG_COORD_EXTRACTOR", "").strip().lower() in {"1", "true", "yes"}


def normalize_text(text: str) -> str:
    normalized = (text or "").replace("₹", "")
    if "3o" in normalized.lower():
        normalized = re.sub(r"(?i)o", "0", normalized)
    return normalized


def is_similar(a: str, b: str) -> bool:
    return SequenceMatcher(None, a, b).ratio() > 0.8


def _is_skip_word(value: str) -> bool:
    token = (value or "").strip()
    if not token:
        return True
    if bool(re.fullmatch(r"[\W_]+", token)):
        return True
    return token.lower() in {"rs", "inr"}


def _collect_consecutive_words(
    candidates: list[dict],
    y_tolerance: float = 10.0,
    max_x_span: float = 120.0,
) -> str | None:
    if not candidates:
        return None
    candidates_sorted = sorted(candidates, key=lambda w: (w["x0"], w["y0"]))
    first = candidates_sorted[0]
    collected = [first["text"]]
    first_x0 = first["x0"]
    prev_x1 = first["x1"]
    baseline_y0 = first["y0"]
    for word in candidates_sorted[1:]:
        if abs(word["y0"] - baseline_y0) >= y_tolerance:
            continue
        if word["x0"] > first_x0 + max_x_span:
            continue
        if word["x0"] <= prev_x1 + 60:
            collected.append(word["text"])
            prev_x1 = word["x1"]
    value = " ".join(collected).strip()
    return value or None


def extract_largest_amount(text: str) -> float | None:
    nums = re.findall(r"\d{1,3}(?:,\d{3})*\.\d{2}", normalize_text(text))
    parsed = [float(n.replace(",", "")) for n in nums]
    return max(parsed) if parsed else None


def _extract_date_value(text: str) -> str | None:
    s = normalize_text(text)
    patterns = [
        r"\b\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}\b",
        r"\b\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2}\b",
        r"\b\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}\b",
    ]
    for pat in patterns:
        m = re.search(pat, s, flags=re.I)
        if m:
            return re.sub(r"\s+", " ", m.group(0)).strip()
    return None


def _extract_total_amount_value(text: str) -> float | None:
    s = normalize_text(text)
    if len(s) > 120:
        return None
    nums = re.findall(r"\d{1,3}(?:,\d{3})*\.\d{2}", s)
    if not nums:
        return None
    vals = [float(n.replace(",", "")) for n in nums]
    if len(vals) > 6:
        return None
    candidates = [v for v in vals if v >= 10.0]
    if not candidates:
        return None
    return max(candidates)


def _extract_valid_gstin(value: str) -> str | None:
    match = re.search(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]\b", (value or "").upper())
    return match.group(0) if match else None


def _extract_valid_pan(value: str) -> str | None:
    match = re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", (value or "").upper())
    return match.group(0) if match else None


def _extract_valid_doc_number(value: str) -> str | None:
    candidates = re.findall(r"\b[A-Z0-9][A-Z0-9\-/]{5,30}\b", (value or "").upper())
    ranked = [c for c in candidates if any(ch.isdigit() for ch in c)]
    if not ranked:
        return None
    ranked.sort(key=len, reverse=True)
    return ranked[0]


def _clean_party_name(value: str) -> str | None:
    text = re.sub(r"\s+", " ", (value or "")).strip(" ,:;|-")
    if not text:
        return None
    if len(text) > 80:
        return None
    tokens = text.split()
    if len(tokens) > 8:
        return None
    if sum(ch.isdigit() for ch in text) > 4:
        return None
    banned = {
        "address",
        "gst",
        "invoice",
        "number",
        "igst",
        "sgst",
        "cgst",
        "tax",
        "total",
        "amount",
        "authorised",
        "signatory",
    }
    if any(t.lower() in banned for t in tokens):
        return None
    return text


def _clean_place_of_supply(value: str) -> str | None:
    text = re.sub(r"\s+", " ", (value or "")).strip(" ,:;|-")
    if not text:
        return None
    if len(text) > 40:
        return None
    tokens = text.split()
    if len(tokens) > 4:
        return None
    if any(any(ch.isdigit() for ch in tok) for tok in tokens):
        return None
    return text


def _extract_fields_from_page(page) -> Dict:
    result: Dict = {}

    words = page.extract_words() or []
    normalized_words = []
    for word in words:
        text = normalize_text(str(word.get("text", "")).strip())
        if not text:
            continue
        normalized_words.append(
            {
                "text": text,
                "lower": text.lower(),
                "x0": float(word.get("x0", 0.0)),
                "y0": float(word.get("y0", 0.0)),
                "x1": float(word.get("x1", 0.0)),
                "y1": float(word.get("y1", 0.0)),
            }
        )

    if len(normalized_words) >= 2:
        for i in range(0, len(normalized_words) - 1):
            if (
                normalized_words[i]["lower"] == "tax"
                and normalized_words[i + 1]["lower"] == "invoice"
            ):
                result["invoice_type"] = "Tax Invoice"
                break
    if "invoice_type" not in result and len(normalized_words) >= 3:
        for i in range(0, len(normalized_words) - 2):
            if (
                normalized_words[i]["lower"] == "bill"
                and normalized_words[i + 1]["lower"] == "of"
                and normalized_words[i + 2]["lower"] == "supply"
            ):
                result["invoice_type"] = "Bill of Supply"
                break

    for field_name, labels in FIELD_LABELS.items():
        field_value = None
        for label in labels:
            label_parts = label.split()
            n = len(label_parts)
            if n == 0 or len(normalized_words) < n:
                continue

            anchor = None
            for i in range(0, len(normalized_words) - n + 1):
                window = normalized_words[i : i + n]
                window_text = " ".join(w["lower"] for w in window)
                if label in window_text or is_similar(window_text, label):
                    anchor = window[-1]
                    break
            if anchor is None:
                continue

            line_height = max(1.0, abs(anchor["y1"] - anchor["y0"]))
            same_line_tolerance = line_height * 0.8
            vertical_range = line_height * 3
            horizontal_range = line_height * 5

            same_line_candidates = [
                w
                for w in normalized_words
                if w["x0"] > anchor["x1"]
                and abs(w["y0"] - anchor["y0"]) < same_line_tolerance
                and not _is_skip_word(w["text"])
            ]
            if same_line_candidates:
                same_line_candidates.sort(key=lambda w: (w["x0"] - anchor["x1"], w["y0"]))
                field_value = _collect_consecutive_words(
                    same_line_candidates,
                    y_tolerance=same_line_tolerance,
                    max_x_span=max(120.0, horizontal_range * 2),
                )
            else:
                next_line_candidates = [
                    w
                    for w in normalized_words
                    if abs(w["x0"] - anchor["x0"]) < horizontal_range
                    and w["y0"] > anchor["y1"]
                    and w["y0"] < anchor["y1"] + vertical_range
                    and not _is_skip_word(w["text"])
                ]
                if next_line_candidates:
                    next_line_candidates.sort(key=lambda w: (w["y0"], w["x0"]))
                    field_value = _collect_consecutive_words(
                        next_line_candidates,
                        y_tolerance=same_line_tolerance,
                        max_x_span=max(120.0, horizontal_range * 2),
                    )
                else:
                    multi_line_candidates = [
                        w
                        for w in normalized_words
                        if abs(w["x0"] - anchor["x0"]) < horizontal_range
                        and w["y0"] > anchor["y1"]
                        and w["y0"] < anchor["y1"] + (vertical_range * 2)
                        and not _is_skip_word(w["text"])
                    ]
                    if multi_line_candidates:
                        multi_line_candidates.sort(key=lambda w: (w["y0"], w["x0"]))
                        field_value = _collect_consecutive_words(
                            multi_line_candidates,
                            y_tolerance=max(same_line_tolerance, line_height * 1.5),
                            max_x_span=max(120.0, horizontal_range * 3),
                        )

            if field_value is not None:
                if DEBUG_COORD_EXTRACTOR:
                    print("Field:", field_name, "Value:", field_value)
                break

        if field_value is None:
            continue
        if field_name == "invoice_date":
            date_value = _extract_date_value(field_value)
            if date_value is not None:
                result[field_name] = date_value
        elif field_name == "total_amount":
            amount = _extract_total_amount_value(field_value)
            if amount is not None:
                result[field_name] = amount
        elif field_name == "gst_registration_no":
            gstin = _extract_valid_gstin(field_value)
            if gstin is not None:
                result[field_name] = gstin
        elif field_name == "pan_registration_no":
            pan = _extract_valid_pan(field_value)
            if pan is not None:
                result[field_name] = pan
        elif field_name in {"invoice_number", "order_number"}:
            doc_num = _extract_valid_doc_number(field_value)
            if doc_num is not None:
                result[field_name] = doc_num
        elif field_name in {"seller_name", "customer_name"}:
            cleaned_name = _clean_party_name(field_value)
            if cleaned_name is not None:
                result[field_name] = cleaned_name
        elif field_name == "place_of_supply":
            cleaned_pos = _clean_place_of_supply(field_value)
            if cleaned_pos is not None:
                result[field_name] = cleaned_pos
        else:
            result[field_name] = field_value

    tables = page.extract_tables() or []
    for table in tables:
        if not table or not table[0]:
            continue
        header = [str(c).strip() if c is not None else "" for c in table[0]]
        header_lower = [c.lower() for c in header]
        non_empty_header_count = len([c for c in header if c])
        if non_empty_header_count < 3:
            continue
        keyword_hits = sum(
            1 for kw in TABLE_KEYWORDS if any(kw in cell for cell in header_lower)
        )
        if keyword_hits < 2:
            continue

        line_items = []
        for row in table[1:]:
            if not row:
                continue
            values = [str(c).strip() if c is not None else "" for c in row]
            if not any(values):
                continue
            row_dict = {}
            for i, key in enumerate(header):
                if not key:
                    continue
                row_dict[key] = values[i] if i < len(values) else ""
            desc_key = next(
                (k for k in row_dict if "description" in k.lower() or "particulars" in k.lower() or "item" in k.lower()),
                None,
            )
            if desc_key:
                desc_val = str(row_dict.get(desc_key) or "").strip()
                if len(desc_val) > 120:
                    continue
            if row_dict:
                line_items.append(row_dict)
        if line_items:
            result["line_items"] = line_items
        break
    return result


def extract_fields_from_pdf(path: Path) -> Dict:
    try:
        merged: Dict = {}
        merged_line_items = []
        seen_line_items = set()
        with pdfplumber.open(str(path)) as pdf:
            if not pdf.pages:
                return {}

            for page in pdf.pages:
                page_result = _extract_fields_from_page(page)

                # Keep first non-empty identity/header fields from earliest page.
                for key in [
                    "invoice_number",
                    "invoice_date",
                    "order_number",
                    "gst_registration_no",
                    "pan_registration_no",
                    "place_of_supply",
                    "customer_name",
                    "seller_name",
                    "invoice_type",
                ]:
                    value = page_result.get(key)
                    if key not in merged and value is not None and not (isinstance(value, str) and not value.strip()):
                        merged[key] = value

                # Prefer later pages for totals, which often appear at the end.
                if page_result.get("total_amount") is not None:
                    merged["total_amount"] = page_result["total_amount"]

                for row in page_result.get("line_items", []) or []:
                    sig = tuple(sorted((k, str(v)) for k, v in row.items()))
                    if sig in seen_line_items:
                        continue
                    seen_line_items.add(sig)
                    merged_line_items.append(row)

        if merged_line_items:
            merged["line_items"] = merged_line_items
        return merged
    except Exception:
        return {}
