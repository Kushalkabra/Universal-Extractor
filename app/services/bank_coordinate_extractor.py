import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pdfplumber


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    s = re.sub(r"[₹£$€\s]", "", s)
    # OCR sometimes emits European/Indian style separators.
    if "," in s and "." not in s:
        parts = s.split(",")
        if len(parts) >= 2 and len(parts[-1]) == 2:
            s = "".join(parts[:-1]) + "." + parts[-1]
        else:
            s = "".join(parts)
    elif "," in s and "." in s:
        s = s.replace(",", "")
    s = re.sub(r"[^0-9.\-]", "", s)
    if not s:
        return None
    digits = re.sub(r"[^0-9]", "", s)
    if len(digits) > 16:
        return None
    if s.count(".") > 1:
        parts = s.split(".")
        s = "".join(parts[:-1]) + "." + parts[-1]
    try:
        return float(s)
    except ValueError:
        return None


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _find_header_row(table: List[List[Any]]) -> Optional[int]:
    for i, row in enumerate(table):
        if not row:
            continue
        joined = " ".join(_clean_text(c).lower() for c in row if _clean_text(c))
        if not joined:
            continue
        # Require at least date + description and either balance or debit/credit style columns.
        if "date" in joined and "description" in joined and (
            "balance" in joined or "running" in joined or "debit" in joined or "credit" in joined or "money" in joined
        ):
            return i
    return None


def _col_index(header: List[str], keys: List[str]) -> Optional[int]:
    for idx, cell in enumerate(header):
        for k in keys:
            if k in cell:
                return idx
    return None


def _parse_transactions_from_table(table: List[List[Any]]) -> List[Dict[str, Any]]:
    header_idx = _find_header_row(table)
    if header_idx is None:
        return []
    header_row = [_clean_text(c).lower() for c in (table[header_idx] or [])]

    date_i = _col_index(header_row, ["date"])
    desc_i = _col_index(header_row, ["description", "narration", "particular"])
    bal_i = _col_index(header_row, ["balance", "running balance"])
    debit_i = _col_index(header_row, ["debit", "withdrawal", "dr", "money out"])
    credit_i = _col_index(header_row, ["credit", "deposit", "cr", "money in"])
    amount_i = _col_index(header_row, ["amount"])

    if date_i is None or desc_i is None:
        return []

    out: List[Dict[str, Any]] = []
    for row in table[header_idx + 1 :]:
        if not row:
            continue
        cells = [_clean_text(c) for c in row]
        if not any(cells):
            continue

        date = cells[date_i] if date_i < len(cells) else ""
        desc = cells[desc_i] if desc_i < len(cells) else ""
        if not date or not desc:
            continue

        balance = None
        if bal_i is not None and bal_i < len(cells):
            balance = _to_float(cells[bal_i])

        amount = None
        if debit_i is not None or credit_i is not None:
            debit = _to_float(cells[debit_i]) if (debit_i is not None and debit_i < len(cells)) else None
            credit = _to_float(cells[credit_i]) if (credit_i is not None and credit_i < len(cells)) else None
            if debit is not None and debit != 0:
                amount = -abs(debit)
            elif credit is not None and credit != 0:
                amount = abs(credit)
        elif amount_i is not None and amount_i < len(cells):
            amount = _to_float(cells[amount_i])

        out.append(
            {
                "date": _clean_text(date),
                "description": _clean_text(desc),
                "amount": amount,
                "balance": balance,
            }
        )
    return out


def _parse_transactions_from_text(text: str) -> List[Dict[str, Any]]:
    """
    Fallback when extract_tables() fails: parse lines that look like:
      "1 February Card payment ... 24.50 39,975.50"
    or
      "01/02/2024 NEFT ... 100.00 1234.56"
    """
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    out: List[Dict[str, Any]] = []
    last_date: Optional[str] = None

    named_month = re.compile(
        r"^\s*(?:(\d{1,2}\s+[A-Za-z]{3,9})\s+)?(.+?)\s+([0-9,]+\.\d{2})\s+([0-9,]+\.\d{2})\s*$"
    )
    slash_date = re.compile(
        r"^\s*(\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{2,4})\s+(.+?)\s+([0-9,]+\.\d{2})\s+([0-9,]+\.\d{2})\s*$"
    )

    for ln in lines:
        low = ln.lower()
        if any(
            k in low
            for k in [
                "account summary",
                "money in",
                "money out",
                "balance at",
                "page ",
                "your account statement",
                "date description",
                "balance brought forward",
                "opening balance",
                "closing balance",
            ]
        ):
            continue

        m2 = slash_date.match(ln)
        if m2:
            last_date = _clean_text(m2.group(1))
            desc = _clean_text(m2.group(2))
            amount = _to_float(m2.group(3))
            balance = _to_float(m2.group(4))
            if last_date and desc and amount is not None and balance is not None:
                out.append({"date": last_date, "description": desc, "amount": amount, "balance": balance})
            continue

        m = named_month.match(ln)
        if not m:
            continue
        date_part = m.group(1)
        desc = _clean_text(m.group(2))
        amount = _to_float(m.group(3))
        balance = _to_float(m.group(4))
        if date_part:
            last_date = _clean_text(date_part)
        date = last_date or ""
        if date and desc and amount is not None and balance is not None:
            out.append({"date": date, "description": desc, "amount": amount, "balance": balance})

    return out


def extract_fields_from_pdf(path: Path) -> Dict:
    """
    Coordinate/PDF-native bank statement extractor.
    Returns only found fields; never raises (returns {} on error).
    """
    try:
        result: Dict[str, Any] = {}
        transactions: List[Dict[str, Any]] = []

        with pdfplumber.open(str(path)) as pdf:
            if not pdf.pages:
                return {}

            # Use PDF-native text (layout-preserving) for metadata.
            full_text_parts: List[str] = []
            for page in pdf.pages:
                full_text_parts.append(page.extract_text(layout=True) or "")
                for table in page.extract_tables() or []:
                    txns = _parse_transactions_from_table(table)
                    if txns:
                        transactions.extend(txns)

        full_text = "\n\n".join(full_text_parts)
        lower = full_text.lower()

        m = re.search(r"account\s*(?:name|holder)\s*[:\-]?\s*([^\n\r]+)", full_text, flags=re.I)
        if m:
            result["account_holder"] = _clean_text(m.group(1))

        m = re.search(r"account\s*(?:no\.?|number)\s*[:\-]?\s*([0-9Xx\-\*]{6,25})", full_text, flags=re.I)
        if m:
            result["account_number"] = _clean_text(m.group(1))

        m = re.search(
            r"(\d{1,2}\s+[A-Za-z]{3,9})\s+to\s+(\d{1,2}\s+[A-Za-z]{3,9},?\s+\d{4})",
            full_text,
            flags=re.I,
        )
        if m:
            result["statement_period"] = f"{_clean_text(m.group(1))} to {_clean_text(m.group(2))}"

        m = re.search(r"opening\s*balance\s*[:\-]?\s*([₹£$€]?\s*[0-9,.\s]+)", full_text, flags=re.I)
        if m:
            ob = _to_float(m.group(1))
            if ob is not None:
                result["opening_balance"] = ob

        m = re.search(r"closing\s*balance\s*[:\-]?\s*([₹£$€]?\s*[0-9,.\s]+)", full_text, flags=re.I)
        if m:
            cb = _to_float(m.group(1))
            if cb is not None:
                result["closing_balance"] = cb

        # Common summary style: "Balance at <date>: <amount>" (take first/last)
        bal_at = re.findall(
            r"balance\s+at\s+\d{1,2}\s+[A-Za-z]{3,9}\s*[:\-]\s*([₹£$€]?\s*[0-9,.\s]+)",
            full_text,
            flags=re.I,
        )
        if bal_at:
            first = _to_float(bal_at[0])
            last = _to_float(bal_at[-1])
            if first is not None and "opening_balance" not in result:
                result["opening_balance"] = first
            if last is not None and "closing_balance" not in result:
                result["closing_balance"] = last

        # Attach transactions if any.
        if not transactions:
            transactions = _parse_transactions_from_text(full_text)

        if transactions:
            # Remove empty rows.
            cleaned = []
            for t in transactions:
                if not t.get("date") or not t.get("description"):
                    continue
                cleaned.append(t)
            if cleaned:
                result["transactions"] = cleaned

        # Avoid returning empty dict if nothing extracted.
        return result
    except Exception:
        return {}
