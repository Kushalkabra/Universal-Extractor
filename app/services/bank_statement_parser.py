import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.models import BankStatementData, Transaction
try:
    from app.services.bank_coordinate_extractor import extract_fields_from_pdf as extract_bank_fields_from_pdf
except Exception:
    def extract_bank_fields_from_pdf(_pdf_path: Path) -> Dict:
        return {}


def _extract_float(pattern: str, text: str) -> float | None:
    m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    value = m.group(1).replace(",", "")
    try:
        return float(value)
    except ValueError:
        return None


def _extract_string(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def _parse_money_token(s: str) -> Optional[float]:
    s = s.strip().rstrip(",").replace(",", "")
    if not s or not re.match(r"^-?[\d.]+\.\d{2}$", s):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_money_loose(s: str) -> Optional[float]:
    token = (s or "").strip()
    if not token:
        return None
    token = re.sub(r"[£$€₹\s]", "", token)
    token = token.replace(",", ".")
    token = re.sub(r"[^0-9.\-]", "", token)
    if not token:
        return None
    # Guardrail: if OCR concatenates too many digits, it's almost certainly garbage.
    digits_only = re.sub(r"[^0-9]", "", token)
    if len(digits_only) > 16:
        return None
    if token.count(".") > 1:
        parts = token.split(".")
        token = "".join(parts[:-1]) + "." + parts[-1]
    # Handle integer money tokens (e.g. paise/cents) like "00000000150000" => 1500.00
    if "." not in token and digits_only and 5 <= len(digits_only) <= 14:
        neg = token.startswith("-")
        d = digits_only.lstrip("0") or "0"
        if len(d) <= 2:
            token = ("-" if neg else "") + "0." + d.zfill(2)
        else:
            token = ("-" if neg else "") + d[:-2] + "." + d[-2:]
    try:
        return float(token)
    except ValueError:
        return None


def _is_reasonable_money(value: Optional[float]) -> bool:
    if value is None:
        return False
    try:
        v = float(value)
    except Exception:
        return False
    return abs(v) <= 1e9


def _extract_account_holder(text: str) -> str | None:
    # OCR: "MR SEENIVASAN" before "STATEMENT DATE" (Standard Chartered and similar).
    m = re.search(
        r"(?is)(Mr|Mrs|Ms|Dr)\.?\s+([A-Z][A-Za-z0-9\s,'-]{1,48}?)\s*\n+\s*STATEMENT\s+DATE",
        text,
    )
    if m:
        title = m.group(1).strip().upper()
        name = re.sub(r"\s+", " ", m.group(2).strip())
        return f"{title} {name}"
    # Standard Chartered variant: name appears on its own line after STATEMENT DATE header.
    m2 = re.search(
        r"(?is)STATEMENT\s+DATE\s*[:\-]?\s*[0-9]{1,2}\s+[A-Za-z]{3,9}\s+[0-9]{4}\s*\n+\s*((?:MR|MRS|MS|DR)\s+[A-Z][A-Z\s'-]{2,48})\s*$",
        text,
    )
    if m2:
        return re.sub(r"\s+", " ", m2.group(1).strip())
    # Generic uppercase name line near the top (best-effort).
    for ln in (text or "").splitlines()[:40]:
        s = ln.strip()
        if re.fullmatch(r"(?i)(MR|MRS|MS|DR)\s+[A-Z][A-Z\s'-]{2,48}", s):
            return re.sub(r"\s+", " ", s).strip()
    # Generic: explicit label
    v = _extract_string(r"(?:account\s*holder|name\s*on\s*account)[:\s]+([A-Za-z0-9 .,'-]+)", text)
    if not v:
        v = _extract_string(r"(?:account\s*name)[:\s]+([A-Za-z0-9 .,'-]+)", text)
    if v:
        return v.strip()
    return None


def _extract_account_number(text: str) -> str | None:
    # Multiline: "ACCOUNT NO.\n\n42710540422"
    m = re.search(
        r"(?is)ACCOUNT\s*(?:NO\.?|NUMBER)\s*[:\s]*\n?\s*([0-9]{6,20})\b",
        text,
    )
    if m:
        return m.group(1).strip()
    return _extract_string(r"account\s*number[:\s]*([A-Z0-9\-*]+)", text)


def _normalize_ocr_statement_day(date_fragment: str) -> str:
    """Fix common OCR error where leading '1' on the day is read as '4' (e.g. 46 -> 16)."""
    m = re.match(r"^(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4})$", date_fragment.strip())
    if not m:
        return date_fragment
    day = int(m.group(1))
    if 40 <= day <= 49:
        day -= 30
    if 1 <= day <= 31:
        return f"{day} {m.group(2)} {m.group(3)}"
    return date_fragment


def _extract_statement_period(text: str) -> str | None:
    m = re.search(
        r"(?is)STATEMENT\s+DATE\s*[:\-]?\s*(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})",
        text,
    )
    if m:
        raw = re.sub(r"\s+", " ", m.group(1).strip())
        return _normalize_ocr_statement_day(raw)
    m2 = re.search(
        r"(?is)(\d{1,2}\s+[A-Za-z]{3,9})\s+to\s+(\d{1,2}\s+[A-Za-z]{3,9},?\s+\d{4})",
        text,
    )
    if m2:
        start = re.sub(r"\s+", " ", m2.group(1).strip())
        end = re.sub(r"\s+", " ", m2.group(2).strip())
        return f"{start} to {end}"
    return _extract_string(r"(?:statement\s*period|period)[:\s]*([A-Za-z0-9 \-\/]+)", text)


def _extract_opening_balance(text: str) -> float | None:
    v = _extract_float(
        r"(?is)BALANCE\s+FORWARD\s*\n+\s*([0-9,]+\.\d{2})",
        text,
    )
    if v is not None:
        return v
    # Same-line variant: "BALANCE FORWARD 114,453.65"
    v2 = _extract_float(
        r"(?is)BALANCE\s+FORWARD[^\d]{0,30}([0-9,]+\.\d{2})",
        text,
    )
    if v2 is not None:
        return v2
    m2 = re.search(r"(?is)balance\s+at\s+\d{1,2}\s+[A-Za-z]{3,9}\s*[:\-]\s*([£$€₹]?\s*[0-9,.\s]+)", text)
    if m2:
        parsed = _parse_money_loose(m2.group(1))
        if parsed is not None:
            return parsed
    return _extract_float(r"opening\s*balance[:\s$]*([0-9,]+(?:\.[0-9]{1,2})?)", text)


def _extract_closing_balance(text: str, last_tx_balance: Optional[float]) -> float | None:
    # Standard Chartered summary row: TOTAL / withdrawals / deposits / closing
    m = re.search(
        r"(?is)TOTAL\s*\n+\s*([0-9,]+\.\d{2})\s*\n+\s*([0-9,]+\.\d{2})\s*\n+\s*([0-9,]+\.\d{2})",
        text,
    )
    if m:
        return _parse_money_token(m.group(3))
    v = _extract_float(r"closing\s*balance[:\s$]*([0-9,]+(?:\.[0-9]{1,2})?)", text)
    if v is not None:
        return v
    all_bal = re.findall(
        r"(?is)balance\s+at\s+\d{1,2}\s+[A-Za-z]{3,9}\s*[:\-]\s*([£$€₹]?\s*[0-9,.\s]+)",
        text,
    )
    if all_bal:
        parsed = _parse_money_loose(all_bal[-1])
        if parsed is not None:
            return parsed
    return last_tx_balance


_DATE_LINE = re.compile(
    r"^\s*(\d{1,2})\s+([A-Za-z]{3})\s+(\d{2})\s*(?:\|\s*(\d{1,2})\s+([A-Za-z]{3})\s+(\d{2}))?\s*$"
)
_AMOUNT_LINE = re.compile(r"^[\d,]+\.\d{2}\s*,?\s*$")
_NOISE_LOWER = {
    "value",
    "date",
    "description",
    "cheque",
    "deposit",
    "withdrawal",
    "balance",
    "standard",
    "chartered",
}


def _tx_date_label(groups: Tuple[str, ...]) -> str:
    d1, m1, y1 = groups[0], groups[1], groups[2]
    if groups[3]:
        d2, m2, y2 = groups[3], groups[4], groups[5]
        return f"{d1} {m1} {y1} | {d2} {m2} {y2}"
    return f"{d1} {m1} {y1}"


def _is_noise_transaction_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    low = s.lower()
    if low in _NOISE_LOWER:
        return True
    if re.match(r"^page\s+\d+\s+of\s+\d+$", low):
        return True
    if re.search(
        r"bank deposits are covered|please register the nomination|report irregularities|"
        r"reward points statement|opening\s+balance\s*$|closing balance\s*$|points\s*accrued",
        low,
    ):
        return True
    # Repeated page header name line (short "MR ...")
    if re.match(r"^(?:Mr|Mrs|Ms|Dr)\.?\s+[A-Z][A-Za-z\s'-]+\s*$", s, re.I) and len(s) < 45:
        return True
    return False


def _is_statement_total_summary(lines: List[str], i: int) -> bool:
    """Standard Chartered ends the txn table with a lone TOTAL followed by three amounts."""
    if i >= len(lines) or lines[i].strip().upper() != "TOTAL":
        return False
    idx = i + 1
    found = 0
    while idx < len(lines) and found < 3:
        s = lines[idx].strip()
        if not s:
            idx += 1
            continue
        if not _AMOUNT_LINE.match(s):
            return False
        found += 1
        idx += 1
    return found == 3


_TWO_DATE_ROW = re.compile(
    r"^\s*(\d{1,2}\s+[A-Za-z]{3}\s+\d{2})\s+(\d{1,2}\s+[A-Za-z]{3}\s+\d{2})\s+(.+?)\s*$"
)


def _parse_two_date_balance_rows(lines: List[str]) -> List[Transaction]:
    """
    Parse layouts like Standard Chartered exports where each transaction row is:
      "<value_date> <txn_date> <description...> <amount> <balance>"
    and multi-line description continues on following lines that don't start with a date.

    We infer signed `amount` using running balance delta when possible.
    """
    tx: List[Transaction] = []
    current: dict | None = None

    def _flush():
        nonlocal current
        if not current:
            return
        date = str(current.get("date") or "").strip()
        desc = re.sub(r"\s+", " ", str(current.get("description") or "")).strip()
        bal = current.get("balance")
        if date and desc and bal is not None:
            tx.append(Transaction(date=date, description=desc[:2000], amount=None, balance=bal))
        current = None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if _is_noise_transaction_line(line):
            continue

        m = _TWO_DATE_ROW.match(line)
        if m:
            _flush()
            value_date = m.group(1)
            txn_date = m.group(2)
            rest = m.group(3)

            # Extract trailing money tokens on same line.
            money = re.findall(r"\b\d{1,3}(?:,\d{3})*\.\d{2}\b", rest)
            bal = None
            amount_hint = None
            if money:
                bal = _parse_money_loose(money[-1])
                if len(money) >= 2:
                    amount_hint = _parse_money_loose(money[-2])
            if bal is None:
                # Not a real transaction row; keep collecting but don't emit.
                continue

            # Description is rest without the trailing money tokens.
            desc = rest
            if money:
                # Remove only the last 1-2 tokens from the end.
                desc = re.sub(r"\s+" + re.escape(money[-1]) + r"\s*$", "", desc)
                if len(money) >= 2:
                    desc = re.sub(r"\s+" + re.escape(money[-2]) + r"\s*$", "", desc)

            current = {
                "date": f"{value_date} {txn_date}",
                "description": desc.strip(),
                "balance": bal,
                "amount_hint": amount_hint,
            }
            continue

        # Continuation line: append to last description if we have a row open.
        if current is not None:
            # Skip standalone /INR tokens and long reference ids
            if re.fullmatch(r"\d{5,14}/INR", line):
                continue
            if re.fullmatch(r"\d{10,}", re.sub(r"\D", "", line)):
                continue
            current["description"] = (str(current.get("description") or "") + " " + line).strip()

    _flush()

    # Infer signed amounts from running balance deltas.
    out: List[Transaction] = []
    prev_bal: float | None = None
    for t in tx:
        bal = float(t.balance) if t.balance is not None else None
        amt = None
        if bal is not None and prev_bal is not None:
            delta = round(bal - prev_bal, 2)
            # Ignore obviously broken deltas.
            if abs(delta) <= 1e7:
                amt = delta
        prev_bal = bal if bal is not None else prev_bal
        out.append(Transaction(date=t.date, description=t.description, amount=amt, balance=t.balance))
    return out


def _parse_dd_mon_yy_transactions(lines: List[str]) -> List[Transaction]:
    """
    Parse OCR layouts like Standard Chartered: each row starts with a value/txn
    date (e.g. "47 Jun 19 | 16 Jun 19"). Several transactions can share one date
    line; each is usually a description block followed by two amount lines
    (transaction amount, running balance).
    """
    transactions: List[Transaction] = []
    i = 0
    n = len(lines)

    while i < n:
        if _is_statement_total_summary(lines, i):
            break

        stripped = lines[i].strip()
        dm = _DATE_LINE.match(stripped)
        if not dm:
            i += 1
            continue

        date_label = _tx_date_label(dm.groups())
        i += 1
        desc_buf: List[str] = []
        amt_buf: List[float] = []

        while i < n:
            if _is_statement_total_summary(lines, i):
                return transactions

            line = lines[i]
            s2 = line.strip()

            if _DATE_LINE.match(s2):
                break

            if _is_noise_transaction_line(line):
                i += 1
                continue

            if _AMOUNT_LINE.match(s2):
                p = _parse_money_token(s2)
                if p is not None:
                    amt_buf.append(p)
                if len(amt_buf) >= 2:
                    desc = re.sub(r"\s+", " ", " ".join(desc_buf)).strip()
                    if desc and desc.upper() != "BALANCE FORWARD":
                        transactions.append(
                            Transaction(
                                date=date_label,
                                description=desc[:2000],
                                amount=amt_buf[0],
                                balance=amt_buf[1],
                            )
                        )
                    desc_buf.clear()
                    amt_buf.clear()
                i += 1
                continue

            if amt_buf:
                amt_buf.clear()
            if s2:
                desc_buf.append(s2)
            i += 1

    return transactions


def _parse_legacy_slash_transactions(lines: List[str]) -> List[Transaction]:
    """Original pattern: DD/MM/YYYY (or similar) on a single line with description and amounts."""
    transactions: List[Transaction] = []
    tx_pattern = re.compile(
        r"(?P<date>\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{2,4})\s+"
        r"(?P<desc>.+?)\s+"
        r"(?P<amount>-?\d[\d,]*(?:\.\d{1,2})?)"
        r"(?:\s+(?P<balance>-?\d[\d,]*(?:\.\d{1,2})?))?$"
    )
    for line in lines:
        m = tx_pattern.search(line.strip())
        if not m:
            continue
        amount = float(m.group("amount").replace(",", ""))
        balance_group = m.group("balance")
        balance = float(balance_group.replace(",", "")) if balance_group else None
        transactions.append(
            Transaction(
                date=m.group("date"),
                description=m.group("desc"),
                amount=amount,
                balance=balance,
            )
        )
    return transactions


def _parse_named_month_transactions(lines: List[str]) -> List[Transaction]:
    transactions: List[Transaction] = []
    last_date: Optional[str] = None
    pattern = re.compile(
        r"^\s*(?:(\d{1,2}\s+[A-Za-z]{3,9})\s+)?(.+?)\s+([0-9,]+\.\d{2})\s+([0-9,]+\.\d{2})\s*$"
    )
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        lower = line.lower()
        if any(
            k in lower
            for k in [
                "account summary",
                "money in",
                "money out",
                "balance at",
                "page ",
                "your account statement",
                "date description",
                "balance brought forward",
            ]
        ):
            continue

        m = pattern.match(line)
        if not m:
            continue
        date_part = m.group(1)
        desc = re.sub(r"\s+", " ", m.group(2)).strip(" -|")
        amount = _parse_money_loose(m.group(3))
        balance = _parse_money_loose(m.group(4))
        if amount is None or balance is None or not desc:
            continue
        if date_part:
            last_date = re.sub(r"\s+", " ", date_part).strip()
        tx_date = last_date or date_part or ""
        if not tx_date:
            continue
        transactions.append(
            Transaction(
                date=tx_date,
                description=desc[:2000],
                amount=amount,
                balance=balance,
            )
        )
    return transactions


def _score_transactions(transactions: List[Transaction], closing_balance_hint: Optional[float]) -> float:
    if not transactions:
        return 0.0

    score = float(len(transactions)) * 2.0

    valid_date = sum(1 for t in transactions if t.date and str(t.date).strip())
    valid_desc = sum(1 for t in transactions if t.description and str(t.description).strip())
    valid_amount = sum(1 for t in transactions if t.amount is not None)
    valid_balance = sum(1 for t in transactions if t.balance is not None)

    n = float(len(transactions))
    score += 20.0 * (valid_date / n)
    score += 20.0 * (valid_desc / n)
    score += 20.0 * (valid_amount / n)
    score += 20.0 * (valid_balance / n)

    if closing_balance_hint is not None:
        with_balance = [t for t in transactions if t.balance is not None]
        if with_balance:
            last_bal = float(with_balance[-1].balance)
            diff = abs(last_bal - float(closing_balance_hint))
            if diff <= 1.0:
                score += 30.0
            elif diff <= 5.0:
                score += 20.0
            elif diff <= 20.0:
                score += 10.0

    return score


def _select_best_transactions(text: str, lines: List[str]) -> List[Transaction]:
    parser_candidates: List[Tuple[str, List[Transaction]]] = [
        ("two_date_balance", _parse_two_date_balance_rows(lines)),
        ("dd_mon_yy", _parse_dd_mon_yy_transactions(lines)),
        ("slash_date", _parse_legacy_slash_transactions(lines)),
        ("named_month", _parse_named_month_transactions(lines)),
    ]

    closing_hint = _extract_closing_balance(text, last_tx_balance=None)

    best_name = ""
    best_score = -1.0
    best_transactions: List[Transaction] = []
    for name, txns in parser_candidates:
        score = _score_transactions(txns, closing_hint)
        if score > best_score:
            best_score = score
            best_transactions = txns
            best_name = name

    # Keep a debug hook for quick parser diagnostics when needed.
    _ = best_name
    return best_transactions


def parse_bank_statement(text: str, pdf_path: Optional[Path] = None) -> Dict:
    if not text or not str(text).strip():
        return BankStatementData(
            account_holder=None,
            account_number=None,
            statement_period=None,
            opening_balance=None,
            closing_balance=None,
            transactions=[],
        ).model_dump()

    coord_seed: Dict = {}
    if pdf_path is not None:
        try:
            coord_seed = extract_bank_fields_from_pdf(pdf_path) or {}
        except Exception:
            coord_seed = {}

    stripped_lines = [ln.strip() for ln in text.splitlines()]

    coord_tx = coord_seed.get("transactions") if isinstance(coord_seed, dict) else None
    coord_transactions: List[Transaction] = []
    if isinstance(coord_tx, list) and coord_tx:
        for t in coord_tx:
            if not isinstance(t, dict):
                continue
            date = str(t.get("date") or "").strip()
            desc = str(t.get("description") or "").strip()
            if not date or not desc:
                continue
            amt = t.get("amount")
            bal = t.get("balance")
            if isinstance(amt, str):
                amt = _parse_money_loose(amt)
            if isinstance(bal, str):
                bal = _parse_money_loose(bal)
            if amt is not None and not _is_reasonable_money(float(amt)):
                amt = None
            if bal is not None and not _is_reasonable_money(float(bal)):
                bal = None
            coord_transactions.append(Transaction(date=date, description=desc[:2000], amount=amt, balance=bal))

    text_transactions = _select_best_transactions(text, stripped_lines)

    # Prefer the higher quality transaction set.
    closing_hint = _extract_closing_balance(text, last_tx_balance=None)
    coord_score = _score_transactions(coord_transactions, closing_hint)
    text_score = _score_transactions(text_transactions, closing_hint)
    transactions = text_transactions if text_score >= coord_score else coord_transactions

    last_bal: Optional[float] = None
    if transactions:
        tb = transactions[-1].balance
        if tb is not None:
            last_bal = float(tb)

    data = BankStatementData(
        account_holder=coord_seed.get("account_holder") or _extract_account_holder(text),
        account_number=coord_seed.get("account_number") or _extract_account_number(text),
        statement_period=coord_seed.get("statement_period") or _extract_statement_period(text),
        opening_balance=coord_seed.get("opening_balance") if coord_seed.get("opening_balance") is not None else _extract_opening_balance(text),
        closing_balance=coord_seed.get("closing_balance") if coord_seed.get("closing_balance") is not None else _extract_closing_balance(text, last_bal),
        transactions=transactions,
    )
    return data.model_dump()
