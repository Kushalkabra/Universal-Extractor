import re
from typing import Any, Dict, List, Optional


def _to_float(s: str) -> Optional[float]:
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    if "," in s and "." not in s and re.search(r",\d{2}$", s):
        s = s.replace(",", ".")
    else:
        s = s.replace(",", "")
    s = s.replace("₹", "").replace("rs.", "").replace("rs", "").replace("inr", "")
    s = re.sub(r"[^0-9.\-]", "", s)
    if not s or s == "-" or s == ".":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _clean_desc(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" ,|-")
    return s


def _is_likely_item_desc_line(line: str) -> bool:
    low = line.lower().strip()
    if not low:
        return False
    # Skip headers, totals, tax/meta rows that OCR often mixes into item text.
    banned_tokens = (
        "supply state",
        "invoice",
        "order",
        "authorised",
        "signatory",
        "cgst",
        "sgst",
        "igst",
        "cess",
        "tax",
        "total",
        "amount",
        "grand",
        "place of supply",
        "reverse charge",
        "delivery and other",
    )
    if any(tok in low for tok in banned_tokens):
        return False
    if not re.search(r"[a-z]{3,}", low):
        return False
    # Very numeric lines are usually table rows, not product descriptions.
    numeric_tokens = re.findall(r"\b\d+(?:\.\d+)?\b", line)
    if len(numeric_tokens) >= 4:
        return False
    # OCR-noisy long lines are generally row-joined garbage.
    if len(line) > 90:
        return False
    return True


def _extract_hsn(text: str) -> Optional[str]:
    m = re.search(r"\b(?:hsn|ihsn|hsn/sac|sac)\s*[:#]?\s*([0-9]{4,10})\b", text, flags=re.IGNORECASE)
    return m.group(1) if m else None


def extract_line_items(text: str, subtype: str) -> List[Dict[str, Any]]:
    """
    Universal line-item extractor over OCR text.
    Uses subtype-specific heuristics when available, otherwise falls back to a generic parser.
    """
    subtype = (subtype or "invoice_generic").lower()
    if "blinkit" in text.lower():
        return _extract_blinkit_items(text)
    if "swiggy" in subtype:
        return _extract_swiggy_items(text)
    if "zomato" in subtype:
        return _extract_zomato_items(text)
    if "flipkart" in subtype:
        return _extract_flipkart_items(text)
    if "amazon" in subtype:
        return _extract_amazon_items(text)
    service_items = _extract_service_layout_items(text)
    if service_items:
        return service_items
    return _extract_generic_items(text)


def _extract_blinkit_items(text: str) -> List[Dict[str, Any]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items: List[Dict[str, Any]] = []

    for i, ln in enumerate(lines):
        lower = ln.lower()
        if "hsn" not in lower:
            continue

        # Build item description from nearby lines before HSN row, but avoid tax/meta rows.
        desc_parts: List[str] = []
        for j in range(i - 1, max(i - 7, -1), -1):
            cand = lines[j].strip()
            if not _is_likely_item_desc_line(cand):
                continue
            # Keep nearest likely lines first; most descriptions are 1-2 short lines.
            desc_parts.insert(0, cand)
            if len(desc_parts) >= 2:
                break
        desc = _clean_desc(" ".join(desc_parts))
        if not desc:
            continue

        # Numeric table values usually appear just above this HSN row.
        nums: List[float] = []
        for j in range(max(0, i - 14), i + 1):
            for raw in re.findall(r"\b\d+\.\d{2}\b", lines[j]):
                v = _to_float(raw)
                if v is not None:
                    nums.append(v)
        if len(nums) < 3:
            continue

        total = max(nums)
        taxable_candidates = [x for x in nums if 0 < x < total]
        net_amount = max(taxable_candidates) if taxable_candidates else None
        tax_amount = round(total - net_amount, 2) if (net_amount is not None and total >= net_amount) else None

        # table includes both CGST and SGST columns (rates + INR values).
        small_vals = [x for x in nums if 0 < x <= 100]
        counts: Dict[float, int] = {}
        for v in small_vals:
            key = round(v, 2)
            counts[key] = counts.get(key, 0) + 1
        duplicated = [k for k, c in counts.items() if c >= 2]
        cgst_inr = None
        sgst_inr = None
        cgst_pct = None
        sgst_pct = None
        if duplicated:
            # Usually duplicated pair for INR is larger than duplicated pair for %.
            duplicated_sorted = sorted(duplicated)
            if len(duplicated_sorted) >= 2:
                cgst_pct = duplicated_sorted[0]
                sgst_pct = duplicated_sorted[0]
                cgst_inr = duplicated_sorted[-1]
                sgst_inr = duplicated_sorted[-1]
            else:
                cgst_inr = duplicated_sorted[0]
                sgst_inr = duplicated_sorted[0]
        if (cgst_inr is None or sgst_inr is None) and tax_amount is not None:
            cgst_inr = round(tax_amount / 2, 2)
            sgst_inr = round(tax_amount / 2, 2)

        qty = None
        for j in range(max(0, i - 10), i + 1):
            q = lines[j]
            if re.fullmatch(r"\d+(?:\.\d+)?", q):
                qv = _to_float(q)
                # Qty in this layout is integer-like (1, 2, 3...), avoid picking tax rate 2.50.
                if qv is not None and 0 < qv <= 20 and abs(qv - round(qv)) < 0.01:
                    qty = qv
                    break

        items.append(
            {
                "description": desc,
                "quantity": qty,
                "net_amount": net_amount,
                "tax_amount": tax_amount,
                "cgst_inr": cgst_inr,
                "sgst_inr": sgst_inr,
                "cgst_pct": cgst_pct,
                "sgst_pct": sgst_pct,
                "total": total,
                "hsn_sac": _extract_hsn(ln),
            }
        )

    return _dedupe_items(items)


def _extract_swiggy_items(text: str) -> List[Dict[str, Any]]:
    # Swiggy “Item Name / Quantity / Price” layout (from order details page).
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items: List[Dict[str, Any]] = []
    in_table = False
    for i, ln in enumerate(lines):
        lower = ln.lower()
        if "item name" in lower and "quantity" in lower and "price" in lower:
            in_table = True
            continue
        if not in_table:
            continue
        if any(k in lower for k in ["item total", "grand total", "delivery charges", "disclaimer"]):
            break

        # Try pattern: "<desc> <qty> <price>"
        m = re.search(r"^(?P<desc>.+?)\s+(?P<qty>\d{1,3})\s+(?P<price>\d+(?:\.\d{1,2})?)$", ln)
        if m:
            items.append(
                {
                    "description": _clean_desc(m.group("desc")),
                    "quantity": _to_float(m.group("qty")),
                    "total": _to_float(m.group("price")),
                }
            )
            continue
        # Some OCR splits price onto next line
        if i + 1 < len(lines) and re.fullmatch(r"\d{1,3}", ln) and re.fullmatch(r"\d+(?:\.\d{1,2})?", lines[i + 1]):
            # previous line likely description
            if i - 1 >= 0:
                items.append(
                    {
                        "description": _clean_desc(lines[i - 1]),
                        "quantity": _to_float(ln),
                        "total": _to_float(lines[i + 1]),
                    }
                )
    return _dedupe_items(items)


def _extract_zomato_items(text: str) -> List[Dict[str, Any]]:
    # Zomato “Particulars … Total” table.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items: List[Dict[str, Any]] = []
    in_table = False
    for ln in lines:
        lower = ln.lower()
        if "particulars" in lower and ("gross" in lower or "taxable" in lower):
            in_table = True
            continue
        if not in_table:
            continue
        if any(k in lower for k in ["amount (in words)", "supply attracts reverse charge", "for eternal", "tax invoice"]):
            break
        # Candidate line item with a trailing amount
        m = re.search(r"^(?P<desc>.+?)\s+(?P<total>\d+\.\d{1,3}|\d+)$", ln)
        if not m:
            continue
        desc = m.group("desc").strip()
        if any(k in desc.lower() for k in ["item(s) total", "total value", "total", "order id", "order date"]):
            continue
        items.append(
            {
                "description": _clean_desc(desc),
                "total": _to_float(m.group("total")),
            }
        )
    return _dedupe_items(items)


def _extract_flipkart_items(text: str) -> List[Dict[str, Any]]:
    # Flipkart OCR often splits one row across lines:
    # <description>, "HSN: ...", qty line, then 3-4 "Rs ..." amount lines.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items: List[Dict[str, Any]] = []
    amount_token = re.compile(r"rs\.?\s*([0-9]+(?:[.,][0-9]{1,2})?)", flags=re.IGNORECASE)

    for i, ln in enumerate(lines):
        lower = ln.lower()
        if "hsn:" not in lower:
            continue

        # Description is typically the line right before the HSN line.
        desc = ""
        for j in range(i - 1, max(i - 6, -1), -1):
            cand = lines[j]
            cl = cand.lower()
            if any(k in cl for k in ["qty", "gross", "taxable", "igst", "sgst", "cgst", "total", "amount"]):
                continue
            if re.search(r"[A-Za-z]{3,}", cand):
                desc = _clean_desc(cand)
                break
        if not desc:
            continue

        qty = None
        for j in range(i, min(i + 4, len(lines))):
            q = lines[j].strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", q):
                qty = _to_float(q)
                break

        amounts: List[float] = []
        for j in range(i, min(i + 10, len(lines))):
            if "total" == lines[j].strip().lower():
                break
            for m in amount_token.findall(lines[j]):
                v = _to_float(m)
                if v is not None:
                    amounts.append(v)
        if len(amounts) < 3:
            continue

        # Heuristic for this layout: [gross, taxable, 0, taxable, tax, total]
        total = max(amounts)
        tax = amounts[-1] if len(amounts) >= 1 else None
        taxable = sorted([x for x in amounts if x < total], reverse=True)
        net_amount = taxable[0] if taxable else None

        items.append(
            {
                "description": desc,
                "quantity": qty,
                "net_amount": net_amount,
                "tax_amount": tax,
                "total": total,
                "hsn_sac": _extract_hsn(ln),
            }
        )

    return _dedupe_items(items)


def _extract_amazon_items(text: str) -> List[Dict[str, Any]]:
    # Amazon tables often include: Description ... Qty Net Amount Tax Rate Tax Type Tax Amount Total Amount
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items: List[Dict[str, Any]] = []
    in_table = False
    buffer: List[str] = []
    desc_lines: List[str] = []
    for ln in lines:
        lower = ln.lower()
        # OCR often breaks header words; treat any "description" header as table start.
        if ("description" in lower) or ("sl" in lower and "description" in lower):
            in_table = True
            continue
        if not in_table:
            continue
        if "amount in words" in lower or "whether tax is payable" in lower:
            break

        # Keep a rolling buffer of description-like lines (often separated from amount lines by OCR).
        if re.search(r"[A-Za-z]{3,}", ln) and not any(k in lower for k in ["igst", "cgst", "sgst", "total:", "shipping charges"]):
            # Avoid capturing obvious headers
            if not any(k in lower for k in ["unit", "net", "discount", "rate", "type", "amount"]):
                desc_lines.append(ln)
                desc_lines = desc_lines[-6:]

        buffer.append(ln)
        joined = " ".join(buffer[-6:])

        # Strict row (when OCR keeps all columns)
        m_full = re.search(
            r"(?P<desc>.+?)\s+"
            r"(?P<unit>\d+\.\d{2})\s+"
            r"(?P<disc>-?\d+\.\d{2})\s+"
            r"(?P<qty>\d{1,3})\s+"
            r"(?P<net>\d+\.\d{2})\s+"
            r"(?P<taxrate>\d{1,2}(?:\.\d)?)%\s+"
            r"(?P<taxtype>IGST|CGST|SGST)\s+"
            r"(?P<taxamt>\d+\.\d{2})\s+"
            r"(?P<total>\d+\.\d{2})",
            joined,
            flags=re.IGNORECASE,
        )
        if m_full:
            items.append(
                {
                    "description": _clean_desc(m_full.group("desc")),
                    "quantity": _to_float(m_full.group("qty")),
                    "unit_price": _to_float(m_full.group("unit")),
                    "discount": _to_float(m_full.group("disc")),
                    "net_amount": _to_float(m_full.group("net")),
                    "tax_rate": _to_float(m_full.group("taxrate")),
                    "tax_type": m_full.group("taxtype").upper(),
                    "tax_amount": _to_float(m_full.group("taxamt")),
                    "total": _to_float(m_full.group("total")),
                    "hsn_sac": _extract_hsn(joined),
                }
            )
            buffer = []
            desc_lines = []
            continue

        # Tolerant row: OCR often collapses into "1 [804.24] 18% IGST ... 949.00"
        m_tol = re.search(
            r"(?P<qty>\d{1,3})\s+.*?(?P<taxrate>\d{1,2}(?:\.\d)?)%\s*.*?(?P<taxtype>IGST|CGST|SGST)",
            joined,
            flags=re.IGNORECASE,
        )
        if m_tol:
            qty = _to_float(m_tol.group("qty"))
            taxtype = m_tol.group("taxtype").upper()

            percent_vals = [_to_float(x) for x in re.findall(r"(\d{1,2}(?:\.\d)?)%", joined)]
            percent_vals = [p for p in percent_vals if p is not None and 0 < p <= 28]
            taxrate = max(percent_vals) if percent_vals else _to_float(m_tol.group("taxrate"))

            decimals = [_to_float(x) for x in re.findall(r"\d+\.\d{2}", joined)]
            decimals = [d for d in decimals if d is not None]
            net = decimals[0] if decimals else None
            total = max(decimals) if decimals else None

            tax_amount = None
            if net is not None and total is not None and total >= net:
                tax_amount = round(total - net, 2)

            desc = _clean_desc(" ".join(desc_lines).strip()) if desc_lines else ""
            if not desc:
                # last resort: strip numeric-heavy parts from joined
                desc = _clean_desc(re.sub(r"\d+\.\d{2}", " ", joined))

            # Filter out OCR garbage rows (e.g. all zeros) that match the tolerant pattern.
            if (net in (None, 0.0)) and (total in (None, 0.0)) and (tax_amount in (None, 0.0)):
                buffer = []
                desc_lines = []
                continue
            if qty is not None and qty > 50 and (total in (None, 0.0)):
                buffer = []
                desc_lines = []
                continue

            items.append(
                {
                    "description": desc or "Item",
                    "quantity": qty,
                    "net_amount": net,
                    "tax_rate": taxrate,
                    "tax_type": taxtype,
                    "tax_amount": tax_amount,
                    "total": total,
                    "hsn_sac": _extract_hsn(joined),
                }
            )
            buffer = []
            desc_lines = []
    return _dedupe_items(items)


def _extract_generic_items(text: str) -> List[Dict[str, Any]]:
    # Generic fallback: find description-like lines with trailing totals.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items: List[Dict[str, Any]] = []
    for ln in lines:
        if not re.search(r"[A-Za-z]{3,}", ln):
            continue
        if any(k in ln.lower() for k in ["total", "grand total", "amount in words", "invoice date", "order number", "invoice number"]):
            continue
        m = re.search(r"^(?P<desc>.+?)\s+(?P<total>\d+\.\d{2,3}|\d+\.\d{2}|\d+)$", ln)
        if not m:
            continue
        items.append({"description": _clean_desc(m.group("desc")), "total": _to_float(m.group("total"))})
    return _dedupe_items(items)


def _extract_service_layout_items(text: str) -> List[Dict[str, Any]]:
    """
    Generic service-invoice layout:
    Hrs/Qty | Service | Rate/Price | Adjust | Sub Total
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    header_idx = -1
    for i, ln in enumerate(lines):
        low = ln.lower()
        if "hrs/qty" in low and "service" in low and ("sub total" in low or "subtotal" in low):
            header_idx = i
            break
    if header_idx < 0:
        return []

    items: List[Dict[str, Any]] = []
    i = header_idx + 1
    while i < len(lines):
        low = lines[i].lower()
        if any(k in low for k in ["sub total", "subtotal", "tax", "total due", "total $", "payment is due", "thanks for choosing"]):
            break
        # Look for numeric row that usually follows description row.
        if i + 1 < len(lines):
            desc = lines[i]
            nums_line = lines[i + 1]
            m = re.search(
                r"(?P<qty>\d+(?:\.\d+)?)\s+\$?(?P<rate>\d+(?:\.\d{2})?)\s+(?P<adj>-?\d+(?:\.\d+)?%)\s+\$?(?P<total>\d+(?:\.\d{2})?)",
                nums_line,
                flags=re.I,
            )
            if m and re.search(r"[A-Za-z]{3,}", desc):
                items.append(
                    {
                        "description": _clean_desc(desc),
                        "quantity": _to_float(m.group("qty")),
                        "unit_price": _to_float(m.group("rate")),
                        "total": _to_float(m.group("total")),
                    }
                )
                i += 2
                continue
        i += 1
    return _dedupe_items(items)


def _dedupe_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen = set()
    for it in items:
        key = (it.get("description", "").lower(), it.get("total"), it.get("quantity"))
        if key in seen:
            continue
        seen.add(key)
        if not it.get("description"):
            continue
        out.append(it)
    return out

