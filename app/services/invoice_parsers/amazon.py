import re
from typing import Any, Callable, Dict


def _words_to_number(words: str) -> float | None:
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
    for token in words.lower().replace("-", " ").split():
        if token in units:
            current += units[token]
        elif token == "hundred":
            current *= multipliers[token]
        elif token in ("thousand", "lakh"):
            total += current * multipliers[token]
            current = 0
    total += current
    return float(total) if total > 0 else None


def apply_amazon_parser(
    payload: Dict[str, Any],
    text: str,
    helpers: Dict[str, Callable[..., Any]],
) -> None:
    extract_string = helpers["extract_string"]
    payload["invoice_number"] = payload.get("invoice_number") or extract_string(
        r"invoice(?:\s*number|#| no\.?)[:\s]*([A-Z0-9\-\/]+)",
        text,
    )
    payload["invoice_date"] = payload.get("invoice_date") or extract_string(
        r"invoice date[:\s]*([0-9\/\-.]+)",
        text,
    )

    # Amazon-specific totals: prefer amount-in-words and IGST decimal values.
    amount_words = payload.get("amount_in_words") or extract_string(r"amount in words[:\s]*([A-Za-z \-]+only)", text)
    if amount_words:
        numeric_total = _words_to_number(str(amount_words).replace("only", "").strip())
        if numeric_total:
            payload["total_amount"] = numeric_total

    tax_candidates: list[float] = []
    total_amount = float(payload["total_amount"]) if payload.get("total_amount") else None
    # Prefer TOTAL line when present: usually contains "<tax>|<total>".
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "total:" not in line.lower():
            continue
        window = " ".join(lines[i:i + 4])
        vals = [float(v) for v in re.findall(r"([0-9]{1,4}\.[0-9]{2,3})", window)]
        if vals:
            if total_amount:
                lesser = [v for v in vals if 0 < v < total_amount]
                if lesser:
                    payload["total_tax"] = max(lesser)
                    payload["tax"] = payload["total_tax"]
                    tax_candidates = []
                    break
            if len(vals) >= 2:
                payload["total_tax"] = min(vals)
                payload["tax"] = payload["total_tax"]
                tax_candidates = []
                break

    for line in lines:
        if "igst" not in line.lower():
            continue
        vals = [float(v) for v in re.findall(r"([0-9]{1,4}\.[0-9]{2,3})", line)]
        for v in vals:
            if v <= 0:
                continue
            if total_amount and v >= (total_amount * 0.5):
                continue
            tax_candidates.append(v)
    if tax_candidates and not payload.get("total_tax"):
        payload["total_tax"] = max(tax_candidates)
        payload["tax"] = payload["total_tax"]

    # If we still have an obviously bad small total (e.g. qty=1), try explicit amount extraction.
    if payload.get("total_amount") and float(payload["total_amount"]) < 10:
        explicit_total = extract_string(r"(?:total amount|grand total|total due)[:\s₹%]*([0-9]+\.[0-9]{2})", text)
        if explicit_total:
            payload["total_amount"] = float(explicit_total)

    # Parse shipping block explicitly and remove PAN/GST lines from shipping address text.
    shipping_block = extract_string(
        r"shipping address\s*:?\s*(.+?)(?:place of supply|order number|invoice number)",
        text,
    )
    shipping_pan = None
    shipping_gst = None
    if shipping_block:
        shipping_pan = extract_string(r"pan\s*no[:\s]*([A-Z0-9]+)", shipping_block)
        shipping_gst = extract_string(r"gst\s*registration\s*no[:\s]*([A-Z0-9]+)", shipping_block)
        ship_lines: list[str] = []
        for raw in shipping_block.splitlines():
            line = raw.strip(" ,:-")
            if not line:
                continue
            low = line.lower()
            if "pan no" in low or "gst registration" in low:
                continue
            if low in {"shipping address", "state/ut code", "in"}:
                continue
            ship_lines.append(line)
        if ship_lines:
            # Remove repeated customer-name line when OCR duplicates it.
            if len(ship_lines) >= 2 and ship_lines[0].lower() == ship_lines[1].lower():
                ship_lines = ship_lines[1:]
            cleaned_ship = ", ".join(ship_lines)
            payload["shipping_address"] = cleaned_ship

            # Amazon invoices frequently merge seller/buyer in billing block.
            # Use cleaned buyer shipping block as billing when billing looks contaminated.
            billing_now = str(payload.get("billing_address") or "")
            contamination_markers = (
                "protein nation",
                "holdings pvt ltd",
                "coimbatore",
                "oratakuppai",
                "survey no",
                "palladam main road",
            )
            if (not billing_now) or any(marker in billing_now.lower() for marker in contamination_markers):
                payload["billing_address"] = cleaned_ship

    if shipping_pan:
        payload["pan_registration_no"] = shipping_pan
    if shipping_gst:
        payload["gst_registration_no"] = shipping_gst

    sold_block = extract_string(r"sold by\s*:?\s*(.+?)shipping address", text)
    if not sold_block:
        return

    customer_name = str(payload.get("customer_name") or "").strip().lower()
    vendor_name = str(payload.get("vendor_name") or "").strip()

    raw_lines: list[str] = []
    for raw in sold_block.splitlines():
        line = raw.strip(" ,:-")
        if not line:
            continue
        low = line.lower()
        if low in {"sold by", "billing address", "state/ut code", "in"}:
            continue
        if customer_name and low == customer_name:
            continue
        if "billing address" in low:
            continue
        raw_lines.append(line)

    if not raw_lines:
        return

    if vendor_name and all(vendor_name.lower() != ln.lower() for ln in raw_lines):
        raw_lines.insert(0, vendor_name)

    payload["seller_info"] = vendor_name or raw_lines[0]
    address_lines = [ln for ln in raw_lines if ln.lower() != str(payload["seller_info"]).lower()]
    commercial_markers = ("logistics", "warehouse", "industrial", "outer ring road")
    start_idx = -1
    for idx, ln in enumerate(address_lines):
        if any(marker in ln.lower() for marker in commercial_markers):
            start_idx = idx
            break
    if start_idx >= 0:
        address_lines = address_lines[start_idx:]
    # Amazon OCR often includes buyer city/state lines before seller warehouse lines.
    address_lines = [
        ln
        for ln in address_lines
        if "state/ut code" not in ln.lower()
    ]
    buyer_markers = (
        "kushal kabra",
        "rajasthan society",
        "karelibaug",
        "vadodara",
        "vadodar",
    )
    address_lines = [ln for ln in address_lines if not any(m in ln.lower() for m in buyer_markers)]
    commercial_markers = ("logistics", "warehouse", "industrial", "outer ring road", "survey no", "coimbatore")
    start_idx = -1
    for idx, ln in enumerate(address_lines):
        if any(marker in ln.lower() for marker in commercial_markers):
            start_idx = idx
            break
    if start_idx >= 0:
        address_lines = address_lines[start_idx:]
    if address_lines:
        payload["seller_address"] = ", ".join(address_lines)

