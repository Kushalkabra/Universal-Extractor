import re
from typing import Any, Callable, Dict


def _sanitize_block(value: str | None) -> str | None:
    if not value:
        return None
    v = re.sub(r"\s+", " ", value).strip(" ,")
    banned = [
        "registration number mentioned",
        "authorized signatory",
        "details of goods transported",
        "declaration",
    ]
    if any(b in v.lower() for b in banned):
        return None
    if len(v) > 280:
        return None
    return v


def _extract_block(text: str, start_label: str, stop_labels: list[str]) -> str | None:
    stop = "|".join(stop_labels)
    m = re.search(rf"(?:{start_label})\s*:?\s*(.+?)(?:{stop}|$)", text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    return m.group(1).strip()


def apply_flipkart_parser(
    payload: Dict[str, Any],
    text: str,
    helpers: Dict[str, Callable[..., Any]],
) -> None:
    extract_string = helpers["extract_string"]
    extract_labeled_amount = helpers["extract_labeled_amount"]

    sold_by_name = extract_string(r"sold by\s*:\s*([A-Za-z0-9 &.,'-]+)", text)
    ship_from_block = extract_string(
        r"ship-from address\s*:\s*(.+?)(?:gstin|fssai|invoice number|order id|bill to)",
        text,
    )
    if sold_by_name:
        payload["seller_name"] = sold_by_name.strip(" ,")
        payload["vendor_name"] = payload["seller_name"]
        payload["seller_info"] = payload["seller_name"]
    if ship_from_block:
        lines = [ln.strip(" ,.") for ln in ship_from_block.splitlines() if ln.strip()]
        lines = [ln for ln in lines if "ship-from address" not in ln.lower()]
        if lines:
            payload["seller_address"] = ", ".join(lines)
            if not payload.get("seller_info"):
                payload["seller_info"] = payload.get("seller_name") or lines[0]

    payload["invoice_number"] = payload.get("invoice_number") or extract_string(
        r"invoice number\s*#?\s*([A-Z0-9]+)",
        text,
    )
    payload["order_number"] = payload.get("order_number") or extract_string(
        r"order id\s*[:#]?\s*([0-9]{8,})",
        text,
    )
    payload["invoice_date"] = payload.get("invoice_date") or extract_string(
        r"invoice date\s*[:\-]?\s*([0-9\-\/]+)",
        text,
    )
    payload["order_date"] = payload.get("order_date") or extract_string(
        r"order date\s*[:\-]?\s*([0-9\-\/]+)",
        text,
    )
    payload["seller_name"] = payload.get("seller_name") or extract_string(
        r"sold by\s*[:\-]\s*([A-Za-z0-9 &.,'-]+)",
        text,
    )
    payload["vendor_name"] = payload.get("seller_name") or payload.get("vendor_name")
    payload["seller_pan"] = extract_string(r"pan\s*[:\-]\s*([A-Z0-9]+)", text) or payload.get("seller_pan")
    payload["seller_gst"] = extract_string(r"gstin\s*[-:]\s*([A-Z0-9]+)", text) or payload.get("seller_gst")
    payload["cin"] = extract_string(r"cin\s*[:\-]\s*([A-Z0-9]+)", text) or payload.get("cin")
    payload["fssai_license"] = extract_string(
        r"fssai license no\s*[-:]\s*([A-Z0-9]+)",
        text,
    ) or payload.get("fssai_license")
    payload["pan_registration_no"] = payload.get("pan_registration_no") or payload.get("seller_pan") or "Not Available"
    payload["gst_registration_no"] = payload.get("gst_registration_no") or payload.get("seller_gst") or "Not Available"

    bill_to = extract_string(r"bill to\s*(.+?)\s*ship to", text)
    ship_to = extract_string(
        r"ship to\s*(.+?)\s*(?:keep this invoice|order date|invoice date|phone|pan:|gross|taxable|igst|total|declaration)",
        text,
    )
    billed_to = _extract_block(
        text,
        r"billed to",
        ["shipped from", "shipped to", "particulars", "place of supply", "details of goods transported", "declaration"],
    )
    shipped_to = _extract_block(
        text,
        r"shipped to",
        ["particulars", "details of goods transported", "declaration", "registration no", "consignee details"],
    )
    if bill_to:
        lines = [ln.strip(" ,.") for ln in bill_to.splitlines() if ln.strip()]
        lines = [ln for ln in lines if "order date" not in ln.lower() and "invoice date" not in ln.lower() and "phone" not in ln.lower()]
        lines = [ln for ln in lines if not re.fullmatch(r"[0-9]{8,}", ln) and not re.fullmatch(r"[0-9A-Z]{10,}", ln)]
        if lines:
            payload["customer_name"] = next(
                (ln for ln in lines if re.search(r"[A-Za-z]{2,}", ln) and "order" not in ln.lower() and "invoice" not in ln.lower()),
                payload.get("customer_name"),
            )
            address_lines = [ln for ln in lines if ln != payload.get("customer_name")]
            payload["billing_address"] = _sanitize_block(", ".join(address_lines)) or payload.get("billing_address")
    if ship_to:
        lines = [ln.strip(" ,.") for ln in ship_to.splitlines() if ln.strip()]
        lines = [ln for ln in lines if "order date" not in ln.lower() and "invoice date" not in ln.lower() and "phone" not in ln.lower()]
        lines = [ln for ln in lines if not re.fullmatch(r"[0-9]{8,}", ln) and not re.fullmatch(r"[0-9A-Z]{10,}", ln)]
        if lines:
            address_lines = [ln for ln in lines if ln != payload.get("customer_name")]
            payload["shipping_address"] = _sanitize_block(", ".join(address_lines)) or payload.get("shipping_address")
    if billed_to and not payload.get("billing_address"):
        lines = [ln.strip(" ,.") for ln in billed_to.splitlines() if ln.strip()]
        lines = [ln for ln in lines if "state" not in ln.lower() and "gstin" not in ln.lower()]
        if lines:
            payload["billing_address"] = _sanitize_block(", ".join(lines))
            if not payload.get("customer_name"):
                payload["customer_name"] = lines[0]
    if shipped_to and not payload.get("shipping_address"):
        lines = [ln.strip(" ,.") for ln in shipped_to.splitlines() if ln.strip()]
        lines = [ln for ln in lines if "state" not in ln.lower() and "gstin" not in ln.lower()]
        lines = [ln for ln in lines if "instakartservice" not in ln.lower() and "flipkart india private limited" not in ln.lower()]
        if lines:
            payload["shipping_address"] = _sanitize_block(", ".join(lines))
    if payload.get("customer_name") and "order date" in str(payload.get("customer_name")).lower() and payload.get("shipping_address"):
        payload["customer_name"] = str(payload["shipping_address"]).split(",")[0].strip()
    if payload.get("billing_address") and str(payload["billing_address"]).count(",") > 20 and payload.get("shipping_address"):
        payload["billing_address"] = payload["shipping_address"]

    payload["total_amount"] = extract_labeled_amount(text, ["grand total", "total amount"]) or payload.get("total_amount")
    taxable_candidates = [float(x) for x in re.findall(r"\b([0-9]+\.[0-9]{2})\b", text)]
    if payload.get("total_amount") and taxable_candidates:
        total = float(payload["total_amount"])
        diffs = [round(total - x, 2) for x in taxable_candidates if 0 < x < total]
        plausible = [d for d in diffs if 0 < d < total and d < 1000]
        if plausible:
            payload["total_tax"] = max(plausible)
            payload["tax"] = payload["total_tax"]

    # Flipkart invoices often don't include these fields in this template.
    for k in [
        "billing_state_code",
        "shipping_state_code",
        "place_of_supply",
        "place_of_delivery",
        "reverse_charge",
    ]:
        if not payload.get(k):
            payload[k] = "Not Available"

