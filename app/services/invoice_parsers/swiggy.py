from typing import Any, Callable, Dict


def apply_swiggy_parser(
    payload: Dict[str, Any],
    text: str,
    helpers: Dict[str, Callable[..., Any]],
) -> None:
    extract_string = helpers["extract_string"]
    extract_labeled_amount = helpers["extract_labeled_amount"]
    extract_swiggy_invoice_total = helpers["extract_swiggy_invoice_total"]
    extract_gst_delivery_fee_amount = helpers["extract_gst_delivery_fee_amount"]

    payload["invoice_number"] = payload.get("invoice_number") or extract_string(
        r"invoice\s*no[:\s]*([A-Z0-9\-\/]+)",
        text,
    )
    payload["order_number"] = payload.get("order_number") or extract_string(
        r"order\s*(?:number|no)[:\s#]*([0-9\-]+)",
        text,
    )
    payload["order_date"] = payload.get("order_date") or extract_string(
        r"order placed at[:\s]*([0-9\/\-. ,APMapm]+)",
        text,
    )
    payload["invoice_date"] = payload.get("invoice_date") or extract_string(
        r"order delivered at[:\s]*([0-9\/\-. ,APMapm]+)",
        text,
    )
    payload["total_amount"] = extract_swiggy_invoice_total(text) or payload.get("total_amount")
    payload["total_tax"] = extract_gst_delivery_fee_amount(text) or payload.get("total_tax")
    payload["tax"] = payload.get("total_tax")
    payload["subtotal"] = extract_labeled_amount(text, ["item total", "subtotal", "net amount"]) or payload.get("subtotal")

