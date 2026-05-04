import re
from typing import Any, Callable, Dict


def apply_zomato_parser(
    payload: Dict[str, Any],
    text: str,
    helpers: Dict[str, Callable[..., Any]],
) -> None:
    extract_string = helpers["extract_string"]
    extract_labeled_amount = helpers["extract_labeled_amount"]

    lower = text.lower()
    payload["invoice_number"] = payload.get("invoice_number") or extract_string(
        r"invoice\s*no\.?\s*[:#]?\s*([A-Z0-9\-\/]+)",
        text,
    )
    payload["invoice_date"] = payload.get("invoice_date") or extract_string(
        r"invoice\s*date[^0-9]{0,20}([0-9]{2}[\/\-][0-9]{2}[\/\-][0-9]{4})",
        text,
    ) or extract_string(r"dated\s*([0-9]{4}[\/\-][0-9]{2}[\/\-][0-9]{2})", text)
    payload["seller_name"] = extract_string(
        r"restaurant\s*name\s*[:=\-]\s*([A-Za-z0-9 &.,'()/-]+)",
        text,
    ) or payload.get("seller_name")
    if not payload.get("seller_name"):
        issuer_name = extract_string(
            r"(ETERNAL LIMITED(?:\s*\(FORMERLY KNOWN AS ZOMATO LIMITED\))?)",
            text,
        ) or extract_string(r"(ZOMATO LIMITED)", text)
        if issuer_name:
            payload["seller_name"] = issuer_name.strip()
    payload["vendor_name"] = payload.get("seller_name") or payload.get("vendor_name")
    payload["seller_info"] = extract_string(
        r"for\s+(eternal limited.*?zomato limited)\s*",
        text,
    ) or payload.get("seller_info")
    payload["customer_name"] = extract_string(
        r"customer name\s*[:=]\s*([A-Za-z .'-]+)",
        text,
    ) or payload.get("customer_name")
    delivery = extract_string(
        r"delivery address\s*[:=]\s*(.+?)(?:state name|hsn code|service description|$)",
        text,
    )
    if delivery:
        payload["billing_address"] = delivery.replace("\n", " ").strip(" ,.")
        payload["shipping_address"] = payload["billing_address"]
    payload["place_of_supply"] = extract_string(
        r"state name\s*&\s*place of supply\s*[:=]\s*([A-Za-z]+)",
        text,
    ) or payload.get("place_of_supply")
    if not payload.get("place_of_supply"):
        payload["place_of_supply"] = extract_string(
            r"place of supply\s*[:=]\s*([A-Za-z]+)",
            text,
        ) or payload.get("place_of_supply")
    payload["billing_state_code"] = payload.get("billing_state_code") or extract_string(
        r"place of supply\s*[:=]\s*[A-Za-z]+\((\d{1,2})\)",
        text,
    )
    payload["shipping_state_code"] = payload.get("shipping_state_code") or payload.get("billing_state_code")
    if payload.get("place_of_supply") and not payload.get("place_of_delivery"):
        payload["place_of_delivery"] = payload["place_of_supply"]
    payload["order_number"] = payload.get("order_number") or extract_string(
        r"order id\s*[:#]?\s*([0-9]{8,})",
        text,
    )
    payload["seller_pan"] = (
        extract_string(r"(?:zomato|eternal)\s*pan\s*[:=]\s*([A-Z0-9]+)", text)
        or payload.get("seller_pan")
    )
    payload["seller_gst"] = (
        extract_string(r"(?:zomato|eternal)\s*gst\s*[:=]\s*([A-Z0-9]+)", text)
        or extract_string(r"gstin\s*[:=]\s*([A-Z0-9]+)", text)
        or payload.get("seller_gst")
    )
    payload["cin"] = (
        extract_string(r"(?:zomato|eternal)\s*cin\s*[:=]\s*([A-Z0-9]+)", text)
        or extract_string(r"\bcin\s*[:=]\s*([A-Z0-9]+)", text)
        or payload.get("cin")
    )
    payload["fssai_license"] = extract_string(
        r"(?:zomato|eternal)\s*fssai\s*[:=]\s*([0-9A-Z\-]+)",
        text,
    ) or payload.get("fssai_license")
    payload["pan_registration_no"] = payload.get("pan_registration_no") or payload.get("seller_pan")
    payload["gst_registration_no"] = payload.get("gst_registration_no") or payload.get("seller_gst")
    issuer_address = None
    m = re.search(r"(?:^|\n)\s*address\s*:\s*(.+?)\s*pan\s*:", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        issuer_address = " ".join([ln.strip(" ,.") for ln in m.group(1).splitlines() if ln.strip()])
        campus_tail = extract_string(r"(campus,\s*vadiwadi,\s*vadodara\s*390023)", text)
        if campus_tail and campus_tail.lower() not in issuer_address.lower():
            issuer_address = f"{issuer_address}, {campus_tail}"
    restaurant_address = extract_string(
        r"restaurant address\s*[:=]\s*(.+?)(?:restaurant gstin|invoice no|customer name)",
        text,
    )
    comm_address = extract_string(
        r"communication address\s*:\s*(.+?)(?:please refer|$)",
        text,
    )
    payload["seller_address"] = issuer_address or comm_address or restaurant_address or payload.get("seller_address")
    payload["total_amount"] = extract_labeled_amount(text, ["amount of inr", "total value"]) or payload.get("total_amount")

    cgst_vals = [float(v) for v in re.findall(r"cgst[^\n\r]{0,20}?([0-9]{1,3}\.[0-9]{2,3})", lower)]
    sgst_vals = [float(v) for v in re.findall(r"sgst[^\n\r]{0,20}?([0-9]{1,3}\.[0-9]{2,3})", lower)]
    cgst_vals = [v for v in cgst_vals if v > 5]
    sgst_vals = [v for v in sgst_vals if v > 5]
    if cgst_vals and sgst_vals:
        payload["total_tax"] = round(max(cgst_vals) + max(sgst_vals), 3)
        payload["tax"] = payload["total_tax"]
    else:
        net = extract_labeled_amount(text, ["net value"])
        if payload.get("total_amount") and net and float(payload["total_amount"]) > float(net):
            payload["total_tax"] = round(float(payload["total_amount"]) - float(net), 3)
            payload["tax"] = payload["total_tax"]
    if payload.get("total_tax") and payload.get("total_amount") and float(payload["total_tax"]) > float(payload["total_amount"]):
        nets = [float(x) for x in re.findall(r"\d+\.\d{1,3}", text)]
        nets = [x for x in nets if payload.get("total_amount") and 0 < x < float(payload["total_amount"])]
        if nets:
            payload["total_tax"] = round(float(payload["total_amount"]) - max(nets), 3)
            payload["tax"] = payload["total_tax"]
    payload["amount_in_words"] = extract_string(
        r"amount\s*\(in words\)\s*[:=]\s*([A-Za-z \-]+only)",
        text,
    ) or payload.get("amount_in_words")
    if payload.get("seller_info"):
        normalized = str(payload["seller_info"]).upper().strip()
        if normalized.endswith("ZOMATO LIMITED") and not normalized.endswith(")"):
            normalized = normalized + ")"
        payload["seller_info"] = normalized

