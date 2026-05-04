from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from app.config import EXPORT_DIR


INVOICE_TEMPLATE_FIELDS = [
    "billing_address",
    "shipping_address",
    "invoice_type",
    "order_number",
    "invoice_number",
    "order_date",
    "invoice_details",
    "invoice_date",
    "seller_info",
    "pan_registration_no",
    "gst_registration_no",
    "cin",
    "fssai_license",
    "billing_state_code",
    "shipping_state_code",
    "place_of_supply",
    "place_of_delivery",
    "reverse_charge",
    "amount_in_words",
    "seller_name",
    "seller_address",
    "total_tax",
    "total_amount",
]

MISSING_SENTINELS = {"not available", "n/a", "na", "none", "null", "-"}


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except Exception:
        pass
    if isinstance(value, str):
        v = value.strip()
        if not v:
            return True
        if v.lower() in MISSING_SENTINELS:
            return True
    if isinstance(value, (list, dict)) and len(value) == 0:
        return True
    return False


def export_to_excel(document_id: str, document_type: str, data: Dict[str, Any]) -> Optional[str]:
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_path = EXPORT_DIR / f"{document_type}_{document_id}_{timestamp}.xlsx"

    if document_type == "invoice":
        rows = []
        for field in INVOICE_TEMPLATE_FIELDS:
            value = data.get(field)
            if _is_missing(value):
                value = ""
            rows.append({"Field": field, "Value": value})
        header_df = pd.DataFrame(rows)
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            header_df.to_excel(writer, index=False, sheet_name="invoice_data")
            line_items = data.get("line_items") or []
            if line_items:
                pd.DataFrame(line_items).to_excel(writer, index=False, sheet_name="line_items")
            charges = data.get("charges") or []
            if charges:
                pd.DataFrame(charges).to_excel(writer, index=False, sheet_name="charges")
            warnings = data.get("quality_warnings") or []
            if warnings:
                pd.DataFrame([{"warning": w} for w in warnings]).to_excel(
                    writer,
                    index=False,
                    sheet_name="quality_notes",
                )
        return str(out_path)

    if document_type == "bank_statement":
        statement = {k: v for k, v in data.items() if k != "transactions"}
        tx = data.get("transactions") or []
        tx_columns = ["date", "description", "amount", "balance"]
        if tx:
            tx_df = pd.DataFrame(tx)
            for col in tx_columns:
                if col not in tx_df.columns:
                    tx_df[col] = None
            tx_df = tx_df[tx_columns]
        else:
            # Always emit a transactions sheet so the file is not "summary only" with no grid.
            tx_df = pd.DataFrame(columns=tx_columns)
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            # List transactions first: Excel opens sheet 1 by default.
            tx_df.to_excel(writer, index=False, sheet_name="transactions")
            pd.DataFrame([statement]).to_excel(writer, index=False, sheet_name="statement_data")
        return str(out_path)

    return None

