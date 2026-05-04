import camelot


def extract_invoice_tables(pdf_path: str):
    import re

    try:
        tables = camelot.read_pdf(pdf_path, pages="all", flavor="stream")
    except Exception:
        return []

    def _looks_like_date_cell(raw: str) -> bool:
        s = (raw or "").strip().lower()
        if not s:
            return False
        if any(m in s for m in ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]):
            return True
        if re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", s):
            return True
        if re.search(r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b", s):
            return True
        return False

    def _to_float(value: object):
        if value is None:
            return None
        s = str(value).strip()
        if not s:
            return None
        if _looks_like_date_cell(s):
            return None
        s = s.replace("₹", "").replace("Rs.", "").replace("Rs", "")
        s = s.replace(",", " ")
        s = re.sub(r"\s+", "", s)
        # keep only first numeric-looking token
        m = re.search(r"(\d+(?:\.\d+)?)", s)
        if not m:
            return None
        try:
            return float(m.group(1))
        except Exception:
            return None

    def _looks_like_unit_quantity_cell(raw: str) -> bool:
        s = (raw or "").strip().lower()
        if not s:
            return False
        # Common units seen in invoices / shipping slips.
        units = ["kg", "g", "gm", "pcs", "pc", "qty", "nos", "no", "ltr", "ml", "cm", "mm"]
        return any(u in s for u in units) and any(ch.isdigit() for ch in s)

    def _looks_like_line_item_header(row_lower: list[str]) -> bool:
        joined = " ".join(row_lower)
        has_desc = any(k in joined for k in ["description", "item", "particular", "service"])
        has_qty = any(k in joined for k in ["qty", "quantity"])
        has_amt = any(k in joined for k in ["amount", "total", "sub total", "subtotal"])
        has_price = any(k in joined for k in ["price", "rate", "unit price"])
        return has_desc and (has_qty or has_price) and has_amt

    def _clean_description(desc: str) -> str:
        lines = [ln.strip() for ln in str(desc or "").splitlines() if ln and str(ln).strip()]
        cleaned: list[str] = []
        drop_markers = [
            "fsn:",
            "hsn",
            "hsn/sac",
            "igst",
            "cgst",
            "sgst",
            "shipping and handling",
            "total items",
            "product title",
        ]
        for ln in lines:
            low = ln.lower()
            if any(m in low for m in drop_markers):
                continue
            cleaned.append(ln)
        out = " ".join(cleaned).strip()
        out = re.sub(r"\s+", " ", out)
        # Keep descriptions readable for export; avoid huge merged blocks.
        if len(out) > 140:
            out = out[:140].rstrip(" ,.-")
        return out

    results = []
    for table in tables:
        df = table.df
        raw_rows = [[str(c).strip() for c in r] for r in df.values.tolist() if r]
        raw_rows = [r for r in raw_rows if any(c for c in r)]
        if not raw_rows:
            continue

        # Find a likely header row and only parse rows after it.
        header_idx = None
        for i, r in enumerate(raw_rows[:12]):
            r_lower = [c.lower() for c in r]
            if _looks_like_line_item_header(r_lower):
                header_idx = i
                break

        # If no line-item header found, aggressively skip "key-value" header tables.
        if header_idx is None:
            sample_text = " ".join(" ".join(c.lower() for c in row) for row in raw_rows[:15])
            kv_markers = [
                "invoice number",
                "order number",
                "invoice date",
                "due date",
                "total due",
                "from:",
                "to:",
                "bill to",
                "ship to",
                "billed from",
                "billed to",
            ]
            if sum(1 for k in kv_markers if k in sample_text) >= 2:
                continue

        header_row = raw_rows[header_idx] if header_idx is not None else None
        header_lower = [c.lower() for c in header_row] if header_row else None

        def _find_col(keys: list[str]) -> int | None:
            if not header_lower:
                return None
            for idx, cell in enumerate(header_lower):
                if any(k in cell for k in keys):
                    return idx
            return None

        desc_idx = _find_col(["description", "item", "particular", "service"])
        qty_idx = _find_col(["qty", "quantity"])
        price_idx = _find_col(["price", "rate", "unit price"])
        amount_idx = _find_col(["amount", "total", "sub total", "subtotal"])

        data_rows = raw_rows[header_idx + 1 :] if header_idx is not None else raw_rows

        rows = []
        for r in data_rows:
            if len(r) < 3:
                continue
            def _get(i: int | None, default: str = "") -> str:
                if i is None:
                    return default
                if i < 0 or i >= len(r):
                    return default
                return (r[i] or "").strip()

            desc = _get(desc_idx, (r[0] or "").strip())
            qty = _get(qty_idx, (r[1] or "").strip() if len(r) > 1 else "")
            price = _get(price_idx, (r[2] or "").strip() if len(r) > 2 else "")
            amt = _get(amount_idx, (r[-1] or "").strip())
            desc = _clean_description(desc)

            # Skip obvious non-line-item noise.
            low_desc = desc.lower()
            if not desc or low_desc in {"description", "item", "particulars"}:
                continue
            if any(tok in low_desc for tok in [
                "bill of supply",
                "billing",
                "billed",
                "address",
                "gst",
                "order number",
                "item(s) total",
                "total value",
                "sub total",
            ]):
                continue

            amount_val = _to_float(amt)
            price_val = _to_float(price)
            qty_val = _to_float(qty)

            # Zomato-like rows often encode quantity in description prefix ("3 x Paneer ...").
            m_qty = re.match(r"^\s*(\d+(?:\.\d+)?)\s*x\s+", desc, flags=re.I)
            if m_qty:
                try:
                    desc_qty = float(m_qty.group(1))
                    if desc_qty > 0:
                        qty_val = desc_qty
                except Exception:
                    pass

            # If this "price" cell contains units (e.g. "1.0 KG"), it's not a unit price.
            if price_val is not None and _looks_like_unit_quantity_cell(price):
                price_val = None

            # Must look like a purchasable line: has amount and some alphabetic description.
            if amount_val is None:
                # Continuation line: merge into previous description when possible.
                if rows and desc and any(ch.isalpha() for ch in desc) and len(desc) >= 3:
                    low = desc.lower()
                    stop_tokens = [
                        "consignor",
                        "consignee",
                        "place of origin",
                        "destination",
                        "registration",
                        "goods carriage",
                        "vehicle",
                        "transport",
                        "gstin",
                        "pan",
                        "invoice",
                        "order",
                    ]
                    if any(t in low for t in stop_tokens):
                        continue
                    rows[-1]["description"] = (rows[-1].get("description") or "").rstrip() + " " + desc
                continue
            if amount_val <= 0:
                continue
            if not any(ch.isalpha() for ch in desc) or len(desc) < 3:
                continue
            # Drop rows that are "totals/fees" without any qty/price structure.
            if qty_val is None and price_val is None:
                continue

            # Derive unit price when missing and qty is known.
            if price_val is None and qty_val and qty_val > 0:
                try:
                    price_val = round(float(amount_val) / float(qty_val), 2)
                except Exception:
                    price_val = None

            rows.append(
                {
                    "description": desc,
                    "quantity": qty_val,
                    "price": price_val,
                    "amount": amount_val,
                }
            )

        if rows:
            results.append(rows)

    return results

