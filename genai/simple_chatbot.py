import os
from typing import Any, Dict, List


def json_to_text(data: Any) -> str:
    """
    Converts extracted JSON/dict/list into readable text suitable for LLM context.
    """
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    if isinstance(data, list):
        return "\n\n".join([json_to_text(x) for x in data if x is not None])
    if isinstance(data, dict):
        parts: List[str] = []
        doc_type = data.get("document_subtype") or data.get("document_type") or ""
        if doc_type:
            parts.append(f"Document: {doc_type}")
        for k, v in data.items():
            if k in {"raw_text"}:
                continue
            if isinstance(v, (dict, list)):
                continue
            if v is None or v == "":
                continue
            parts.append(f"{k}: {v}")
        # Add line items if present
        line_items = data.get("line_items") or []
        if isinstance(line_items, list) and line_items:
            parts.append("Line items:")
            for it in line_items[:50]:
                if not isinstance(it, dict):
                    continue
                desc = it.get("description")
                total = it.get("total")
                qty = it.get("quantity")
                parts.append(f"- {desc} | qty={qty} | total={total}")
        # Add bank transactions if present
        txs = data.get("transactions") or []
        if isinstance(txs, list) and txs:
            parts.append("Transactions:")
            for tx in txs[:100]:
                if not isinstance(tx, dict):
                    continue
                parts.append(f"- {tx.get('date')} | {tx.get('description')} | {tx.get('amount')} | bal={tx.get('balance')}")
        return "\n".join(parts)
    return str(data)


def _llm_answer(question: str, context: str) -> str:
    """
    Groq via OpenAI-compatible API if GROQ_API_KEY is set.
    Otherwise, fallback to a very simple local heuristic.
    """
    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        from openai import OpenAI

        client = OpenAI(
            api_key=groq_key,
            base_url=os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        )
        model = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
        messages = [
            {
                "role": "system",
                "content": "You are a helpful financial assistant. Answer using only the provided context. If missing, say you don't know.",
            },
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ]
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0.2)
        return (resp.choices[0].message.content or "").strip()

    # Local fallback: keyword-based extraction
    q = question.lower()
    if "total" in q or "amount" in q:
        for line in context.splitlines():
            if "total_amount" in line or line.lower().startswith("total"):
                return line
    if "invoice" in q and "number" in q:
        for line in context.splitlines():
            if "invoice_number" in line:
                return line
    if "gst" in q:
        hits = [ln for ln in context.splitlines() if "gst" in ln.lower()]
        if hits:
            return "\n".join(hits[:10])
    return "I couldn't answer confidently without an LLM key. Set GROQ_API_KEY to enable the LLM."


def simple_chat(question: str, data: Any) -> str:
    context = json_to_text(data)
    return _llm_answer(question, context)

