from typing import Any, Dict


def answer_question(question: str, document_type: str, data: Dict[str, Any]) -> str:
    q = question.lower()

    if document_type == "invoice":
        if "total" in q:
            return f"Total amount is {data.get('total_amount')}."
        if "invoice number" in q or "number" in q:
            return f"Invoice number is {data.get('invoice_number')}."
        if "due" in q:
            return f"Due date is {data.get('due_date')}."
        return "I can answer invoice questions like total amount, invoice number, and due date."

    if document_type == "bank_statement":
        if "closing" in q:
            return f"Closing balance is {data.get('closing_balance')}."
        if "opening" in q:
            return f"Opening balance is {data.get('opening_balance')}."
        if "transaction" in q:
            tx_count = len(data.get("transactions") or [])
            return f"There are {tx_count} parsed transactions."
        return "I can answer bank statement questions like opening/closing balance and transaction count."

    return "Document type is unknown, so I cannot answer accurately yet."

