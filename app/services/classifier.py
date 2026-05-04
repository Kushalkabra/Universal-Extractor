from typing import Literal

from ml.document_classifier import predict_document


DocumentType = Literal["invoice", "bank_statement", "unknown"]
DocumentSubtype = Literal[
    "invoice_amazon",
    "invoice_swiggy",
    "invoice_zomato",
    "invoice_flipkart",
    "invoice_generic",
    "bank_statement_generic",
    "unknown",
]


def detect_document_type(text: str) -> DocumentType:
    """
    Route documents using TF-IDF + logistic regression on OCR text.
    "invoice" -> invoice extractor; "bank_statement" -> bank parser; else "unknown".
    """
    predicted_type = predict_document(text)
    if predicted_type == "invoice":
        return "invoice"
    if predicted_type == "bank_statement":
        return "bank_statement"
    return "unknown"


def detect_document_subtype(text: str, document_type: DocumentType) -> DocumentSubtype:
    lower = text.lower()

    if document_type == "invoice":
        is_amazon = ("amazon.in" in lower) or (
            "order number:" in lower and "tax invoice/bill of supply/cash memo" in lower
        )
        if is_amazon:
            return "invoice_amazon"
        if "swiggy" in lower or "invoice for swiggy charges" in lower:
            return "invoice_swiggy"
        if "zomato" in lower or "tax invoice on behalf of" in lower:
            return "invoice_zomato"
        if "flipkart" in lower or "instakart" in lower or "fsn:" in lower:
            return "invoice_flipkart"
        return "invoice_generic"

    if document_type == "bank_statement":
        return "bank_statement_generic"

    return "unknown"

