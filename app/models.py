from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    timestamp: datetime


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    content_type: str
    saved_path: str


class ExtractRequest(BaseModel):
    document_id: str
    use_yolo: bool = False


class ChatRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=2)


class ParsedLineItem(BaseModel):
    description: str
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    net_amount: Optional[float] = None
    discount: Optional[float] = None
    tax_rate: Optional[float] = None
    tax_type: Optional[str] = None
    tax_amount: Optional[float] = None
    total: Optional[float] = None
    hsn_sac: Optional[str] = None


class InvoiceData(BaseModel):
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    due_date: Optional[str] = None
    vendor_name: Optional[str] = None
    customer_name: Optional[str] = None
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total_amount: Optional[float] = None
    currency: Optional[str] = None
    line_items: List[ParsedLineItem] = []


class Transaction(BaseModel):
    date: Optional[str] = None
    description: str
    amount: Optional[float] = None
    balance: Optional[float] = None


class BankStatementData(BaseModel):
    account_holder: Optional[str] = None
    account_number: Optional[str] = None
    statement_period: Optional[str] = None
    opening_balance: Optional[float] = None
    closing_balance: Optional[float] = None
    transactions: List[Transaction] = []


class ExtractResponse(BaseModel):
    document_id: str
    document_type: str
    document_subtype: str
    pages: int
    extracted_text_preview: str
    extracted_data: Dict[str, Any]
    excel_path: Optional[str] = None


class ChatResponse(BaseModel):
    document_id: str
    answer: str

