"""
Document type classification: OCR text -> "invoice" | "bank_statement" using TF-IDF + LogisticRegression.
"""

from typing import Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

texts = [
    # --- INVOICE (20 samples) ---
    "Amazon.in Tax Invoice Order Number 405-1234567 Sold By Cloudtail India",
    "Flipkart Internet Private Limited Invoice Number FXXXXX GST 29AABCF8078M1ZX",
    "Swiggy Invoice No SW-001 Order placed at 10/01/2024 Fee Breakup Item Total",
    "Zomato Tax Invoice on behalf of Restaurant GSTIN CGST SGST Amount in words",
    "Tax Invoice Bill of Supply Billing Address Shipping Address Place of Supply",
    "Grand Total Amount Payable IGST 18% HSN Code Invoice Date Order Date",
    "Sold By Seller Name PAN No GSTIN Billing State Code Reverse Charge Yes No",
    "Invoice Number IN-2024 Invoice Date 15-Jan-2024 Due Date Customer Name",
    "Blinkit Quick Commerce HSN CGST SGST Taxable Value Net Amount Total",
    "Vendor Name Bill From Ship From GSTIN CIN FSSAI License Amount in Words only",
    "Order ID 171-0000000 Tax Invoice Cash Memo Place of Delivery Karnataka 29",
    "Particulars Gross Amount Taxable Value CGST 9% SGST 9% Total Value",
    "Restaurant Name FSSAI Eternal Limited Zomato CIN PAN Customer Name Delivery Address",
    "Instakart Services FSN Sold By Ship From Address Bill To Ship To GSTIN",
    "Item Total Delivery Charges GST on Delivery Fee Grand Total Amount Payable",
    "Unit Price Discount Net Amount Tax Rate IGST Tax Amount Total Amount",
    "Place of Supply Gujarat 24 Shipping State Code Billing State Code 24",
    "Invoice for Swiggy Charges Order Delivered At Thanks for choosing Swiggy",
    "CIN U74999MH2015PTC seller address warehouse industrial outer ring road",
    "Amount in words Rupees Five Hundred only Grand Total 500.00 INR",
    # --- BANK STATEMENT (20 samples) ---
    "Account Statement Standard Chartered Bank Account Number 42710540422",
    "Opening Balance Closing Balance Transactions Debit Credit Date Description",
    "ATM Withdrawal NEFT Transfer IMPS UPI Ref No Available Balance",
    "Statement Date 31 Jan 2024 Account Holder MR SEENIVASAN Balance Forward",
    "Cheque Number Deposit Withdrawal Running Balance Value Date Transaction Date",
    "HDFC Bank Account Statement Period January 2024 to March 2024",
    "SBI Savings Account Passbook Transactions Dr Cr Balance",
    "ICICI Bank Statement Account No XXXXXXXXX4521 Net Banking",
    "UPI Payment Received From PhonePe Credit 500.00 Balance 12345.67",
    "Salary Credit NEFT INR 45000.00 Dr 0.00 Cr 45000.00 Bal 67890.00",
    "Debit Card Purchase Swiggy 350.00 Available Balance 9650.00",
    "Monthly Statement From 01-Apr-2024 To 30-Apr-2024 Opening 5000.00",
    "Axis Bank Account Summary Total Credits Total Debits Closing Balance",
    "Page 1 of 3 Statement of Account Transaction History Kotak Mahindra",
    "RTGS Transfer Outward Ref No AXISXXXXXXXX Amount 25000.00 Bal 75000.00",
    "Bank Deposits Are Covered Please Register Nomination Reward Points",
    "Passbook Entry Date Narration Chq Ref No Withdrawal Deposit Balance",
    "Interest Credit Quarterly FD Maturity Credit Dr Cr Running Balance",
    "Net Banking Transaction UPI ID VPA Reference Number Credit Debit",
    "Account Type Savings Current Balance Forward Total Withdrawals Deposits",
]

labels = [
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "invoice",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
    "bank_statement",
]

_tfidf_vectorizer, _lr_model = None, None


def train_model() -> Tuple[TfidfVectorizer, LogisticRegression]:
    global _tfidf_vectorizer, _lr_model

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, labels)

    _tfidf_vectorizer = vectorizer
    _lr_model = model
    return vectorizer, model


def predict_document(text: str) -> str:
    if text is None or not str(text).strip():
        return "unknown"

    if _tfidf_vectorizer is None or _lr_model is None:
        train_model()

    X = _tfidf_vectorizer.transform([text])
    label = _lr_model.predict(X)[0]
    return str(label)


if __name__ == "__main__":
    train_model()
    print(predict_document("Amazon order invoice total 500 GSTIN billing address"))
    print(predict_document("ATM withdrawal bank account opening balance closing balance"))
    print(predict_document("Flipkart invoice IGST 18% HSN grand total amount payable"))
    print(predict_document("NEFT credit salary deposit available balance statement"))

