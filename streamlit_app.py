import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.title("Document Intelligence Assistant")

st.header("Upload document")
uploaded = st.file_uploader("Upload PDF/JPG/PNG", type=["pdf", "jpg", "jpeg", "png", "webp"])
use_yolo = st.checkbox("Use YOLO object detection before OCR", value=False)

doc_id = st.session_state.get("document_id")

if uploaded is not None and st.button("Upload + Extract"):
    resp = requests.post(f"{API_URL}/upload", files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)})
    resp.raise_for_status()
    doc_id = resp.json()["document_id"]
    st.session_state["document_id"] = doc_id
    st.success(f"Uploaded. document_id={doc_id}")

    resp2 = requests.post(f"{API_URL}/extract", json={"document_id": doc_id, "use_yolo": use_yolo})
    resp2.raise_for_status()
    st.json(resp2.json())

st.header("💬 Chat with your documents")
user_input = st.text_input("Ask a question")

if st.button("Ask"):
    try:
        response = requests.post(f"{API_URL}/chat", json={"question": user_input}, timeout=60)
        payload = response.json()
        if response.ok:
            st.write(payload.get("answer"))
        else:
            st.error(payload.get("detail") or payload.get("answer") or f"HTTP {response.status_code}")
    except requests.exceptions.JSONDecodeError:
        st.error(f"Backend returned non-JSON response (HTTP {response.status_code}). Check FastAPI logs.")
    except requests.RequestException as exc:
        st.error(f"Request failed: {exc}")

