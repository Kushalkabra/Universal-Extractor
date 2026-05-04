# Features Overview: RAG Chatbot, TF-IDF Classifier, and YOLO Detection

This document explains how three key features work in this project:

- RAG-based chatbot
- TF-IDF + Logistic Regression document classification
- YOLOv8 object detection

It also shows how they fit into the end-to-end extraction pipeline.

---

## 1) RAG-Based Chatbot

### What it does
The RAG chatbot answers user questions using information extracted from uploaded documents.
Instead of relying only on a general LLM response, it first retrieves relevant context from stored extraction outputs.

### Where it is implemented
- API routing: `app/main.py` (`/chat`)
- RAG logic: `genai/rag_chatbot.py`

### How it works in this project
1. During `/extract`, parsed document data is appended to in-memory `stored_data`.
2. When `/chat` is called without a specific `document_id`, backend uses RAG mode.
3. `genai/rag_chatbot.py`:
   - Converts stored documents into embeddings (sentence-transformers).
   - Indexes vectors with FAISS.
   - Retrieves top relevant chunks for the user query.
   - Sends retrieved context + question to the LLM (Groq/OpenAI-compatible client).
4. Backend returns the final answer.

### Why this helps
- Better factual grounding from your extracted data.
- More reliable cross-document Q&A.
- Scales better than searching raw OCR text manually for each question.

### Fallback behavior
If dependencies or keys are missing, API returns a safe error message instead of crashing.

---

## 2) TF-IDF + Logistic Regression Classification

### What it does
Classifies OCR text into one of:
- `invoice`
- `bank_statement`

### Where it is implemented
- Model module: `ml/document_classifier.py`
- Integration in classifier: `app/services/classifier.py`

### How it works
1. A small manual training set (`texts`, `labels`) is defined in `ml/document_classifier.py`.
2. `train_model()`:
   - Uses `TfidfVectorizer` to transform text into numeric vectors.
   - Trains `LogisticRegression` on those vectors.
3. Model and vectorizer are cached globally to avoid retraining on each request.
4. `predict_document(text)`:
   - Returns `unknown` for empty input.
   - Otherwise vectorizes text and predicts label.
5. `detect_document_type()` uses this prediction to route parsing logic.

### Why this helps
- More flexible than hardcoded keyword rules.
- Easier to improve over time by adding better training examples.

---

## 3) YOLOv8 Object Detection

### What it does
Runs optional object detection on uploaded images/PDF pages and saves annotated images with bounding boxes.

### Where it is implemented
- YOLO module: `vision/yolo_detect.py`
- Optional API integration: `app/main.py` (`ExtractRequest.use_yolo`)
- Frontend toggle: `streamlit_app.py`

### How it works
1. Loads pretrained model:
   - `YOLO("yolov8n.pt")`
2. If input is PDF:
   - Converts each page to image.
   - Runs YOLO per page.
3. If input is image:
   - Runs YOLO directly.
4. Keeps detections above confidence threshold (default 0.5).
5. Draws rectangle + label text (`class: confidence`) using OpenCV.
6. Saves outputs to:
   - `data/exports/yolo_detections/<document_id>/...`
7. Stores metadata in extraction output under:
   - `extracted_data["yolo_detection"]`

### Important note
YOLO is currently an optional enhancement/visualization step.  
The project still uses OCR text as the primary source for structured extraction and Excel generation.

---

## 4) End-to-End Pipeline (How all features connect)

1. User uploads file in Streamlit (`/upload`).
2. User triggers extraction (`/extract`) with optional `use_yolo=true`.
3. Backend flow:
   - (Optional) YOLO detection and annotated outputs.
   - OCR + text cleaning.
   - TF-IDF classification (`invoice` vs `bank_statement`).
   - Subtype detection for invoice brand parsers.
   - Type/subtype parser extracts structured fields.
   - Export to Excel template.
4. Chat flow:
   - With `document_id`: per-document chat logic.
   - Without `document_id`: RAG over accumulated extracted data.

---

## 5) Practical Tips

- If YOLO fails with import error, install dependency in active venv:
  - `pip install ultralytics`
- Improve classifier quality by expanding training examples in `ml/document_classifier.py`.
- For better RAG quality, keep extracted fields clean and consistent (parser quality directly impacts chatbot answers).

