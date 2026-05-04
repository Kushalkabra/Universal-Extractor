import os
from typing import Any, List

import numpy as np


_INDEX = None
_CHUNKS: List[str] = []
_EMBEDDER = None


def _get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        model_name = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        _EMBEDDER = SentenceTransformer(model_name)
    return _EMBEDDER


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks


def store_documents(data: Any) -> None:
    """
    Convert JSON -> text -> chunks -> embeddings -> FAISS index.
    Rebuilds index each time for simplicity.
    """
    global _INDEX, _CHUNKS

    from genai.simple_chatbot import json_to_text

    if data is None:
        _INDEX = None
        _CHUNKS = []
        return

    text = json_to_text(data)
    chunks = _chunk_text(text)
    if not chunks:
        _INDEX = None
        _CHUNKS = []
        return

    embedder = _get_embedder()
    embeddings = embedder.encode(chunks, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype="float32")

    import faiss

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    _INDEX = index
    _CHUNKS = chunks


def _llm_answer(question: str, context: str) -> str:
    groq_key = os.environ.get("GROQ_API_KEY")
    if groq_key:
        try:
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
        except Exception as exc:
            msg = str(exc)
            if "invalid_api_key" in msg.lower() or "401" in msg:
                return (
                    "Groq API key is invalid (401). "
                    "Please update GROQ_API_KEY in .env and restart backend. "
                    "Fallback context preview:\n\n"
                    f"{context[:900]}"
                )
            return (
                "LLM call failed. Returning retrieved context preview instead.\n\n"
                f"{context[:900]}"
            )
    return (
        "GROQ_API_KEY is not set. Returning retrieved context preview:\n\n"
        f"{context[:900]}"
    )


def query_chatbot(question: str, top_k: int = 5) -> str:
    """
    Retrieve relevant chunks and ask LLM.
    """
    if not _INDEX or not _CHUNKS:
        return "No documents uploaded yet."

    embedder = _get_embedder()
    q_emb = embedder.encode([question], normalize_embeddings=True)
    q_emb = np.asarray(q_emb, dtype="float32")

    scores, idxs = _INDEX.search(q_emb, top_k)
    idxs = idxs[0].tolist()

    selected = []
    for i in idxs:
        if i < 0 or i >= len(_CHUNKS):
            continue
        selected.append(_CHUNKS[i])
    context = "\n\n---\n\n".join(selected)
    return _llm_answer(question, context)

