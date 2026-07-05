"""
rag_utils.py
PDF text extraction, chunking, embedding (Sentence Transformers) and
similarity search (FAISS) for the "Chat with your PDF" feature.
"""

import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
_embed_model_cache = {}


def get_embedder():
    if "model" not in _embed_model_cache:
        _embed_model_cache["model"] = SentenceTransformer(_EMBED_MODEL_NAME)
    return _embed_model_cache["model"]


def extract_pdf_text(uploaded_file) -> str:
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return [c.strip() for c in chunks if c.strip()]


def build_faiss_index(chunks: list[str]):
    embedder = get_embedder()
    embeddings = embedder.encode(chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, embeddings


def retrieve_top_chunks(query: str, chunks: list[str], index, top_k: int = 4) -> list[str]:
    embedder = get_embedder()
    q_vec = embedder.encode([query]).astype("float32")
    distances, indices = index.search(q_vec, top_k)
    return [chunks[i] for i in indices[0] if i < len(chunks)]