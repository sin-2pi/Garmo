"""Trainer-knowledge RAG: PDF -> chunks -> Ollama embeddings -> sqlite-vec; and retrieval."""
import os
import re

import ollama
from pypdf import PdfReader

from . import db

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def extract_text(path):
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return re.sub(r"\s+", " ", text).strip()


def chunk(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    step = size - overlap
    return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size].strip()]


def embed(text, prefix):
    # nomic-embed-text wants task prefixes; harmless for other models.
    resp = ollama.embed(model=db.EMBED_MODEL, input=f"{prefix}{text}")
    return resp["embeddings"][0]


def ingest(conn, path, source=None):
    """Chunk + embed a PDF into the store. Returns number of chunks added."""
    source = source or os.path.basename(path)
    chunks = chunk(extract_text(path))
    for i, c in enumerate(chunks):
        db.store_chunk(conn, source, i, c, embed(c, "search_document: "))
    return len(chunks)


def retrieve(conn, query, k=5):
    """Return the k most relevant trainer passages (text strings) for a query."""
    return [text for text, _dist in db.knn(conn, embed(query, "search_query: "), k)]
