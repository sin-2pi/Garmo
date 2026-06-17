"""Trainer-knowledge RAG: PDF -> chunks -> Ollama embeddings -> sqlite-vec; and retrieval."""
import os
import re

import ollama
from pypdf import PdfReader

from . import db

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def extract_text(path):
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:  # .md / .txt and friends — just read it
        with open(path, encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return re.sub(r"\s+", " ", text).strip()


def chunk(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Pack whole sentences into chunks (~size chars), carrying a few trailing
    sentences between them as overlap so context isn't lost at boundaries. Chunks
    start and end on sentence boundaries (a lone sentence longer than `size` is
    hard-split). Each chunk is <= size + overlap chars.

    # ponytail: regex sentence split; swap in a real segmenter only if retrieval quality demands.
    """
    sents = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        while len(s) > size:  # lone over-long sentence: hard-split it
            sents.append(s[:size])
            s = s[size:]
        if s.strip():
            sents.append(s.strip())

    chunks, cur, n = [], [], 0
    for s in sents:
        if cur and n + len(s) + 1 > size:
            chunks.append(" ".join(cur))
            keep, k = [], 0
            for t in reversed(cur):  # carry trailing whole sentences as overlap
                if k + len(t) + 1 > overlap:
                    break
                keep.insert(0, t)
                k += len(t) + 1
            cur, n = keep, k
        cur.append(s)
        n += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def embed(text, prefix, model=None):
    # nomic-embed-text wants task prefixes; harmless for other models.
    resp = ollama.embed(model=model or db.EMBED_MODEL, input=f"{prefix}{text}")
    return resp["embeddings"][0]


def embed_model(conn):
    """Active embed model: the saved setting, else the configured default.
    ponytail: one indirection so a Settings change takes effect without touching db.EMBED_MODEL."""
    return db.get_setting(conn, "embed_model", "") or db.EMBED_MODEL


def model_dim(model):
    """Output dimensionality of an embed model (one probe call). Used to warn before a
    switch that would mismatch the fixed vec0 table (EMBED_DIM) and break KNN."""
    return len(embed("x", "", model))


def ingest(conn, path, source=None, on_progress=None):
    """Chunk + embed a PDF/Markdown/text file into the store. Returns chunks added.

    on_progress(done, total): optional callback fired after each chunk is embedded,
    so callers can drive a progress bar.
    """
    source = source or os.path.basename(path)
    m = embed_model(conn)
    chunks = chunk(extract_text(path))
    for i, c in enumerate(chunks):
        db.store_chunk(conn, source, i, c, embed(c, "search_document: ", m))
        if on_progress:
            on_progress(i + 1, len(chunks))
    return len(chunks)


def retrieve(conn, query, k=5):
    """Return the k most relevant trainer passages as (text, source) for a query."""
    vec = embed(query, "search_query: ", embed_model(conn))
    return [(text, source) for text, source, _dist in db.knn(conn, vec, k)]
