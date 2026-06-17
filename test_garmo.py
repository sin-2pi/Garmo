"""Offline self-checks (no Ollama/Garmin needed). Run: python test_garmo.py"""
import json
import os
import tempfile

from garmo import db, insights, rag


def _vec(*nonzero):
    """Build a 768-d unit-ish vector with given (index, value) pairs."""
    v = [0.0] * db.EMBED_DIM
    for i, val in nonzero:
        v[i] = val
    return v


def test_knn_roundtrip():
    """sqlite-vec KNN + chunk join returns the nearest passage first — no Ollama."""
    path = os.path.join(tempfile.mkdtemp(), "knn.db")
    conn = db.connect(path)
    db.init_db(conn)
    db.store_chunk(conn, "a.pdf", 0, "interval training builds VO2max", _vec((0, 1.0)))
    db.store_chunk(conn, "a.pdf", 1, "sleep drives recovery and adaptation", _vec((1, 1.0)))
    hits = db.knn(conn, _vec((0, 0.9)), k=2)
    assert hits, "expected KNN hits"
    text, source, _dist = hits[0]  # knn returns (text, source, distance)
    assert text == "interval training builds VO2max", hits
    assert source == "a.pdf", hits
    assert db.chunk_count(conn) == 2


def test_metrics_summary():
    """Deterministic summary is computed in code, not by the LLM."""
    path = os.path.join(tempfile.mkdtemp(), "m.db")
    conn = db.connect(path)
    db.init_db(conn)
    for date, steps, rhr, sleep_h in [("2026-06-14", 8000, 52, 7), ("2026-06-15", 12000, 50, 8)]:
        db.upsert_daily(conn, {
            "date": date, "steps": steps, "resting_hr": rhr,
            "sleep_seconds": sleep_h * 3600, "sleep_score": 80,
            "stress_avg": 30, "body_battery": 70, "raw": "{}",
        })
    db.upsert_activity(conn, {
        "activity_id": 1, "date": "2026-06-15", "type": "running",
        "duration_s": 1800, "distance_m": 5000, "avg_hr": 150, "max_hr": 170,
        "calories": 400, "raw": json.dumps({}),
    })
    s = insights.metrics_summary(conn)
    assert "Avg sleep: 7.5 h" in s, s
    assert "Avg steps: 10,000/day" in s, s
    assert "running: 5.0 km" in s, s


def test_chunk():
    """Sentence-aware chunker: clean boundaries, bounded size, full coverage."""
    sents = [f"Sentence number {i} about training and recovery." for i in range(40)]
    text = " ".join(sents)
    cs = rag.chunk(text, size=120, overlap=30)
    assert len(cs) > 1, "expected multiple chunks"
    assert all(len(c) <= 120 + 30 + 1 for c in cs), [len(c) for c in cs]
    assert all(c.rstrip().endswith((".", "!", "?")) for c in cs), cs  # no mid-sentence cuts
    joined = " ".join(cs)
    assert all(s in joined for s in sents), "every sentence must survive chunking"


def test_extract_text_markdown():
    """Non-PDF files (md/txt) are read directly, whitespace-normalized."""
    p = os.path.join(tempfile.mkdtemp(), "notes.md")
    with open(p, "w") as f:
        f.write("# Heading\n\nInterval   training\tbuilds VO2max.\n")
    assert rag.extract_text(p) == "# Heading Interval training builds VO2max."


def test_chat_history():
    """Conversations + messages roundtrip and delete cleanly."""
    path = os.path.join(tempfile.mkdtemp(), "chat.db")
    conn = db.connect(path)
    db.init_db(conn)
    cid = db.new_conversation(conn, "Am I overtraining?")
    db.add_message(conn, cid, "user", "Am I overtraining?")
    db.add_message(conn, cid, "assistant", "Your load looks sustainable.")
    msgs = db.get_messages(conn, cid)
    assert [m["role"] for m in msgs] == ["user", "assistant"], msgs
    assert db.list_conversations(conn)[0]["title"] == "Am I overtraining?"
    db.delete_conversation(conn, cid)
    assert db.list_conversations(conn) == []
    assert db.get_messages(conn, cid) == []  # children gone too


if __name__ == "__main__":
    test_knn_roundtrip()
    test_metrics_summary()
    test_chunk()
    test_extract_text_markdown()
    test_chat_history()
    print("OK")
