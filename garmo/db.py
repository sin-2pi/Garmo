"""SQLite store: training metrics + trainer-knowledge vectors in one file."""
import json
import os
import sqlite3
from datetime import datetime

import sqlite_vec
from sqlite_vec import serialize_float32

DB_PATH = os.environ.get("GARMO_DB", os.path.join(os.path.dirname(__file__), "..", "garmo.db"))
EMBED_MODEL = os.environ.get("GARMO_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("GARMO_CHAT_MODEL", "llama3.1:8b")
EMBED_DIM = 768  # nomic-embed-text. Change if you swap the embed model.

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS daily_metrics (
  date TEXT PRIMARY KEY,
  steps INTEGER, resting_hr INTEGER, sleep_seconds INTEGER,
  sleep_score INTEGER, stress_avg INTEGER, body_battery INTEGER,
  raw TEXT
);
CREATE TABLE IF NOT EXISTS activities (
  activity_id INTEGER PRIMARY KEY,
  date TEXT, type TEXT, duration_s REAL, distance_m REAL,
  avg_hr INTEGER, max_hr INTEGER, calories REAL, raw TEXT
);
CREATE TABLE IF NOT EXISTS goals (id INTEGER PRIMARY KEY CHECK (id = 1), text TEXT);
-- ponytail: one generic key/value table for every scalar setting (unit, sync_time,
-- last_sync, system_prompt) instead of a singleton table per feature.
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source TEXT, idx INTEGER, text TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{EMBED_DIM}]);
CREATE TABLE IF NOT EXISTS conversations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  title TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id INTEGER REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT, content TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(path=DB_PATH):
    conn = sqlite3.connect(path, check_same_thread=False)  # ponytail: single local user
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def init_db(conn):
    conn.executescript(SCHEMA)
    conn.commit()


# --- metrics -------------------------------------------------------------
def upsert_daily(conn, row):
    conn.execute(
        """INSERT INTO daily_metrics
           (date, steps, resting_hr, sleep_seconds, sleep_score, stress_avg, body_battery, raw)
           VALUES (:date,:steps,:resting_hr,:sleep_seconds,:sleep_score,:stress_avg,:body_battery,:raw)
           ON CONFLICT(date) DO UPDATE SET
             steps=excluded.steps, resting_hr=excluded.resting_hr,
             sleep_seconds=excluded.sleep_seconds, sleep_score=excluded.sleep_score,
             stress_avg=excluded.stress_avg, body_battery=excluded.body_battery, raw=excluded.raw""",
        row,
    )
    conn.commit()


def upsert_activity(conn, row):
    conn.execute(
        """INSERT INTO activities
           (activity_id, date, type, duration_s, distance_m, avg_hr, max_hr, calories, raw)
           VALUES (:activity_id,:date,:type,:duration_s,:distance_m,:avg_hr,:max_hr,:calories,:raw)
           ON CONFLICT(activity_id) DO UPDATE SET
             date=excluded.date, type=excluded.type, duration_s=excluded.duration_s,
             distance_m=excluded.distance_m, avg_hr=excluded.avg_hr, max_hr=excluded.max_hr,
             calories=excluded.calories, raw=excluded.raw""",
        row,
    )
    conn.commit()


def recent_daily(conn, days=30):
    return conn.execute(
        "SELECT * FROM daily_metrics ORDER BY date DESC LIMIT ?", (days,)
    ).fetchall()


def recent_activities(conn, limit=10):
    return conn.execute(
        "SELECT * FROM activities ORDER BY date DESC LIMIT ?", (limit,)
    ).fetchall()


# --- settings (generic key/value) ---------------------------------------
def get_setting(conn, key, default=""):
    r = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return r["value"] if r else default


def set_setting(conn, key, value):
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
    conn.commit()


def sync_due(now, target_hhmm, last_iso):
    """True if an auto-resync is due: schedule set, today's target passed, not yet synced
    today. Pure date math (no Streamlit), so it's unit-testable."""
    if not target_hhmm:
        return False
    target = datetime.strptime(target_hhmm, "%H:%M").replace(
        year=now.year, month=now.month, day=now.day)
    return now >= target and (not last_iso or datetime.fromisoformat(last_iso) < target)


# --- goals ---------------------------------------------------------------
# Stored as a JSON dict in the one goals.text column. ponytail: fixed fields,
# JSON in one column — no schema migration. 5k is kept as a string, not parsed.
def get_goals(conn):
    """Return goals as a dict. Legacy freeform text (pre-JSON) surfaces as {"other": ...}."""
    r = conn.execute("SELECT text FROM goals WHERE id = 1").fetchone()
    raw = r["text"] if r else ""
    if not raw:
        return {}
    try:
        d = json.loads(raw)
        return d if isinstance(d, dict) else {"other": raw}
    except (ValueError, TypeError):
        return {"other": raw}  # legacy freeform string


def set_goals(conn, goals):
    """Persist a goals dict."""
    conn.execute(
        "INSERT INTO goals (id, text) VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET text=excluded.text",
        (json.dumps(goals),),
    )
    conn.commit()


# --- trainer-knowledge vectors ------------------------------------------
def store_chunk(conn, source, idx, text, embedding):
    cur = conn.execute(
        "INSERT INTO chunks (source, idx, text) VALUES (?, ?, ?)", (source, idx, text)
    )
    conn.execute(
        "INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
        (cur.lastrowid, serialize_float32(embedding)),
    )
    conn.commit()


def chunk_count(conn):
    return conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"]


# --- chat history --------------------------------------------------------
def new_conversation(conn, title):
    cur = conn.execute("INSERT INTO conversations (title) VALUES (?)", (title[:80],))
    conn.commit()
    return cur.lastrowid


def add_message(conn, conversation_id, role, content):
    conn.execute(
        "INSERT INTO messages (conversation_id, role, content) VALUES (?, ?, ?)",
        (conversation_id, role, content),
    )
    conn.commit()


def list_conversations(conn, limit=30):
    return conn.execute(
        "SELECT id, title FROM conversations ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def get_messages(conn, conversation_id):
    return conn.execute(
        "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,)
    ).fetchall()


def delete_conversation(conn, conversation_id):
    # No FK cascade (SQLite needs PRAGMA foreign_keys=ON); delete children explicitly.
    conn.execute("DELETE FROM messages WHERE conversation_id=?", (conversation_id,))
    conn.execute("DELETE FROM conversations WHERE id=?", (conversation_id,))
    conn.commit()


def knn(conn, embedding, k=5):
    """Return [(text, source, distance), ...] for the k nearest trainer chunks."""
    hits = conn.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        (serialize_float32(embedding), k),
    ).fetchall()
    out = []
    for h in hits:
        row = conn.execute("SELECT text, source FROM chunks WHERE id = ?", (h["rowid"],)).fetchone()
        if row:
            out.append((row["text"], row["source"], h["distance"]))
    return out
