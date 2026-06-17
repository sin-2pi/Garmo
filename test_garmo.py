"""Offline self-checks (no Ollama/Garmin needed). Run: python test_garmo.py"""
import json
import os
import tempfile
from datetime import date, datetime

from garmo import db, insights, plan, rag


def _conn():
    conn = db.connect(os.path.join(tempfile.mkdtemp(), "t.db"))
    db.init_db(conn)
    return conn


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


def test_goals_roundtrip():
    """Structured goals persist as a dict and round-trip."""
    conn = _conn()
    goals = {"fivek": "22:30", "squat": 315, "bench": 225, "deadlift": 405, "other": "sleep 8h"}
    db.set_goals(conn, goals)
    assert db.get_goals(conn) == goals, db.get_goals(conn)


def test_goals_legacy():
    """A pre-JSON freeform goals string surfaces as {'other': ...} — back-compat."""
    conn = _conn()
    conn.execute("INSERT INTO goals (id, text) VALUES (1, ?)", ("Run a sub-20 5k by fall",))
    conn.commit()
    assert db.get_goals(conn) == {"other": "Run a sub-20 5k by fall"}, db.get_goals(conn)


def test_settings_roundtrip():
    """Generic key/value settings round-trip; missing keys return the default."""
    conn = _conn()
    assert db.get_setting(conn, "system_prompt", "fallback") == "fallback"
    db.set_setting(conn, "system_prompt", "be terse")
    assert db.get_setting(conn, "system_prompt") == "be terse"
    db.set_setting(conn, "system_prompt", "be kind")  # UPSERT overwrites
    assert db.get_setting(conn, "system_prompt") == "be kind"


def test_sync_due():
    """Auto-resync fires once after the daily target, not again the same day, off when unset."""
    after = datetime(2026, 6, 16, 8, 0)   # 08:00, target 07:00
    before = datetime(2026, 6, 16, 6, 0)  # 06:00, before target
    assert db.sync_due(after, "07:00", "") is True               # due, never synced
    assert db.sync_due(before, "07:00", "") is False             # target not yet passed
    assert db.sync_due(after, "", "") is False                   # schedule off
    already = datetime(2026, 6, 16, 7, 30).isoformat()
    assert db.sync_due(after, "07:00", already) is False         # already synced today
    yesterday = datetime(2026, 6, 15, 7, 30).isoformat()
    assert db.sync_due(after, "07:00", yesterday) is True        # last sync was yesterday


# --- living workout plans (pure logic — no Ollama) ----------------------
def test_current_week():
    """1-based week index from the plan start date."""
    assert plan.current_week("2026-06-15", date(2026, 6, 15)) == 1
    assert plan.current_week("2026-06-15", date(2026, 6, 21)) == 1   # day 6, still week 1
    assert plan.current_week("2026-06-15", date(2026, 6, 22)) == 2   # day 7 -> week 2
    assert plan.current_week("2026-06-15", date(2026, 7, 6)) == 4
    assert plan.current_week("2026-06-15", date(2026, 6, 10)) == 1   # before start clamps to 1


def test_todays_sessions():
    """Today's session by dayOfWeek match; rest day, block-complete, and empty states."""
    content = {"weeks": [
        {"week": 1, "days": [{"id": "w1d0", "dayOfWeek": 0, "session": "Intervals"},
                              {"id": "w1d1", "dayOfWeek": 2, "session": "Easy run"}]},
        {"week": 2, "days": [{"id": "w2d0", "dayOfWeek": 0, "session": "Tempo"}]},
    ]}
    start = "2026-06-15"  # a Monday
    status, days = plan.todays_sessions(content, start, date(2026, 6, 15))  # Mon wk1
    assert status == "active" and [d["id"] for d in days] == ["w1d0"], (status, days)
    status, days = plan.todays_sessions(content, start, date(2026, 6, 16))  # Tue wk1 -> rest
    assert status == "active" and days == [], (status, days)
    status, _ = plan.todays_sessions(content, start, date(2026, 7, 20))  # past wk2 -> complete
    assert status == "complete", status
    assert plan.todays_sessions({"weeks": []}, start, date(2026, 6, 15))[0] == "empty"


def test_should_adapt_noise_rejection():
    """A single spiked resting-HR day must NOT move the plan; a sustained 7d rise must."""
    spike = [{"resting_hr": 70, "sleep_seconds": None}] + \
            [{"resting_hr": 50, "sleep_seconds": None}] * 13
    assert plan.should_adapt(spike, {"weeks": []})[0] is False, "one spike should not trigger"
    rise = [{"resting_hr": 56, "sleep_seconds": None}] * 7 + \
           [{"resting_hr": 50, "sleep_seconds": None}] * 7
    triggered, reason = plan.should_adapt(rise, {"weeks": []})
    assert triggered is True and "resting HR up" in reason, (triggered, reason)


def test_should_adapt_feel():
    """The feel path fires on the mean of the last 3 done sessions, no-ops under 3."""
    hard = {"weeks": [{"week": 1, "days": [
        {"done": True, "feel": 9}, {"done": True, "feel": 8}, {"done": True, "feel": 9}]}]}
    assert plan.should_adapt([], hard)[0] is True
    easy = {"weeks": [{"week": 1, "days": [
        {"done": True, "feel": 6}, {"done": True, "feel": 5}, {"done": True, "feel": 6}]}]}
    assert plan.should_adapt([], easy)[0] is False
    thin = {"weeks": [{"week": 1, "days": [{"done": True, "feel": 10}]}]}
    assert plan.should_adapt([], thin)[0] is False, "fewer than 3 feel values must no-op"


def test_merge_patch():
    """Patch by id: upcoming only, preserve done/feel, ignore past weeks + unknown ids."""
    content = {"weeks": [
        {"week": 1, "days": [{"id": "w1d0", "session": "old1", "detail": "d1",
                              "done": True, "feel": 7}]},
        {"week": 2, "days": [{"id": "w2d0", "session": "old2", "detail": "d2",
                              "done": False, "feel": None}]},
    ]}
    patched = db.merge_patch(content, 2, [
        {"id": "w1d0", "session": "SHOULD-NOT-APPLY"},      # past week, ignored
        {"id": "w2d0", "session": "new2", "detail": "nd2"},  # upcoming, applied
        {"id": "zzz", "session": "ghost"},                   # unknown, ignored
    ])
    assert patched == ["w2d0"], patched
    w1 = content["weeks"][0]["days"][0]
    w2 = content["weeks"][1]["days"][0]
    assert w1["session"] == "old1", "past week must be untouched"
    assert w2["session"] == "new2" and w2["detail"] == "nd2", w2
    assert w2["done"] is False and w2["feel"] is None, "done/feel preserved across patch"


def test_validate_model_plan():
    """Model plan shape: valid passes; out-of-range dayOfWeek rejected."""
    good = {"weeks": [{"week": 1, "days": [
        {"dayOfWeek": 0, "session": "Intervals", "detail": "6x800m"}]}]}
    assert plan._validate_model_plan(good) is True
    bad = {"weeks": [{"week": 1, "days": [
        {"dayOfWeek": 9, "session": "x", "detail": "y"}]}]}
    try:
        plan._validate_model_plan(bad)
        assert False, "dayOfWeek 9 should raise"
    except ValueError:
        pass


def test_check_off_session():
    """Check-off writes done + optional feel by id, leaving siblings untouched."""
    conn = _conn()
    pid = db.save_plan(conn, {"weeks": [{"week": 1, "days": [
        {"id": "w1d0", "session": "Intervals", "detail": "x", "done": False, "feel": None},
        {"id": "w1d1", "session": "Easy", "detail": "y", "done": False, "feel": None}]}]},
        "rationale", "2026-06-15")
    db.check_off_session(conn, pid, "w1d0", True, feel=8)
    p = db.active_plan(conn)
    days = p["content"]["weeks"][0]["days"]
    assert days[0]["done"] is True and days[0]["feel"] == 8, days[0]
    assert days[1]["done"] is False and days[1]["feel"] is None, days[1]
    db.check_off_session(conn, pid, "w1d1", True)  # done without feel stays null
    assert db.active_plan(conn)["content"]["weeks"][0]["days"][1]["feel"] is None


if __name__ == "__main__":
    test_knn_roundtrip()
    test_metrics_summary()
    test_chunk()
    test_extract_text_markdown()
    test_chat_history()
    test_goals_roundtrip()
    test_goals_legacy()
    test_settings_roundtrip()
    test_sync_due()
    test_current_week()
    test_todays_sessions()
    test_should_adapt_noise_rejection()
    test_should_adapt_feel()
    test_merge_patch()
    test_validate_model_plan()
    test_check_off_session()
    print("OK")
