"""Living workout plans: generate a multi-week plan from metrics + goals + trainer RAG,
adapt it to rolling-7d trends, explain a session. The plan is structured DB state (a
`plans` row); RAG only informs generation. See db.py for storage/merge."""
import json
from datetime import date

import ollama

from . import db, insights, rag

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# --- pure helpers (no Ollama, no DB — unit-tested in test_garmo.py) -------
def current_week(start_date, today):
    """1-based week index of `today` within a plan that started on start_date (ISO str)."""
    days = (today - date.fromisoformat(start_date)).days
    return max(1, days // 7 + 1)


def todays_sessions(content, start_date, today):
    """Return (status, sessions). status: 'empty' (no plan), 'complete' (past the last
    week), or 'active' with the list of today's session dicts ([] == rest day)."""
    weeks = content.get("weeks", [])
    if not weeks:
        return ("empty", [])
    cw = current_week(start_date, today)
    if cw > len(weeks):
        return ("complete", [])
    dow = today.weekday()
    wk = next((w for w in weeks if w.get("week") == cw), None)
    days = [s for s in (wk or {}).get("days", []) if s.get("dayOfWeek") == dow]
    return ("active", days)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def should_adapt(daily_rows, content, rhr_rise=5.0, sleep_drop_h=1.0, feel_hard=8.0):
    """Pure trend check. daily_rows: recent_daily() output (date DESC). Reacts to
    ROLLING 7d-vs-prior-7d shifts (so one noisy day can't move it) plus a separate
    feel path (mean of the last 3 done sessions). Returns (bool, reason)."""
    reasons = []
    rhr = [r["resting_hr"] for r in daily_rows if r["resting_hr"] is not None]
    if len(rhr) >= 14:
        d = _mean(rhr[0:7]) - _mean(rhr[7:14])
        if d >= rhr_rise:
            reasons.append(f"resting HR up {d:.0f}bpm over 7d")
    sl = [r["sleep_seconds"] / 3600 for r in daily_rows if r["sleep_seconds"] is not None]
    if len(sl) >= 14:
        d = _mean(sl[7:14]) - _mean(sl[0:7])
        if d >= sleep_drop_h:
            reasons.append(f"sleep down {d:.1f}h over 7d")
    feels = [s["feel"] for w in content.get("weeks", [])
             for s in w.get("days", []) if s.get("done") and s.get("feel") is not None]
    if len(feels) >= 3 and _mean(feels[-3:]) >= feel_hard:
        reasons.append(f"last 3 sessions felt hard (avg {_mean(feels[-3:]):.0f}/10)")
    return (bool(reasons), "; ".join(reasons))


def _validate_model_plan(obj):
    """Validate the shape the MODEL must return: {weeks:[{week:int, days:[{dayOfWeek 0-6,
    session, detail}]}]}. We assign stable ids + done/feel ourselves, so they aren't
    required here. Raises ValueError on any mismatch."""
    weeks = obj.get("weeks") if isinstance(obj, dict) else None
    if not isinstance(weeks, list) or not weeks:
        raise ValueError("missing weeks")
    for w in weeks:
        if not isinstance(w.get("week"), int) or not isinstance(w.get("days"), list):
            raise ValueError("bad week")
        for s in w["days"]:
            if not (isinstance(s.get("dayOfWeek"), int) and 0 <= s["dayOfWeek"] <= 6):
                raise ValueError("bad dayOfWeek")
            if not (isinstance(s.get("session"), str) and s["session"].strip()):
                raise ValueError("bad session")
            if not isinstance(s.get("detail"), str):
                raise ValueError("bad detail")
    return True


def _enrich(obj):
    """Renumber weeks 1..N by position and assign position-based stable ids + default
    done/feel, so the model never owns ids/week numbers. The 8B model sometimes emits
    duplicate or out-of-order `week` values; positional numbering guarantees unique ids
    AND a consistent week sequence for current_week()/todays_sessions()."""
    for wi, w in enumerate(obj["weeks"], start=1):
        w["week"] = wi
        for i, s in enumerate(w["days"]):
            s["id"] = f"w{wi}d{i}"
            s.setdefault("day", WEEKDAYS[s["dayOfWeek"]])
            s["done"] = False
            s["feel"] = None
    return obj


def _validate_patch(obj):
    """Adaptation patch shape: {patch:[{id, session?, detail?}]}. Raises on mismatch."""
    patch = obj.get("patch") if isinstance(obj, dict) else None
    if not isinstance(patch, list):
        raise ValueError("missing patch")
    for p in patch:
        if not (isinstance(p.get("id"), str) and p["id"]):
            raise ValueError("patch item missing id")
    return patch


# --- LLM calls (need Ollama) ---------------------------------------------
def _chat_json(prompt, model=None):
    """One non-streaming JSON-mode chat turn -> parsed dict. ponytail: format='json'
    (broadly reliable on 8B) + our own shape validation, NOT a constrained schema
    (a deep schema raises refusals/empties on small models)."""
    resp = ollama.chat(
        model=model or db.CHAT_MODEL,
        messages=[
            {"role": "system", "content": "You are a precise endurance/strength coach. "
             "Reply with ONLY valid minified JSON matching the requested shape. No prose."},
            {"role": "user", "content": prompt},
        ],
        format="json",
        stream=False,
    )
    return json.loads(resp["message"]["content"])


def generate(conn, weeks=4, model=None):
    """Generate, validate, and persist a new active plan. Validate+retry-once on bad
    JSON; raise rather than store garbage. Returns the new plan id."""
    passages = rag.retrieve(conn, "training plan periodization weekly structure", k=5)
    knowledge = "\n\n".join(f"[{i+1}] {p[0]}" for i, p in enumerate(passages)) or "(none uploaded)"
    prompt = (
        f"Build a {weeks}-week training plan as JSON with this EXACT shape:\n"
        '{"rationale":"one short paragraph on why this plan","weeks":'
        '[{"week":1,"days":[{"dayOfWeek":0,"session":"short name","detail":"specifics"}]}]}\n'
        "dayOfWeek is 0=Mon..6=Sun. Include only training days (rest days omitted). "
        "Ground it in the athlete's data and lean on the trainer knowledge when relevant; "
        "if data is thin, say so in the rationale rather than inventing it.\n\n"
        f"GOALS:\n{insights._goals_text(conn)}\n\n{insights.metrics_summary(conn)}\n\n"
        f"TRAINER KNOWLEDGE:\n{knowledge}"
    )
    obj = None
    for attempt in range(2):
        try:
            obj = _chat_json(prompt + ("" if attempt == 0 else
                             "\n\nReturn ONLY valid JSON matching the shape above."), model)
            _validate_model_plan(obj)
            break
        except (ValueError, KeyError, json.JSONDecodeError):
            obj = None
    if obj is None:
        raise RuntimeError("model did not return a valid plan")
    rationale = obj.get("rationale", "") if isinstance(obj.get("rationale"), str) else ""
    _enrich(obj)
    return db.save_plan(conn, {"weeks": obj["weeks"]}, rationale, date.today().isoformat())


def adapt(conn, today, model=None):
    """If a rolling-7d trend warrants it, patch the active plan's upcoming sessions.
    Returns (changed, reason). Records the banner state; on model failure leaves the
    plan unchanged with a 'failed' reason rather than vanishing."""
    plan = db.active_plan(conn)
    if not plan:
        return (False, "")
    triggered, reason = should_adapt(db.recent_daily(conn, 14), plan["content"])
    if not triggered:
        return (False, "")
    cw = current_week(plan["start_date"], today)
    upcoming = [s for w in plan["content"]["weeks"] if w.get("week", 0) >= cw
                for s in w.get("days", [])]
    prompt = (
        "Adjust ONLY the upcoming sessions below for this trend: " + reason + ".\n"
        'Return JSON: {"patch":[{"id":"<existing id>","session":"...","detail":"..."}]}\n'
        "Patch only sessions that should change (e.g. ease intensity). Keep ids exactly.\n\n"
        "UPCOMING SESSIONS:\n" + json.dumps(upcoming)
    )
    for attempt in range(2):
        try:
            obj = _chat_json(prompt + ("" if attempt == 0 else "\n\nReturn ONLY valid JSON."), model)
            patch = _validate_patch(obj)
            db.apply_patch(conn, plan["id"], cw, patch, reason)
            return (True, reason)
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
    conn.execute("UPDATE plans SET last_adapt_at=?, last_adapt_reason=?, last_viewed=NULL "
                 "WHERE id=?", (date.today().isoformat(), "auto-adjust failed, plan unchanged",
                                plan["id"]))
    conn.commit()
    return (False, "auto-adjust failed")


def explain(conn, session, model=None):
    """Stream a coaching explanation of one session, grounded in trainer knowledge."""
    q = f"Explain the purpose of this workout: {session.get('session')} — {session.get('detail')}"
    return insights.answer(conn, q, model=model)
