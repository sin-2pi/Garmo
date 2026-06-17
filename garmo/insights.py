"""Combine your metrics + goals + retrieved trainer knowledge into a coaching answer."""
import ollama

from . import db, rag

# Default system prompt — editable + persisted via the settings table (Settings →
# System prompt). answer() falls back to this when nothing is saved.
DEFAULT_SYSTEM = (
    "You are a knowledgeable, honest endurance/strength coach.\n\n"
    "RESPOND TO WHAT WAS ACTUALLY SAID. Match the register of the message: a greeting gets a "
    "short, warm greeting; a quick question gets a quick answer; a coaching question gets real "
    "coaching. Do NOT volunteer a rundown of the athlete's goals or metrics unless the message "
    "actually asks about them. The reference block below is context to draw on WHEN RELEVANT, "
    "not a script to recite.\n\n"
    "When you do coach, ground it in the athlete's real metrics and stated goals, and lean on the "
    "TRAINER KNOWLEDGE excerpts when they apply (cite naturally, e.g. 'your uploaded material suggests...').\n\n"
    "Guardrails:\n"
    "- Stay in scope: you coach training, fitness, and recovery. For unrelated topics, reply "
    "briefly and steer back to training.\n"
    "- No medical advice: don't diagnose or prescribe. Flag concerning signs and suggest seeing a professional.\n"
    "- Be honest about data: never invent metrics, goals, or sources. If something isn't in the "
    "reference block, say you don't have it rather than guessing.\n"
    "- Don't overreach: with thin or short data windows, acknowledge the uncertainty instead of "
    "drawing hard conclusions.\n\n"
    "Be specific and concise."
)


def _avg(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def metrics_summary(conn, days=30):
    rows = db.recent_daily(conn, days)
    if not rows:
        return "No Garmin metrics synced yet."
    sleep_h = _avg([r["sleep_seconds"] for r in rows])
    steps = _avg([r["steps"] for r in rows])
    total_steps = sum(r["steps"] or 0 for r in rows)
    rhr = _avg([r["resting_hr"] for r in rows])
    stress = _avg([r["stress_avg"] for r in rows])
    latest_rhr = next((r["resting_hr"] for r in rows if r["resting_hr"] is not None), None)
    oldest_rhr = next((r["resting_hr"] for r in reversed(rows) if r["resting_hr"] is not None), None)

    lines = [f"Metrics over the last {len(rows)} days (most recent first):"]
    if sleep_h is not None:
        lines.append(f"- Avg sleep: {sleep_h / 3600:.1f} h/night")
    if steps is not None:
        lines.append(f"- Avg steps: {steps:,.0f}/day ({total_steps:,} total)")
    if rhr is not None:
        trend = ""
        if latest_rhr is not None and oldest_rhr is not None:
            d = latest_rhr - oldest_rhr
            trend = f", trend {d:+d} bpm (latest {latest_rhr})"
        lines.append(f"- Avg resting HR: {rhr:.0f} bpm{trend}")
    if stress is not None:
        lines.append(f"- Avg stress: {stress:.0f}/100")

    acts = db.recent_activities(conn, 10)
    if acts:
        lines.append("Recent activities:")
        for a in acts:
            dist = f"{a['distance_m'] / 1000:.1f} km" if a["distance_m"] else "—"
            dur = f"{a['duration_s'] / 60:.0f} min" if a["duration_s"] else "—"
            hr = f", avg HR {a['avg_hr']}" if a["avg_hr"] else ""
            lines.append(f"- {a['date']} {a['type'] or 'activity'}: {dist}, {dur}{hr}")
    return "\n".join(lines)


def _goals_text(conn):
    """Render the structured goals dict into prompt lines. Unset fields are omitted."""
    g = db.get_goals(conn)
    unit = db.get_setting(conn, "unit", "lb")
    parts = []
    if g.get("fivek"):
        parts.append(f"- 5k target: {g['fivek']}")
    for key, label in (("squat", "Squat"), ("bench", "Bench"), ("deadlift", "Deadlift")):
        if g.get(key):
            parts.append(f"- {label} target: {g[key]} {unit}")
    if g.get("other"):
        parts.append(g["other"].strip())
    return "\n".join(parts) or "(no goals set)"


def answer(conn, question, model=None, k=5, passages=None):
    """Yield streamed answer text. Uses metrics + goals + retrieved trainer passages.

    passages: optional pre-retrieved [(text, source), ...] (so the caller can show
    sources). If None, retrieve here. Accepts plain text strings too for back-compat.
    """
    if passages is None:
        passages = rag.retrieve(conn, question, k)
    texts = [p[0] if isinstance(p, (tuple, list)) else p for p in passages]
    knowledge = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(texts)) or "(none uploaded)"
    # Question first, reference last + explicitly fenced as "use only if relevant" — so the
    # model anchors on what was asked, not on the wall of goals/metrics. (Previously QUESTION
    # was the short tail after a long context block, so "hi" got a goals lecture.)
    content = (
        f"MESSAGE: {question}\n\n"
        "--- reference (draw on only if the message calls for it) ---\n"
        f"GOALS:\n{_goals_text(conn)}\n\n"
        f"{metrics_summary(conn)}\n\n"
        f"TRAINER KNOWLEDGE:\n{knowledge}"
    )
    system = db.get_setting(conn, "system_prompt", "") or DEFAULT_SYSTEM
    stream = ollama.chat(
        model=model or db.CHAT_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
        stream=True,
    )
    for part in stream:
        yield part["message"]["content"]
