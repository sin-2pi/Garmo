"""garmo — local training tracker + RAG coaching. Run: streamlit run garmo/app.py"""
import os
import sys
import tempfile
from datetime import datetime, time

# Make `garmo` importable when run as a script via `streamlit run garmo/app.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ollama
import pandas as pd
import streamlit as st

from garmo import db, garmin, insights, plan, rag

st.set_page_config(page_title="garmo", page_icon="🏃", layout="wide",
                   initial_sidebar_state="expanded")


# One small, durable CSS block. Caps + centers content (the #1 "Apple" lever), hides
# Streamlit's notebook chrome, and lays out the chat-app-style chat. Theming (font,
# color, radius, borders) all lives in .streamlit/config.toml — not here.
st.markdown(  # unsafe_allow_html keeps <style>; st.html runs DOMPurify which strips it.
    """
    <style>
      /* Hide only the Deploy button + main menu — NOT the whole toolbar, which also
         contains the sidebar expand arrow. Keep the header bar (transparent). */
      footer, [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {display: none;}
      header[data-testid="stHeader"] {background: transparent;}
      /* Center within the main column (margin:auto), not the viewport. Previously we
         translateX(-150px) to viewport-center, but the column reflows the instant the
         sidebar opens while the transform eased back → visible right-then-left bounce.
         Letting the content stay column-centered just reflows once, smoothly. */
      .block-container {max-width: 920px; padding-top: 2.5rem; padding-bottom: 5rem; margin: 0 auto;}
      /* chat-app-style sidebar: grow the content column so Settings pins to the bottom.
         The item list is nested wrappers; make each flex+grow so margin-top:auto reaches
         a tall container, then bottom-pin the Settings block via its layout wrapper. */
      [data-testid="stSidebarUserContent"] {display: flex; flex-direction: column; min-height: calc(100vh - 6rem);}
      [data-testid="stSidebarUserContent"] > div:first-child,
      [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"]:has(> div > .st-key-settings-btn) {flex: 1; display: flex; flex-direction: column;}
      /* margin-top:auto pushes Settings to the bottom on first paint. But on delete the row
         list shrinks → auto recomputes from a smaller content height → the button visibly
         jumps up for a frame. position:sticky anchors its rendered position to the viewport
         bottom so it stays put across the rerun. (verified live: swing 0 on delete) */
      [data-testid="stLayoutWrapper"]:has(> .st-key-settings-btn) {
        margin-top: auto; position: sticky; bottom: 0;
      }
      /* Sidebar chat rows = flat, full-width, left-aligned tertiary buttons with a hover
         tint and rounded corners (chat-app recents). The wrapper is a keyed container per
         row (.st-key-row-<id>) holding the open button + the ✕ delete button. */
      [class*="st-key-row-"] {border-radius: 8px;}
      [class*="st-key-row-"] button {justify-content: flex-start; text-align: left; border: none;}
      [class*="st-key-row-"]:hover {background: rgba(120,120,128,0.12);}  /* neutral hover tint, both themes */
      /* Active chat → a filled rounded pill. Marked by the .st-key-row-active wrapper. */
      .st-key-row-active {background: rgba(120,120,128,0.16);}
      /* Delete (✕) hidden until the row is hovered (button stays in DOM for a stable target). */
      [class*="st-key-row-"] [class*="st-key-del-"] button {opacity: 0; transition: opacity 0.1s;}
      [class*="st-key-row-"]:hover [class*="st-key-del-"] button {opacity: 0.6;}
      [class*="st-key-row-"] [class*="st-key-del-"] button:hover {opacity: 1;}
      /* "Recents" section caption: tighten its spacing. */
      .st-key-recents-label {margin: 0.75rem 0 0.15rem 0.25rem;}
      /* Settings dialog: cap height + scroll its body so it never runs past the viewport. */
      [data-testid="stDialog"] [role="dialog"] {max-height: 85vh; overflow-y: auto;}
      /* Kill the open flash: Streamlit paints a light scrim (rgba(189,189,193,.25)) instantly
         while the dialog surface fades in over 0.4s — so for a moment you see a light gray
         overlay with no dark surface behind it. Use a dark dim and drop the surface fade so
         the dark surface is there from frame one. (verified live via devtools, dark theme) */
      [data-testid="stDialog"] {background: rgba(0,0,0,0.45) !important;}
      [data-testid="stDialog"] [role="dialog"] {transition: none !important;}

      /* ── chat-app chat ─────────────────────────────────────────────────────
         Empty state: greeting + composer centered vertically in the tab. */
      .st-key-tabchat-empty {
        display: flex; flex-direction: column; justify-content: center;
        align-items: center; text-align: center; min-height: calc(100vh - 12rem);
      }
      .st-key-tabchat-empty .st-key-composer {width: 100%; max-width: 720px;}
      /* Active state: the scroll box has a FIXED height and scrolls its own overflow, so
         streamed tokens fill it internally instead of pushing the page down. The composer
         then sits in normal flow directly below that constant-height box — it lands at the
         bottom the instant the chat opens and stays put while the response streams (no
         sticky/fixed needed, so nothing can drift or leak onto Metrics). */
      /* !important + flex:none: the box is a flex item whose emotion class sets height:auto
         and flex-shrink:1, which would collapse it to content; we force a constant height so
         it never grows and the composer below stays put. */
      .st-key-chat-scroll {
        height: calc(100vh - 13rem) !important; flex: none !important;
        overflow-y: auto; overflow-anchor: auto;
      }
      .st-key-tabchat-active .st-key-composer {padding-top: 0.5rem;}
      /* No avatars (chat apps show none). */
      [data-testid="stChatMessageAvatarUser"],
      [data-testid="stChatMessageAvatarAssistant"] {display: none;}
      /* USER → grey iMessage-style bubble hard against the right edge, with a tail.
         Role isn't a DOM attr, so we match the .st-key-msg-user-* wrapper. The row is
         forced full-width (avatar hidden, no reserved slot) so the bubble reaches the edge. */
      [class*="st-key-msg-user-"] [data-testid="stChatMessage"] {
        background: transparent; padding: 0; gap: 0;
        width: 100%; justify-content: flex-end;  /* pack the bubble against the right edge */
      }
      [class*="st-key-msg-user-"] [data-testid="stChatMessageContent"] {
        position: relative;  /* anchor for the ::after tail */
        background: #F5F5F7; border-radius: 18px;  /* ponytail: literal token = config.toml
          secondaryBackgroundColor; no theme CSS var in Streamlit 1.58. */
        padding: 0.5rem 0.9rem; max-width: 75%;
        /* flex:0 0 auto shrink-wraps the (else-growing) content; margin-left:auto eats all
           free space on the left so the bubble pins to the row's right edge (!important beats
           emotion's own resolved left margin on this element). */
        flex: 0 0 auto !important; margin-left: auto !important; margin-right: 0 !important;
      }
      /* iMessage tail: a small triangle at the bubble's bottom-right corner. */
      [class*="st-key-msg-user-"] [data-testid="stChatMessageContent"]::after {
        content: ""; position: absolute; right: -5px; bottom: 4px;
        border: 7px solid transparent; border-left-color: #F5F5F7; border-bottom: 0;
        transform: rotate(8deg);
      }
      /* ASSISTANT → left, full width, no bubble. */
      [class*="st-key-msg-assistant-"] [data-testid="stChatMessage"] {background: transparent; padding: 0;}
      [class*="st-key-msg-assistant-"] [data-testid="stChatMessageContent"] {background: transparent; padding: 0; max-width: 100%;}
      /* Dark mode follows the OS (config.toml [theme.dark]). The two bubble literals above
         are light-grey; swap them to the dark secondaryBackgroundColor so the bubble + tail
         stay legible on the dark canvas. ponytail: only these two need overriding — every
         other color is Streamlit-themed. */
      @media (prefers-color-scheme: dark) {
        [class*="st-key-msg-user-"] [data-testid="stChatMessageContent"] {background: #2C2C2E;}
        [class*="st-key-msg-user-"] [data-testid="stChatMessageContent"]::after {border-left-color: #2C2C2E;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)

def _greeting():
    h = datetime.now().hour
    return "Good morning" if h < 12 else "Good afternoon" if h < 18 else "Good evening"
    # ponytail: stdlib hour bucket; no name (app has only an email, not a name).


@st.cache_resource
def get_conn():
    conn = db.connect()
    db.init_db(conn)
    return conn


def secret(key):
    try:
        return st.secrets.get(key, "")
    except Exception:
        return ""


def _maybe_auto_sync(conn):
    """In-app daily resync. ponytail: only fires while a browser tab is open — for true
    unattended sync add a cron:
      */30 * * * * cd <repo> && .venv/bin/python -c "from garmo import db,garmin; \
c=db.connect(); db.init_db(c); g=garmin.resume(); g and garmin.sync(c,g,2)"
    The cheap setting/time checks gate the expensive resume() so an idle load costs nothing."""
    if not db.sync_due(datetime.now(), db.get_setting(conn, "sync_time", ""),
                       db.get_setting(conn, "last_sync", "")):
        return
    try:
        g = garmin.resume()
        if g:
            garmin.sync(conn, g, 2)  # ponytail: 2 days catches today + yesterday
            db.set_setting(conn, "last_sync", datetime.now().isoformat())
    except Exception:
        pass  # a Garmin hiccup must never break app load


def _maybe_adapt(conn):
    """Daily living-plan adaptation. ponytail: gate to once/day via a settings stamp so we
    don't re-hit the model every rerun; plan.should_adapt() inside decides if the rolling
    7d trend (or recent feel) actually warrants a patch. Runs at load like the Garmin sync."""
    if not db.active_plan(conn):
        return
    today = datetime.now().date()
    if db.get_setting(conn, "last_adapt_date", "") == today.isoformat():
        return
    try:
        with st.spinner("updating your plan…"):
            plan.adapt(conn, today)
    except Exception:
        pass  # adapt() records its own 'failed' reason; a hiccup must never break load
    db.set_setting(conn, "last_adapt_date", today.isoformat())


def _session_row(conn, plan_id, s, is_today):
    """One day's session: day label | session+detail (struck when done) | checkbox, with
    feel revealed on check-off and an inline Explain popover."""
    box = st.container(border=True) if is_today else st.container()
    with box:
        c1, c2, c3 = st.columns([1, 7, 2])
        c1.caption("Today" if is_today else s["day"])
        title = f"~~**{s['session']}**~~ · {s['detail']}" if s["done"] \
            else f"**{s['session']}** · {s['detail']}"
        c2.markdown(title)
        done = c3.checkbox("done", value=s["done"], key=f"done-{plan_id}-{s['id']}",
                           label_visibility="collapsed")
        if done != s["done"]:
            db.check_off_session(conn, plan_id, s["id"], done)
            st.rerun()
        if done:  # reveal feel only after check-off (optional — feel=None stays valid)
            feel = st.segmented_control(
                "How did it feel? (1–10, optional)", options=list(range(1, 11)),
                default=s["feel"], key=f"feel-{plan_id}-{s['id']}")
            if feel is not None and feel != s["feel"]:
                db.check_off_session(conn, plan_id, s["id"], True, feel=feel)
                st.rerun()
        with st.popover("Why this session?"):
            try:
                st.write_stream(plan.explain(conn, s))
            except Exception as e:
                st.error(f"Couldn't explain right now: {e}")


def _generate_plan(conn):
    with st.spinner("Building your plan… (reading your books + metrics)"):
        try:
            plan.generate(conn)
            st.rerun()
        except Exception as e:
            st.error(f"Couldn't build a valid plan from the model: {e}. "
                     "Try again, or pick a larger chat model in Settings.")


def _today_card(conn):
    """Render today's session(s) as a read-only card. Returns True if it rendered (an
    active plan exists), False otherwise so the caller keeps the centered empty landing."""
    p = db.active_plan(conn)
    if not p:
        return False
    status, sessions = plan.todays_sessions(
        p["content"], p["start_date"], datetime.now().date())
    if status == "empty":
        return False
    with st.container(key="today-card", border=True):
        if status == "complete":
            st.markdown("### Block complete")
            st.caption("Nice work — generate a fresh block from the Plan tab.")
        elif not sessions:
            st.caption(f"Today · {plan.WEEKDAYS[datetime.now().weekday()]}")
            st.markdown("### Rest")
        else:
            st.caption(f"Today · {sessions[0]['day']}")
            for s in sessions:
                st.markdown(f"**{s['session']}** · {s['detail']}")
    return True


def _plan_tab(conn):
    p = db.active_plan(conn)
    if not p:
        st.markdown("#### No plan yet")
        st.caption("Generate a multi-week plan from your metrics, goals, and uploaded "
                   "trainer books. It adapts as your data comes in.")
        if st.button("Generate plan", width="stretch"):
            _generate_plan(conn)
        return
    # Adaptation banner — explicit 'Got it' dismiss so the reason is actually read.
    if p["last_adapt_at"] and (not p["last_viewed"] or p["last_viewed"] < p["last_adapt_at"]):
        reason = p["last_adapt_reason"] or "Your plan was updated."
        (st.warning if "fail" in reason.lower() else st.info)(f"Plan updated — {reason}")
        if st.button("Got it", key="ack-adapt"):
            db.mark_plan_viewed(conn, p["id"])
            st.rerun()
    st.markdown("## Plan")
    if p["rationale"]:
        with st.container(border=True):
            st.write(p["rationale"])
    weeks = p["content"]["weeks"]
    total = sum(len(w["days"]) for w in weeks)
    done = sum(1 for w in weeks for s in w["days"] if s["done"])
    cw = min(plan.current_week(p["start_date"], datetime.now().date()), len(weeks))
    if total:
        st.progress(done / total,
                    text=f"Week {cw} of {len(weeks)} · {done}/{total} sessions done")
    today_dow = datetime.now().weekday()
    for w in weeks:
        with st.expander(f"Week {w['week']}", expanded=(w["week"] == cw)):
            for s in w["days"]:
                _session_row(conn, p["id"], s,
                             is_today=(w["week"] == cw and s["dayOfWeek"] == today_dow))
    st.divider()
    with st.popover("Regenerate plan", use_container_width=True):
        st.caption("Replaces your current plan and its check-off history.")
        if st.button("Confirm regenerate", key="confirm-regen"):
            _generate_plan(conn)


@st.cache_data(ttl=60)
def chat_models():
    """Installed Ollama chat models (embed model filtered out). Cached briefly so we
    don't hit Ollama every rerun. ponytail: 60s ttl, pull list refreshes on its own."""
    try:
        names = [m.model for m in ollama.list().models]
    except Exception:
        return [db.CHAT_MODEL]  # Ollama down: offer the configured default, don't crash
    names = [n for n in names if "embed" not in n.lower()]
    return names or [db.CHAT_MODEL]


def chat_model(conn):
    """Active chat model: the saved setting, else the configured default. ponytail: in the DB
    (not a widget key) so the choice survives the Settings dialog closing."""
    return db.get_setting(conn, "chat_model", "") or db.CHAT_MODEL


@st.cache_data(ttl=60)
def embed_models():
    """Installed Ollama embedding models (the inverse filter of chat_models)."""
    try:
        names = [m.model for m in ollama.list().models]
    except Exception:
        return [db.EMBED_MODEL]
    names = [n for n in names if "embed" in n.lower()]
    return names or [db.EMBED_MODEL]


def _avg(vals):
    # pandas turns SQL NULLs into float('nan'), not None — and nan is truthy and
    # poisons sum(). Drop both, and treat an all-empty column as None.
    vals = [v for v in vals if v is not None and v == v]  # v==v is False for nan
    return sum(vals) / len(vals) if vals else None


def _kpi_cards(df):
    """Four bordered KPI tiles from the metrics window. ponytail: no deltas — value-only
    tiles already read as Apple KPI cards; add deltas later if the half-window compare earns it."""
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    steps = _avg(df["steps"].tolist())
    rhr = _avg(df["resting_hr"].tolist())
    sleep_h = _avg(df["sleep_hours"].tolist())
    score = _avg(df["sleep_score"].tolist())
    c1.metric("Avg steps", f"{steps:,.0f}" if steps else "—", border=True)
    c2.metric("Resting HR", f"{rhr:.0f} bpm" if rhr else "—", border=True)
    c3.metric("Avg sleep", f"{sleep_h:.1f} h" if sleep_h else "—", border=True)
    c4.metric("Sleep score", f"{score:.0f}" if score else "—", border=True)


def _ask(conn, q):
    """Stream an answer and persist both turns. The msg-*-live wrapper keys match the
    same .st-key-msg-{role}-* CSS the history loop uses, so the streamed turn aligns
    identically to its persisted re-render on the next run."""
    fresh = st.session_state.get("cid") is None  # first message starts a conversation
    if fresh:
        st.session_state.cid = db.new_conversation(conn, q)
    db.add_message(conn, st.session_state.cid, "user", q)
    with st.container(key="msg-user-live"):
        st.chat_message("user").write(q)
    with st.container(key="msg-assistant-live"):
        with st.chat_message("assistant"):
            try:
                text = st.write_stream(insights.answer(
                    conn, q, model=chat_model(conn)))
            except Exception as e:
                text = f"Error: {e}"
                st.error(text)
    db.add_message(conn, st.session_state.cid, "assistant", text)
    if fresh:
        # The sidebar already rendered (above this tab body) before the conversation
        # existed, so a new chat wouldn't show in Recents until the next interaction.
        # One rerun re-queries the sidebar so it appears immediately.
        st.rerun()


def _close_settings():
    st.session_state.show_settings = False  # dismiss callback: actually closes the modal


@st.dialog("Settings", width="large", on_dismiss=_close_settings)
def settings_dialog(conn):
    """Everything that isn't chat history, split into tabs. A @st.dialog runs in a
    fragment, so the multi-step Garmin MFA flow survives its reruns. ponytail: st.tabs
    renders every tab body each run and the active tab is client-side, so the MFA
    multi-step flow survives unchanged — no MFA logic edits needed."""
    st.caption(f"chat: `{chat_model(conn)}` · embed: `{rag.embed_model(conn)}`")
    t_gen, t_sync, t_goals, t_know, t_sys = st.tabs(
        ["General", "Sync", "Goals", "Knowledge", "System prompt"])

    with t_gen:
        # Chat model: persisted to the settings table (NOT a bare widget key — Streamlit
        # garbage-collects widget-key state for widgets not rendered, so a key="model" value
        # set in this dialog vanishes once the dialog closes). _ask reads chat_model(conn).
        models = chat_models()
        active_chat = chat_model(conn)
        if active_chat not in models:
            models = [active_chat] + models
        chosen_chat = st.selectbox("Chat model", models, index=models.index(active_chat))
        if chosen_chat != active_chat:
            db.set_setting(conn, "chat_model", chosen_chat)
            st.rerun()

        # Embed model: persisted to the settings table; rag.embed_model(conn) reads it.
        embeds = embed_models()
        active_embed = rag.embed_model(conn)
        if active_embed not in embeds:
            embeds = [active_embed] + embeds
        chosen = st.selectbox("Embedding model", embeds, index=embeds.index(active_embed))
        if chosen != active_embed:
            # Switching is only safe if the new model's output dim matches the fixed vec0
            # table (db.EMBED_DIM); otherwise KNN against stored chunks breaks.
            try:
                dim = rag.model_dim(chosen)
            except Exception:
                dim = None
            if dim and dim != db.EMBED_DIM and db.chunk_count(conn):
                st.warning(
                    f"`{chosen}` outputs {dim}-d vectors but stored knowledge is "
                    f"{db.EMBED_DIM}-d. Switching will break search until you clear and "
                    f"re-ingest your documents."
                )
            db.set_setting(conn, "embed_model", chosen)
            st.rerun()

        st.caption(
            "🔒 Your password goes only to Garmin's official login and is never saved. "
            "Your metrics and questions stay on this machine (local Ollama) — "
            "nothing is sent to any cloud AI."
        )

    with t_sync:
        _settings_sync(conn)

    with t_goals:
        _settings_goals(conn)

    with t_know:
        _settings_knowledge(conn)

    with t_sys:
        _settings_system_prompt(conn)


def _settings_sync(conn):
    """Garmin sync tab. When already signed in, hide the email/password form and offer
    a one-click Resync; otherwise show the login form (+ MFA flow)."""
    days = st.number_input("Days to sync", 1, 365, 30)

    def _run_sync(g):
        n_days, n_acts = garmin.sync(conn, g, int(days))
        db.set_setting(conn, "last_sync", datetime.now().isoformat())
        st.success(f"Synced {n_days} days, {n_acts} activities")

    # ponytail: cache the token-load per session; reset on sign-out / successful login.
    if "garmin_in" not in st.session_state:
        st.session_state.garmin_in = garmin.resume() is not None

    if st.session_state.garmin_in:
        st.success("Signed in to Garmin.")
        if st.button("Resync", width="stretch"):
            with st.spinner("Syncing Garmin…"):
                try:
                    _run_sync(garmin.resume())
                except Exception as e:
                    st.error(f"Sync failed: {e}")
        if st.button("Sign out", width="stretch"):
            garmin.sign_out()
            st.session_state.garmin_in = False
            st.session_state.pop("mfa_g", None)
            st.rerun()
    else:
        email = st.text_input("Email", value=secret("garmin_email"))
        password = st.text_input("Password", type="password", value=secret("garmin_password"))
        if st.button("Sign in & sync", width="stretch"):
            with st.spinner("Signing in to Garmin…"):
                try:
                    g, needs_mfa = garmin.start_login(email or None, password or None)
                    if needs_mfa:
                        # MFA state lives on g — stash it, prompt for the code below.
                        st.session_state["mfa_g"] = g
                        st.rerun()
                    st.session_state.garmin_in = True
                    _run_sync(g)
                except Exception as e:
                    st.error(f"Sign-in failed: {e}")

        if "mfa_g" in st.session_state:
            st.info("Garmin sent a one-time code to your email. Enter it to finish.")
            code = st.text_input("MFA code")
            if st.button("Verify code", width="stretch"):
                with st.spinner("Verifying…"):
                    try:
                        g = garmin.finish_mfa(st.session_state["mfa_g"], code.strip())
                        del st.session_state["mfa_g"]
                        st.session_state.garmin_in = True
                        _run_sync(g)
                    except Exception as e:
                        st.error(f"MFA failed: {e}")

    st.divider()
    # Auto-resync: store HH:MM (empty = off). The actual catch-up runs at app load — see
    # _maybe_auto_sync at module top.
    enabled = bool(db.get_setting(conn, "sync_time", ""))
    on = st.checkbox("Auto-resync daily", value=enabled)
    if on:
        cur = db.get_setting(conn, "sync_time", "07:00") or "07:00"
        t = st.time_input("at", value=time.fromisoformat(cur))
        if st.button("Save schedule", width="stretch"):
            db.set_setting(conn, "sync_time", t.strftime("%H:%M"))
            st.success(f"Will resync daily at {t.strftime('%H:%M')} (while the app is open).")
    elif enabled and st.button("Turn off auto-resync", width="stretch"):
        db.set_setting(conn, "sync_time", "")
        st.success("Auto-resync off.")


def _settings_goals(conn):
    g = db.get_goals(conn)
    unit = st.radio("Units", ["lb", "kg"], horizontal=True,
                    index=0 if db.get_setting(conn, "unit", "lb") == "lb" else 1)
    fivek = st.text_input("5k goal time (mm:ss)", value=g.get("fivek", ""),
                          placeholder="e.g. 22:30")
    # ponytail: numbers are stored unit-agnostic; the unit setting just labels them.
    squat = st.number_input(f"Squat goal ({unit})", value=int(g.get("squat") or 0), step=5)
    bench = st.number_input(f"Bench goal ({unit})", value=int(g.get("bench") or 0), step=5)
    dead = st.number_input(f"Deadlift goal ({unit})", value=int(g.get("deadlift") or 0), step=5)
    other = st.text_area("Other goals", value=g.get("other", ""), height=100,
                         placeholder="e.g. sleep 8h consistently; run 3x/week")
    if st.button("Save goals", width="stretch"):
        db.set_setting(conn, "unit", unit)
        db.set_goals(conn, {"fivek": fivek, "squat": squat, "bench": bench,
                            "deadlift": dead, "other": other})
        st.success("Saved")


def _settings_knowledge(conn):
    st.caption(f"{db.chunk_count(conn)} chunks stored")
    pdfs = st.file_uploader("Upload coaching PDFs/books", type=["pdf", "md", "txt"],
                            accept_multiple_files=True)
    if pdfs and st.button("Ingest", width="stretch"):
        to_do, skipped = [], []
        for pdf in pdfs:
            if conn.execute("SELECT 1 FROM chunks WHERE source=? LIMIT 1", (pdf.name,)).fetchone():
                skipped.append(pdf.name)
            else:
                to_do.append(pdf)
        if skipped:  # one message, not one per file (those stacked on re-clicks)
            st.info(f"Skipped {len(skipped)} already-ingested file(s): {', '.join(skipped)}")
        if to_do:
            bar = st.progress(0.0, text="Starting…")
            done_files = 0
            for pdf in to_do:
                tmp = os.path.join(tempfile.gettempdir(), pdf.name)
                with open(tmp, "wb") as f:
                    f.write(pdf.getbuffer())
                try:
                    # ponytail: weight progress per file (chunk counts unknown until extract).
                    rag.ingest(conn, tmp, source=pdf.name,
                               on_progress=lambda d, t, name=pdf.name, df=done_files, n=len(to_do):
                               bar.progress((df + d / t) / n, text=f"Embedding {name} — {d}/{t}"))
                except Exception as e:
                    st.error(f"Ingest failed for {pdf.name}: {e}")
                done_files += 1
            bar.progress(1.0, text="Done")
            st.success(f"Ingested {len(to_do)} file(s).")


def _settings_system_prompt(conn):
    cur = db.get_setting(conn, "system_prompt", "") or insights.DEFAULT_SYSTEM
    txt = st.text_area("System prompt", value=cur, height=200)
    c1, c2 = st.columns(2)
    if c1.button("Save", width="stretch"):
        db.set_setting(conn, "system_prompt", txt)
        st.success("Saved")
    if c2.button("Reset to default", width="stretch"):
        db.set_setting(conn, "system_prompt", insights.DEFAULT_SYSTEM)
        st.rerun()


conn = get_conn()
_maybe_auto_sync(conn)
_maybe_adapt(conn)

# chat-app-style sidebar: chat history IS the sidebar; everything else lives in the
# Settings modal pinned at the bottom.
with st.sidebar:
    st.html(
        f'<div style="display:flex;align-items:center;justify-content:center;gap:.4rem;font-size:1.75rem;'
        f'font-weight:700;line-height:1.2;margin:0 0 .5rem">'
        f'garmo</div>'
    )
    if st.button("＋  New chat", width="stretch", type="tertiary"):
        st.session_state.cid = None
        st.rerun()
    convos = db.list_conversations(conn)
    if convos:
        with st.container(key="recents-label"):
            st.caption("Recents")
    for c in convos:
        active = st.session_state.get("cid") == c["id"]
        # Per-row keyed wrapper drives the CSS: .st-key-row-active = filled pill, hover reveals ✕.
        with st.container(key="row-active" if active else f"row-{c['id']}"):
            open_col, del_col = st.columns([6, 1], gap="small")
            if open_col.button(c["title"], key=f"open-{c['id']}", type="tertiary", width="stretch"):
                st.session_state.cid = c["id"]
                st.rerun()
            with del_col.container(key=f"del-{c['id']}"):  # .st-key-del-* → hidden until row hover
                if st.button("✕", key=f"delbtn-{c['id']}", type="tertiary"):
                    db.delete_conversation(conn, c["id"])
                    if active:
                        st.session_state.cid = None
                    st.rerun()

    with st.container(key="settings-btn"):  # .st-key-settings-btn pins this to the bottom
        if st.button("⚙️ Settings", width="stretch", type="tertiary"):
            st.session_state.show_settings = True
            st.rerun()
    # Stay open across internal reruns (e.g. the Garmin MFA st.rerun) so the code prompt
    # survives; on_dismiss flips show_settings off when the user actually closes it.
    if st.session_state.get("show_settings"):
        settings_dialog(conn)

# Plan tab carries a dot when an adaptation hasn't been acknowledged, so the "it noticed"
# moment is discoverable from anywhere (not just inside the Plan tab). Labels are plain
# strings, so the marker is free.
_p = db.active_plan(conn)
_unseen = bool(_p and _p["last_adapt_at"] and
               (not _p["last_viewed"] or _p["last_viewed"] < _p["last_adapt_at"]))
tab_chat, tab_plan, tab_metrics = st.tabs(
    ["💬 Insights", "🗓️ Plan ●" if _unseen else "🗓️ Plan", "📊 Metrics"])

with tab_chat:
    cid = st.session_state.get("cid")
    history = db.get_messages(conn, cid) if cid else []
    if not history and not st.session_state.get("ask"):
        # Empty chat: chat-app landing. When a plan exists, render today's card ABOVE the
        # greeting and DON'T vertically-center (top-align), so the card + composer cluster
        # stays above the fold; otherwise keep the centered greeting+composer focal point.
        has_today = _today_card(conn)
        with st.container(key="tabchat-top" if has_today else "tabchat-empty"):
            st.markdown(f"## {_greeting()}")
            with st.container(key="composer"):
                q = st.chat_input("Ask about your training…")
    else:
        with st.container(key="tabchat-active"):
            with st.container(key="chat-scroll"):
                for i, m in enumerate(history):
                    # Role isn't a DOM attr — the keyed wrapper is what the CSS aligns on.
                    with st.container(key=f"msg-{m['role']}-{i}"):
                        st.chat_message(m["role"]).write(m["content"])
                # First prompt from the empty state arrives here so it streams INSIDE the
                # scroll box, aligned exactly like the history it'll re-render as next run.
                live = st.session_state.pop("ask", None)
                if live:
                    _ask(conn, live)
            # ponytail: 1-line JS to stick the scroll box to the newest message after a
            # rerun — CSS alone can't force-scroll an existing container.
            st.html(
                "<script>const b=window.parent.document.querySelector('.st-key-chat-scroll');"
                "if(b)b.scrollTop=b.scrollHeight;</script>",
                unsafe_allow_javascript=True,  # st.html ignores JS otherwise
            )
            with st.container(key="composer"):
                q = st.chat_input("Ask about your training…")
    if q:
        # Stash + rerun so the prompt renders in the ACTIVE layout (inside chat-scroll),
        # not the now-stale empty branch. The `ask` guard above forces the active branch.
        st.session_state.ask = q
        st.rerun()

with tab_plan:
    _plan_tab(conn)

with tab_metrics:
    rows = db.recent_daily(conn, 90)
    if not rows:
        st.info("No metrics yet — sync from the sidebar.")
    else:
        df = pd.DataFrame([dict(r) for r in rows]).sort_values("date")
        df["sleep_hours"] = df["sleep_seconds"] / 3600
        _kpi_cards(df)
        with st.container(border=True):
            st.subheader("Steps")
            st.line_chart(df, x="date", y="steps")
        with st.container(border=True):
            st.subheader("Sleep & resting HR")
            st.line_chart(df, x="date", y=["sleep_hours", "resting_hr"])
        with st.expander("Daily detail"):
            st.dataframe(
                df[["date", "steps", "resting_hr", "sleep_hours", "sleep_score", "stress_avg"]],
                width="stretch", hide_index=True,
            )
