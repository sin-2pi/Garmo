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

from garmo import db, garmin, insights, rag

st.set_page_config(page_title="garmo", page_icon="🏃", layout="wide",
                   initial_sidebar_state="expanded")

# One small, durable CSS block. Caps + centers content (the #1 "Apple" lever), hides
# Streamlit's notebook chrome, and lays out the chat-app-style chat. Theming (font,
# color, radius, borders) all lives in .streamlit/config.toml — not here.
st.html(
    """
    <style>
      /* Hide only the Deploy button + main menu — NOT the whole toolbar, which also
         contains the sidebar expand arrow. Keep the header bar (transparent). */
      footer, [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {display: none;}
      header[data-testid="stHeader"] {background: transparent;}
      .block-container {max-width: 920px; padding-top: 2.5rem; padding-bottom: 5rem;}
      /* chat-app-style sidebar: grow the content column so Settings pins to the bottom.
         The item list is nested wrappers; make each flex+grow so margin-top:auto reaches
         a tall container, then bottom-pin the Settings block via its layout wrapper. */
      [data-testid="stSidebarUserContent"] {display: flex; flex-direction: column; min-height: calc(100vh - 6rem);}
      [data-testid="stSidebarUserContent"] > div:first-child,
      [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"]:has(> div > .st-key-settings-btn) {flex: 1; display: flex; flex-direction: column;}
      [data-testid="stLayoutWrapper"]:has(> .st-key-settings-btn) {margin-top: auto;}
      /* Settings dialog: cap height + scroll its body so it never runs past the viewport. */
      [data-testid="stDialog"] [role="dialog"] {max-height: 85vh; overflow-y: auto;}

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
      /* USER → blue iMessage-style bubble hard against the right edge, with a tail.
         Role isn't a DOM attr, so we match the .st-key-msg-user-* wrapper. The row is
         forced full-width (avatar hidden, no reserved slot) so the bubble reaches the edge. */
      [class*="st-key-msg-user-"] [data-testid="stChatMessage"] {
        background: transparent; padding: 0; gap: 0;
        width: 100%; justify-content: flex-end;  /* pack the bubble against the right edge */
      }
      [class*="st-key-msg-user-"] [data-testid="stChatMessageContent"] {
        position: relative;  /* anchor for the ::after tail */
        background: #0A84FF; color: #FFFFFF;  /* config.toml primaryColor = "from you" */
        border-radius: 18px; padding: 0.5rem 0.9rem; max-width: 75%;
        /* flex:0 0 auto shrink-wraps the (else-growing) content; margin-left:auto eats all
           free space on the left so the bubble pins to the row's right edge (!important beats
           emotion's own resolved left margin on this element). */
        flex: 0 0 auto !important; margin-left: auto !important; margin-right: 0 !important;
      }
      [class*="st-key-msg-user-"] [data-testid="stChatMessageContent"] * {color: #FFFFFF;}
      /* iMessage tail: a small triangle at the bubble's bottom-right corner. */
      [class*="st-key-msg-user-"] [data-testid="stChatMessageContent"]::after {
        content: ""; position: absolute; right: -5px; bottom: 4px;
        border: 7px solid transparent; border-left-color: #0A84FF; border-bottom: 0;
        transform: rotate(8deg);
      }
      /* ASSISTANT → left, full width, no bubble. */
      [class*="st-key-msg-assistant-"] [data-testid="stChatMessage"] {background: transparent; padding: 0;}
      [class*="st-key-msg-assistant-"] [data-testid="stChatMessageContent"] {background: transparent; padding: 0; max-width: 100%;}
    </style>
    """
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


def _avg(vals):
    vals = [v for v in vals if v is not None]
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
    if st.session_state.get("cid") is None:  # first message starts a conversation
        st.session_state.cid = db.new_conversation(conn, q)
    db.add_message(conn, st.session_state.cid, "user", q)
    with st.container(key="msg-user-live"):
        st.chat_message("user").write(q)
    with st.container(key="msg-assistant-live"):
        with st.chat_message("assistant"):
            try:
                text = st.write_stream(insights.answer(
                    conn, q, model=st.session_state.get("model")))
            except Exception as e:
                text = f"Error: {e}"
                st.error(text)
    db.add_message(conn, st.session_state.cid, "assistant", text)


def _close_settings():
    st.session_state.show_settings = False  # dismiss callback: actually closes the modal


@st.dialog("Settings", width="large", on_dismiss=_close_settings)
def settings_dialog(conn):
    """Everything that isn't chat history, split into tabs. A @st.dialog runs in a
    fragment, so the multi-step Garmin MFA flow survives its reruns. ponytail: st.tabs
    renders every tab body each run and the active tab is client-side, so the MFA
    multi-step flow survives unchanged — no MFA logic edits needed."""
    st.caption(f"chat: `{db.CHAT_MODEL}` · embed: `{db.EMBED_MODEL}`")
    t_gen, t_sync, t_goals, t_know, t_sys = st.tabs(
        ["General", "Sync", "Goals", "Knowledge", "System prompt"])

    with t_gen:
        models = chat_models()
        default_i = models.index(db.CHAT_MODEL) if db.CHAT_MODEL in models else 0
        st.session_state.model = st.selectbox("Model", models, index=default_i)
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
        for name in skipped:
            st.info(f"Skipped {name} (already ingested)")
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

# chat-app-style sidebar: chat history IS the sidebar; everything else lives in the
# Settings modal pinned at the bottom.
with st.sidebar:
    st.title("garmo")
    if st.button("＋ New chat", width="stretch"):
        st.session_state.cid = None
        st.rerun()
    for c in db.list_conversations(conn):
        active = st.session_state.get("cid") == c["id"]
        open_col, del_col = st.columns([6, 1], gap="small")
        label = ("• " if active else "") + c["title"]  # • marks the open chat; no fragile CSS
        if open_col.button(label, key=f"open-{c['id']}", type="tertiary", width="stretch"):
            st.session_state.cid = c["id"]
            st.rerun()
        if del_col.button("✕", key=f"del-{c['id']}", type="tertiary"):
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

tab_chat, tab_metrics = st.tabs(["💬 Insights", "📊 Metrics"])

with tab_chat:
    cid = st.session_state.get("cid")
    history = db.get_messages(conn, cid) if cid else []
    if not history and not st.session_state.get("ask"):
        # Empty chat: chat-app landing — greeting + composer centered (CSS) in the tab.
        with st.container(key="tabchat-empty"):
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
                "if(b)b.scrollTop=b.scrollHeight;</script>"
            )
            with st.container(key="composer"):
                q = st.chat_input("Ask about your training…")
    if q:
        # Stash + rerun so the prompt renders in the ACTIVE layout (inside chat-scroll),
        # not the now-stale empty branch. The `ask` guard above forces the active branch.
        st.session_state.ask = q
        st.rerun()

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
