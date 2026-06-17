"""garmo — local training tracker + RAG coaching. Run: streamlit run garmo/app.py"""
import os
import sys
import tempfile

# Make `garmo` importable when run as a script via `streamlit run garmo/app.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ollama
import pandas as pd
import streamlit as st

from garmo import db, garmin, insights, rag

st.set_page_config(page_title="garmo", page_icon="🏃", layout="wide",
                   initial_sidebar_state="expanded")

# One small, durable CSS block. Caps + centers content (the #1 "Apple" lever), hides
# Streamlit's notebook chrome, pill-shapes the suggestion chips. Theming (font, color,
# radius, borders) all lives in .streamlit/config.toml — not here.
st.html(
    """
    <style>
      /* Hide only the Deploy button + main menu — NOT the whole toolbar, which also
         contains the sidebar expand arrow. Keep the header bar (transparent). */
      footer, [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {display: none;}
      header[data-testid="stHeader"] {background: transparent;}
      .block-container {max-width: 920px; padding-top: 2.5rem; padding-bottom: 5rem;}
      .st-key-hero {text-align: center; padding: 3.5rem 0 1.5rem;}
      div[class*="st-key-chip-"] button {border-radius: 999px;}
      /* chat-app-style sidebar: grow the content column so Settings pins to the bottom.
         The item list is nested wrappers; make each flex+grow so margin-top:auto reaches
         a tall container, then bottom-pin the Settings block via its layout wrapper. */
      [data-testid="stSidebarUserContent"] {display: flex; flex-direction: column; min-height: calc(100vh - 6rem);}
      [data-testid="stSidebarUserContent"] > div:first-child,
      [data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"]:has(> div > .st-key-settings-btn) {flex: 1; display: flex; flex-direction: column;}
      [data-testid="stLayoutWrapper"]:has(> .st-key-settings-btn) {margin-top: auto;}
    </style>
    """
)

# Pre-canned prompts shown as chips on an empty chat. Static — no backend.
CHIPS = [
    "Am I training enough for my goal?",
    "How's my sleep trending?",
    "Is my resting HR improving?",
    "What should I focus on this week?",
]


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
    """Stream an answer and persist both turns. Shared by chat input + chips."""
    if st.session_state.get("cid") is None:  # first message starts a conversation
        st.session_state.cid = db.new_conversation(conn, q)
    db.add_message(conn, st.session_state.cid, "user", q)
    st.chat_message("user").write(q)
    passages = rag.retrieve(conn, q)  # retrieve here so we can show which docs matched
    with st.chat_message("assistant"):
        try:
            text = st.write_stream(insights.answer(
                conn, q, model=st.session_state.get("model"), passages=passages))
        except Exception as e:
            text = f"Error: {e}"
            st.error(text)
        _sources(passages)
    db.add_message(conn, st.session_state.cid, "assistant", text)


def _sources(passages):
    """Show which uploaded docs an answer drew from. passages: [(text, source), ...]."""
    if not passages:
        return
    with st.expander("Sources"):
        seen = set()
        for text, source in passages:
            if source in seen:
                continue
            seen.add(source)
            st.markdown(f"**{source}** — {text[:200].strip()}…")


def _close_settings():
    st.session_state.show_settings = False  # dismiss callback: actually closes the modal


@st.dialog("Settings", width="large", on_dismiss=_close_settings)
def settings_dialog(conn):
    """Everything that isn't chat history. Logic moved verbatim from the old sidebar cards —
    a @st.dialog runs in a fragment, so the multi-step Garmin MFA flow survives its reruns."""
    st.caption(f"chat: `{db.CHAT_MODEL}` · embed: `{db.EMBED_MODEL}`")
    models = chat_models()
    default_i = models.index(db.CHAT_MODEL) if db.CHAT_MODEL in models else 0
    st.session_state.model = st.selectbox("Model", models, index=default_i)

    st.divider()
    st.subheader("Garmin sync")
    email = st.text_input("Email", value=secret("garmin_email"))
    password = st.text_input("Password", type="password", value=secret("garmin_password"))
    days = st.number_input("Days to sync", 1, 365, 30)

    def _run_sync(g):
        n_days, n_acts = garmin.sync(conn, g, int(days))
        st.success(f"Synced {n_days} days, {n_acts} activities")

    if st.button("Sync", width="stretch"):
        with st.spinner("Syncing Garmin…"):
            try:
                g = garmin.resume()  # cached token: no login call, no 429 risk
                if g is None:
                    g, needs_mfa = garmin.start_login(email or None, password or None)
                    if needs_mfa:
                        # MFA state lives on g — stash it, prompt for the code below.
                        st.session_state["mfa_g"] = g
                        st.rerun()
                _run_sync(g)
            except Exception as e:
                st.error(f"Sync failed: {e}")

    if "mfa_g" in st.session_state:
        st.info("Garmin sent a one-time code to your email. Enter it to finish.")
        code = st.text_input("MFA code")
        if st.button("Verify code", width="stretch"):
            with st.spinner("Verifying…"):
                try:
                    g = garmin.finish_mfa(st.session_state["mfa_g"], code.strip())
                    del st.session_state["mfa_g"]
                    _run_sync(g)
                except Exception as e:
                    st.error(f"MFA failed: {e}")

    if st.button("Sign out", width="stretch"):
        garmin.sign_out()
        st.session_state.pop("mfa_g", None)
        st.success("Signed out — cached Garmin session cleared.")

    st.divider()
    st.subheader("Goals")
    goals = st.text_area("Your training goals", value=db.get_goals(conn), height=120,
                         placeholder="e.g. Run a sub-20 5k by fall; sleep 8h consistently")
    if st.button("Save goals", width="stretch"):
        db.set_goals(conn, goals)
        st.success("Saved")

    st.divider()
    st.subheader("Trainer knowledge")
    st.caption(f"{db.chunk_count(conn)} chunks stored")
    pdfs = st.file_uploader("Upload coaching PDFs/books", type=["pdf", "md", "txt"],
                            accept_multiple_files=True)
    if pdfs and st.button("Ingest", width="stretch"):
        for pdf in pdfs:
            if conn.execute("SELECT 1 FROM chunks WHERE source=? LIMIT 1", (pdf.name,)).fetchone():
                st.info(f"Skipped {pdf.name} (already ingested)")
                continue
            tmp = os.path.join(tempfile.gettempdir(), pdf.name)
            with open(tmp, "wb") as f:
                f.write(pdf.getbuffer())
            with st.spinner(f"Embedding {pdf.name}…"):
                try:
                    added = rag.ingest(conn, tmp, source=pdf.name)
                    st.success(f"Added {added} chunks from {pdf.name}")
                except Exception as e:
                    st.error(f"Ingest failed for {pdf.name}: {e}")

    st.divider()
    st.caption(
        "🔒 Your password goes only to Garmin's official login and is never saved. "
        "Your metrics and questions stay on this machine (local Ollama) — "
        "nothing is sent to any cloud AI."
    )


conn = get_conn()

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
    if not history and not st.session_state.get("pending"):
        with st.container(key="hero"):
            st.markdown("## Ask your coach anything")
            st.caption("Grounded in your Garmin metrics, goals, and uploaded coaching material.")
        cols = st.columns(len(CHIPS), gap="small")
        for i, (col, chip) in enumerate(zip(cols, CHIPS)):
            with col.container(key=f"chip-{i}"):
                # Stash + rerun so the answer renders full-width below, not inside this
                # quarter-width column (where _ask would otherwise stream a cramped reply).
                if st.button(chip, width="stretch", type="secondary"):
                    st.session_state.pending = chip
                    st.rerun()
    else:
        for m in history:
            st.chat_message(m["role"]).write(m["content"])
    q = st.chat_input("Ask about your training…") or st.session_state.pop("pending", None)
    if q:
        _ask(conn, q)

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
