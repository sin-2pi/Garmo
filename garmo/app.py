"""garmo — local training tracker + RAG coaching. Run: streamlit run garmo/app.py"""
import os
import sys
import tempfile

# Make `garmo` importable when run as a script via `streamlit run garmo/app.py`.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from garmo import db, garmin, insights, rag

st.set_page_config(page_title="garmo", layout="wide")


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


conn = get_conn()

with st.sidebar:
    st.title("garmo")
    st.caption(f"chat: `{db.CHAT_MODEL}` · embed: `{db.EMBED_MODEL}`")
    st.caption(
        "🔒 Your password goes only to Garmin's official login and is never saved. "
        "Your metrics and questions stay on this machine (local Ollama) — "
        "nothing is sent to any cloud AI."
    )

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

    if st.button("Sign out (clear cached session)", width="stretch"):
        garmin.sign_out()
        st.session_state.pop("mfa_g", None)
        st.success("Signed out — cached Garmin session cleared.")

    st.subheader("Goals")
    goals = st.text_area("Your training goals", value=db.get_goals(conn), height=120,
                         placeholder="e.g. Run a sub-20 5k by fall; sleep 8h consistently")
    if st.button("Save goals", width="stretch"):
        db.set_goals(conn, goals)
        st.success("Saved")

    st.subheader("Trainer knowledge")
    st.caption(f"{db.chunk_count(conn)} chunks stored")
    pdfs = st.file_uploader("Upload coaching PDFs/books", type="pdf", accept_multiple_files=True)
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

tab_chat, tab_metrics = st.tabs(["💬 Insights", "📊 Metrics"])

with tab_chat:
    st.session_state.setdefault("messages", [])
    for m in st.session_state.messages:
        st.chat_message(m["role"]).write(m["content"])
    q = st.chat_input("Ask about your training…")
    if q:
        st.session_state.messages.append({"role": "user", "content": q})
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            try:
                text = st.write_stream(insights.answer(conn, q))
            except Exception as e:
                text = f"Error: {e}"
                st.error(text)
        st.session_state.messages.append({"role": "assistant", "content": text})

with tab_metrics:
    rows = db.recent_daily(conn, 90)
    if not rows:
        st.info("No metrics yet — sync from the sidebar.")
    else:
        df = pd.DataFrame([dict(r) for r in rows]).sort_values("date")
        df["sleep_hours"] = df["sleep_seconds"] / 3600
        st.line_chart(df, x="date", y="steps")
        st.line_chart(df, x="date", y=["sleep_hours", "resting_hr"])
        st.dataframe(
            df[["date", "steps", "resting_hr", "sleep_hours", "sleep_score", "stress_avg"]],
            width="stretch", hide_index=True,
        )
