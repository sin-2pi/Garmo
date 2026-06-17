<p align="center">
  <img src="assetts/garmo-readme-Photoroom.png" width="640" alt="garmo — a smartwatch running on a treadmill">
</p>

<p align="center">
  <em>Your Garmin data + your coaching books, talking to each other. All local.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-FF6A1A?style=flat-square&logo=python&logoColor=white" alt="Python 3.13">
  <img src="https://img.shields.io/badge/Streamlit-app-FF6A1A?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Ollama-local%20LLM-FF6A1A?style=flat-square&logo=ollama&logoColor=white" alt="Ollama">
  <img src="https://img.shields.io/badge/SQLite-sqlite--vec-FF6A1A?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite + sqlite-vec">
  <img src="https://img.shields.io/badge/pandas-data-FF6A1A?style=flat-square&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/100%25-local-111111?style=flat-square" alt="100% local">
</p>

# garmo

Local training tracker that pulls your Garmin data, lets you upload coaching
books/PDFs ("trainers"), and answers questions / gives coaching insights by
combining **your metrics + your goals + that expert knowledge** via RAG —
all running locally on [Ollama](https://ollama.com).

## Setup

1. **Ollama** — install it, then pull the models:
   ```sh
   ollama pull llama3.1:8b        # chat / insights
   ollama pull nomic-embed-text   # embeddings
   ```
   (Override with `GARMO_CHAT_MODEL` / `GARMO_EMBED_MODEL`. If you change the
   embed model, also set `EMBED_DIM` in `garmo/db.py` to its dimension.)

2. **Python deps** — use a Python that supports loadable SQLite extensions
   (Homebrew or python.org build; the macOS system `/usr/bin/python3` does
   **not**). `sqlite-vec` needs this.
   ```sh
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run**
   ```sh
   streamlit run garmo/app.py
   ```

## Use

Open **⚙️ Settings** (bottom of the sidebar) — it's tabbed:

- **Sync**: enter your Garmin Connect email/password and *Sign in & sync*. Your
  password goes only to Garmin's official login and is never written to disk —
  only the OAuth token is cached (`~/.garminconnect`, `0600`). Once signed in,
  the form is replaced by a one-click *Resync*; *Sign out* wipes the cached
  token. Tick **Auto-resync daily** and pick a time to have the app catch up on
  load. To skip the form, put credentials in `.streamlit/secrets.toml` as
  `garmin_email` / `garmin_password` (gitignored) — but that stores your password
  in plaintext, so the form + token cache is the safer default.
- **Goals**: set a 5k target (mm:ss) and squat/bench/deadlift targets (lb or kg
  toggle), plus a freeform box for anything else. They're injected into every answer.
- **Knowledge**: upload coaching PDFs/Markdown to embed; a single progress bar
  tracks the whole batch.
- **System prompt**: edit the coach's instructions (or *Reset to default*).
- **Insights tab**: ask things like *"Am I training enough to hit my goal?"*
- **Metrics tab**: charts of steps / sleep / resting HR.

> **Auto-resync** only fires while the app is open in a browser (Streamlit has no
> background scheduler). For a truly unattended daily sync, add a cron job:
> ```sh
> */30 * * * * cd <repo> && .venv/bin/python -c "from garmo import db,garmin; \
> c=db.connect(); db.init_db(c); g=garmin.resume(); g and garmin.sync(c,g,2)"
> ```

Everything is stored in a single `garmo.db` SQLite file. The app stays fully
local: Streamlit telemetry is disabled and it binds to `127.0.0.1` only (see
`.streamlit/config.toml`), and `garmo` forces `GARTH_TELEMETRY_ENABLED=false`
so the Garmin library never phones home (it's off by default anyway).

## Test

```sh
python test_garmo.py    # offline: KNN retrieval + metrics summary (no Ollama needed)
```
