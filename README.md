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

- **Sidebar → Garmin sync**: enter your Garmin Connect email/password and
  click *Sync*. Your password goes only to Garmin's official login and is never
  written to disk — only the OAuth token is cached (`~/.garminconnect`, `0600`),
  so you won't re-enter the password each time. *Sign out* wipes that cached
  token. To skip the form, put credentials in `.streamlit/secrets.toml` as
  `garmin_email` / `garmin_password` (gitignored) — but that stores your password
  in plaintext, so the form + token cache is the safer default.
- **Sidebar → Goals**: write your goals; they're injected into every answer.
- **Sidebar → Trainer knowledge**: upload coaching PDFs to embed into the
  knowledge base.
- **Insights tab**: ask things like *"Am I training enough to hit my goal?"*
- **Metrics tab**: charts of steps / sleep / resting HR.

Everything is stored in a single `garmo.db` SQLite file. The app stays fully
local: Streamlit telemetry is disabled and it binds to `127.0.0.1` only (see
`.streamlit/config.toml`), and `garmo` forces `GARTH_TELEMETRY_ENABLED=false`
so the Garmin library never phones home (it's off by default anyway).

## Test

```sh
python test_garmo.py    # offline: KNN retrieval + metrics summary (no Ollama needed)
```
