<p align="center">
  <img src="assetts/garmo-readme-Photoroom.png" width="640" alt="garmo — a smartwatch running on a treadmill">
</p>

<p align="center">
  <em>Your Garmin data + your coaching books, talking to each other. All local.</em>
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

