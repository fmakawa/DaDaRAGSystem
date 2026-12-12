# Week 1 — Foundations & data ingest

**Done this week**
- Project scaffold: `requirements.txt`, `.env.example`, `.gitignore`, `pytest.ini`.
- `src/puls_rag/config.py` — typed settings loaded from env (keys, model names, paths).
- `src/puls_rag/ingest.py` — pull events from the OpenDataSoft Explore API (public, no key).
- `src/puls_rag/clean.py` — normalise raw records into clean, de-duplicated documents.
- `scripts/fetch_events.py` — CLI to fetch and cache raw events to `data/raw/`.
- `tests/test_clean.py` (+ `tests/conftest.py` fixtures).

**Compare against**
- Your `config.py` field set and your cleaning rules. Watch date/HTML/whitespace handling and how
  you drop empty or duplicate events — that is where `test_clean.py` bites.

**Run**
`pytest -q tests/test_clean.py` — should pass offline. `python scripts/fetch_events.py` hits the live API.
