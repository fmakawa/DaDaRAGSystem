**Added so far**
- Project scaffold: `requirements.txt`, `.env.example`, `.gitignore`, `pytest.ini`.
- `src/puls\_rag/config.py` — typed settings loaded from env (keys, model names, paths).
- `src/puls\_rag/ingest.py` — pull events from the OpenDataSoft Explore API (public, no key).
- `src/puls\_rag/clean.py` — normalise raw records into clean, de-duplicated documents.
- `scripts/fetch\_events.py` — CLI to fetch and cache raw events to `data/raw/`.
- `tests/test\_clean.py` (+ `tests/conftest.py` fixtures).
- `src/puls\_rag/chunk.py` — split clean documents into retrieval chunks.
- `src/puls\_rag/embeddings.py` — embedding backend (Mistral `mistral-embed` or local MiniLM).
- `src/puls\_rag/index.py` — build/load a Faiss index.
- `src/puls\_rag/pipeline.py` — wires ingest → clean → chunk → embed → index (`rebuild\_index`).
- `scripts/build\_index.py` — CLI to build the index into `data/processed/`.
- `tests/test\_chunk.py`, `tests/test\_index.py`.
- `src/puls_rag/rag.py` — retriever + prompt + `ChatMistralAI` answer chain with source grounding.
- `scripts/ask.py` — CLI: ask a question, print the grounded answer and its sources.
- `tests/test_rag.py` — uses a fake LLM (`FakeListChatModel` from `conftest.py`), no network.

**Run**
* Offline is just tests for now,  I havent started hosting a local model
`pytest -q tests/test_rag.py`

* Online
`python scripts/fetch_events.py` to fetch 10000 results based on regu¡ion stated. I chose Île-de-France (-365 / +365 days)  
`python scripts/build_index.py` to build the index that will be used
`python scripts/ask.py "what's on this weekend?"` 
