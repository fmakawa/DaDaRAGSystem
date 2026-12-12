# RAG System — my project

My implementation of the "Design and deploy a RAG system" project: a question-answering system over
public events (OpenAgenda), retrieving relevant events and answering grounded in them.

## Plan

Follow the 5-week study plan (in OneDrive: `Courses/DaDaRAGSystem/`). Short version:
1. Ingest + clean the event data
2. Chunk + embed + build the vector index (Faiss)
3. Retrieval + grounded generation
4. Evaluation
5. API + Docker + deploy

## Setup

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                  # (create this as I add deps)
cp .env.example .env                             # add my API key(s)
```

## Layout (to fill in)

```
src/     core pipeline (ingest, clean, chunk, embed, index, rag)
api/     FastAPI app
scripts/ CLI entry points
tests/   tests
data/    raw + processed event data (gitignored)
docs/    notes, report
```

---
Reference solution for comparison: `../reference/` (consult after attempting, not before).
