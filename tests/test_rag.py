from datetime import date

from langchain_core.documents import Document

from puls_rag import index
from puls_rag.rag import RagChain


def _store(settings, embeddings):
    docs = [
        Document(page_content="concert de jazz à Lyon au Transbordeur le 2026-06-01",
                 metadata={"uid": "e1", "title": "Jazz", "city": "Lyon", "date": "2026-06-01", "url": "u1"}),
        Document(page_content="exposition photo à Paris le 2026-05-10",
                 metadata={"uid": "e2", "title": "Photo", "city": "Paris", "date": "2026-05-10", "url": "u2"}),
    ]
    return index.build(docs, embeddings)


def test_ask_returns_answer_and_traceable_sources(settings, embeddings, fake_llm):
    chain = RagChain(_store(settings, embeddings), fake_llm, k=2, today=date(2026, 5, 1))
    result = chain.ask("Un concert à Lyon ?")
    assert result.answer  # the fake LLM's canned grounded answer
    assert result.sources, "a RAG answer must carry its sources"
    assert all(set(s) == {"uid", "title", "city", "date", "url"} for s in result.sources)


def test_sources_are_deduped_on_uid(settings, embeddings, fake_llm):
    # two chunks of the same event must collapse to one source
    docs = [
        Document(page_content="partie 1 du concert de jazz à Lyon",
                 metadata={"uid": "e1", "title": "Jazz", "city": "Lyon", "date": "2026-06-01", "url": "u"}),
        Document(page_content="partie 2 du concert de jazz à Lyon",
                 metadata={"uid": "e1", "title": "Jazz", "city": "Lyon", "date": "2026-06-01", "url": "u"}),
    ]
    chain = RagChain(index.build(docs, embeddings), fake_llm, k=2, today=date(2026, 5, 1))
    result = chain.ask("concert jazz")
    assert len(result.sources) == 1
