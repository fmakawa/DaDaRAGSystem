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


def _events(embeddings, today_docs):
    return index.build(
        [
            Document(page_content=text, metadata={"uid": uid, "title": uid, "city": city, "department": dep,
                                                  "date": start, "date_end": end, "url": "u"})
            for uid, text, city, dep, start, end in today_docs
        ],
        embeddings,
    )


_TODAY = date(2026, 12, 21)
_DOCS = [
    ("paris-new", "concert de jazz à Paris", "Paris", "Paris", "2027-01-10", "2027-01-10"),
    ("paris-old", "concert de jazz à Paris", "Paris", "Paris", "2026-01-10", "2026-01-10"),
    ("versailles", "concert de jazz à Versailles", "Versailles", "Yvelines", "2027-01-11", "2027-01-11"),
]


def test_question_place_and_dates_filter_the_results(embeddings, fake_llm):
    chain = RagChain(_events(embeddings, _DOCS), fake_llm, k=3, today=_TODAY)
    # no place or date in the question: upcoming only, so the January 2026 event is dropped
    assert {s["uid"] for s in chain.ask("concert de jazz").sources} == {"paris-new", "versailles"}
    # a place in the question narrows to that place
    assert [s["uid"] for s in chain.ask("concert de jazz à Versailles").sources] == ["versailles"]


def test_no_matching_event_gives_the_english_no_match_message(embeddings, fake_llm):
    chain = RagChain(_events(embeddings, _DOCS), fake_llm, k=3, today=_TODAY)
    result = chain.ask("concert de jazz en mars 2030")
    assert result.answer == "I could not find any matching events."
    assert result.sources == []


def test_prompt_carries_language_and_todays_date(embeddings):
    from langchain_core.runnables import RunnableLambda

    seen = []
    llm = RunnableLambda(lambda prompt: seen.append(prompt.to_string()) or "ok")
    docs = _events(embeddings, _DOCS)
    RagChain(docs, llm, k=2, today=_TODAY).ask("concert de jazz")
    assert "Always answer in English" in seen[0] and "2026-12-21" in seen[0]
    RagChain(docs, llm, k=2, today=_TODAY, language="French").ask("concert de jazz")
    assert "Always answer in French" in seen[1]
