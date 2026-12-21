"""The RAG chain: retrieve -> ground -> generate, with sources returned alongside the answer.

WHY the pieces are assembled here and not in the API: the API is transport; this is the system. A test
can build a RagChain over a fake store and a fake LLM and assert on behaviour with no network.

THE TWO DECISIONS THAT MAKE OR BREAK A RAG ANSWER, both owned by this file:

  1. The prompt is GROUNDED and REFUSAL-ALLOWED. The model is told to answer only from the retrieved
     context and to say it doesn't know otherwise. Without this a RAG system confidently invents events
     — the single most common failure the eval harness (faithfulness metric) exists to catch.

  2. Sources travel WITH the answer. We return the retrieved Documents' metadata so the caller can cite
     them. A RAG answer the user can't trace back to an event is indistinguishable from a hallucination.

WHY temperature is low (0.1): this is extractive QA over a fixed corpus, not creative writing. We want
the same grounded answer every time, not variety.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from .config import Settings
from .filters import parse_filters

SYSTEM = (
    "You are the Puls-Events assistant. Answer the question ONLY from the events given in the "
    "context. The events are written in French; translate what you need. If the context does not "
    "contain the answer, say clearly that you do not know. Never invent an event, a date or a "
    "place. Name the events you use. Always answer in {language}. Today is {today}."
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)

NO_MATCH = "I could not find any matching events."


def _format(docs: list[Document]) -> str:
    # Number the passages so the model (and a debugging human) can point at one.
    blocks = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        when = m.get("date", "?")
        if m.get("date_end") and m["date_end"] != when:
            when = f"{when} to {m['date_end']}"
        tag = f"[{i}] {m.get('title', '?')} — {m.get('city', '?')} ({when})"
        blocks.append(f"{tag}\n{d.page_content}")
    return "\n\n".join(blocks)


def _source(d: Document) -> dict[str, Any]:
    m = d.metadata
    return {k: m.get(k, "") for k in ("uid", "title", "city", "date", "url")}


@dataclass
class Answer:
    answer: str
    sources: list[dict[str, Any]]


class RagChain:
    def __init__(
        self,
        store: FAISS,
        llm: BaseChatModel,
        k: int,
        today: date | None = None,
        language: str = "English",
    ):
        self.store = store
        self.k = k
        self.language = language
        self.today = today  # fixed in tests; None means the real date at question time
        self._gen = PROMPT | llm | StrOutputParser()
        # The places present in the index, so a question can be matched against them.
        metadata = [d.metadata for d in store.docstore._dict.values()]
        self.cities = {m["city"] for m in metadata if m.get("city")}
        self.departments = {m["department"] for m in metadata if m.get("department")}

    def retrieve(self, question: str, today: date) -> list[Document]:
        """The k most similar events that also match the place and dates in the question."""
        wanted = parse_filters(question, today, self.cities, self.departments)
        total = self.store.index.ntotal
        # The LangChain wrapper filters AFTER the vector search, so search the whole (flat) index:
        # otherwise a narrow filter could miss matches that rank below the first few hundred.
        hits = self.store.similarity_search(question, k=total, fetch_k=total, filter=wanted.matches)
        # One chunk per event, so a long description cannot take several of the k slots.
        seen: set[str] = set()
        docs: list[Document] = []
        for d in hits:
            uid = d.metadata.get("uid")
            if uid and uid in seen:
                continue
            seen.add(uid)
            docs.append(d)
            if len(docs) == self.k:
                break
        return docs

    def ask(self, question: str) -> Answer:
        today = self.today or date.today()
        docs = self.retrieve(question, today)
        if not docs:
            return Answer(NO_MATCH, [])
        answer = self._gen.invoke(
            {
                "context": _format(docs),
                "question": question,
                "today": today.isoformat(),
                "language": self.language,
            }
        )
        return Answer(answer=answer.strip(), sources=[_source(d) for d in docs])


def default_llm(settings: Settings) -> BaseChatModel:
    from langchain_mistralai import ChatMistralAI

    return ChatMistralAI(
        model=settings.mistral_chat_model,
        api_key=settings.require_mistral_key(),
        temperature=settings.temperature,
    )
