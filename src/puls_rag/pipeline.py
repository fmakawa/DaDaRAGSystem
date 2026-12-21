"""End-to-end build: raw events -> clean -> chunk -> embed -> Faiss -> disk.

This is the one place the five modules are wired together, so the CLI script and the API's /rebuild
endpoint share exactly the same path — no second, drifting copy of the build logic.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import clean, chunk, ingest, index
from .config import Settings
from .embeddings import get_embeddings


@dataclass
class BuildReport:
    raw_events: int
    documents: int
    chunks: int
    provider: str


def rebuild_index(settings: Settings, *, fetch: bool = True) -> BuildReport:
    if fetch:
        rows = ingest.fetch_events(
            settings.event_region,
            settings.departments,
            settings.event_lookback_days,
            settings.event_horizon_days,
            settings.max_events,
        )
        ingest.save_raw(rows, settings.raw_path)
    else:
        rows = ingest.load_raw(settings.raw_path)

    docs = clean.clean(rows)
    chunks = chunk.chunk(docs, settings.chunk_size, settings.chunk_overlap)
    store = index.build(chunks, get_embeddings(settings))
    index.save(store, settings)

    return BuildReport(
        raw_events=len(rows),
        documents=len(docs),
        chunks=len(chunks),
        provider=settings.embed_provider,
    )
