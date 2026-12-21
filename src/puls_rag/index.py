"""Build, persist and load the Faiss vector index.

WHY Faiss (and faiss-cpu specifically): the brief names it, and it is the right default — an in-process
library, no server to run, exact or approximate search, scales far past a POC. We use the LangChain
FAISS wrapper so the retriever, the docstore and the save/load format are one object.

NOTE (version drift, the exact thing the course warns about): importing FAISS emits a
`langchain-community is being sunset` DeprecationWarning. As of the 0.3 line the FAISS integration has
NOT been extracted into a standalone package yet, so langchain_community is still the correct import —
the warning is a general notice, not a FAISS-specific move. If a `langchain-faiss` package later ships,
this one line is where you'd switch.

WHY a provider sidecar file: a Faiss index is just float vectors; it does not know which embedder made
them. Querying a 1024-dim (Mistral) index with a 384-dim (HF) query vector fails deep inside Faiss with
an opaque error. We write the provider + model next to the index and refuse a mismatched load up front
with a message that tells you to rebuild. (Merge-gate item 2: stale/mismatched state caught early.)

WHY save_local/load_local with allow_dangerous_deserialization: the LangChain FAISS loader pickles the
docstore. The flag is required and is safe HERE because we only ever load an index this app wrote into
its own INDEX_DIR — never a file from an untrusted source. That provenance is the whole justification;
do not copy this flag to a path that loads user-supplied indexes.
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .config import Settings

_META = "provider.json"


def build(docs: list[Document], embeddings: Embeddings) -> FAISS:
    if not docs:
        raise ValueError("cannot build an index from zero documents")
    return FAISS.from_documents(docs, embeddings)


def save(store: FAISS, settings: Settings) -> Path:
    path = settings.index_path
    path.mkdir(parents=True, exist_ok=True)
    store.save_local(str(path))
    (path / _META).write_text(
        json.dumps(
            {
                "provider": settings.embed_provider,
                "model": (
                    settings.mistral_embed_model
                    if settings.embed_provider == "mistral"
                    else settings.hf_embed_model
                ),
            }
        ),
        encoding="utf-8",
    )
    return path


def load(embeddings: Embeddings, settings: Settings) -> FAISS:
    path = settings.index_path
    meta_file = path / _META
    if not meta_file.exists():
        raise FileNotFoundError(
            f"No index at {path}. Build it with `python scripts/build_index.py`."
        )
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if meta.get("provider") != settings.embed_provider:
        raise RuntimeError(
            f"Index was built with provider={meta.get('provider')!r} but EMBED_PROVIDER is "
            f"{settings.embed_provider!r}. Rebuild: `python scripts/build_index.py`."
        )
    return FAISS.load_local(
        str(path), embeddings, allow_dangerous_deserialization=True
    )
