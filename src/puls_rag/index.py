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
