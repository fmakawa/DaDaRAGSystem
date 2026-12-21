import pytest
from langchain_core.documents import Document

from puls_rag import index


def _docs():
    return [
        Document(page_content="concert de jazz à Lyon au Transbordeur", metadata={"uid": "e1", "title": "Jazz"}),
        Document(page_content="exposition de photographie à Paris", metadata={"uid": "e2", "title": "Photo"}),
    ]


def test_build_save_load_round_trip(settings, embeddings):
    store = index.build(_docs(), embeddings)
    index.save(store, settings)

    reloaded = index.load(embeddings, settings)
    hits = reloaded.similarity_search("jazz Lyon", k=1)
    assert hits[0].metadata["uid"] == "e1"


def test_build_rejects_empty(embeddings):
    with pytest.raises(ValueError):
        index.build([], embeddings)


def test_load_without_index_is_clear_error(settings, embeddings):
    with pytest.raises(FileNotFoundError):
        index.load(embeddings, settings)


def test_load_refuses_provider_mismatch(settings, embeddings):
    store = index.build(_docs(), embeddings)
    index.save(store, settings)  # saved as provider=huggingface
    settings.embed_provider = "mistral"
    with pytest.raises(RuntimeError, match="provider"):
        index.load(embeddings, settings)
