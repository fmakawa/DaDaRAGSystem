"""Test fixtures: everything here runs with NO network and NO API key.

The merge-gate / CLAUDE.md rule is that tests pass in CI with no live services. So the default fixtures
swap the two things that would otherwise reach out — the embedder and the chat model — for deterministic
fakes. Tests that genuinely need the live Mistral API or OpenAgenda are marked @pytest.mark.live and
skipped by `pytest -m "not live"`.
"""
import hashlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "api"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402

from puls_rag.config import Settings  # noqa: E402

_DIM = 64


class DeterministicEmbeddings(Embeddings):
    """A stable char-bigram embedding: no network, and similar strings land near each other so
    nearest-neighbour retrieval still means something in tests."""

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * _DIM
        t = text.lower()
        for i in range(len(t) - 1):
            h = int(hashlib.md5(t[i : i + 2].encode()).hexdigest(), 16)
            v[h % _DIM] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture
def settings(tmp_path) -> Settings:
    # HuggingFace provider label avoids any Mistral key requirement; paths point at a temp dir so
    # tests never touch the repo's real index/data.
    return Settings(
        embed_provider="huggingface",
        chunk_size=200,
        chunk_overlap=40,
        retrieve_k=3,
        index_dir=str(tmp_path / "index"),
        raw_dir=str(tmp_path / "raw"),
        processed_dir=str(tmp_path / "proc"),
        rebuild_token="test-token",
        _env_file=None,  # do NOT read the developer's real .env during tests
    )


@pytest.fixture
def embeddings() -> DeterministicEmbeddings:
    return DeterministicEmbeddings()


@pytest.fixture
def fake_llm() -> FakeListChatModel:
    return FakeListChatModel(responses=["Événement trouvé : concert au Transbordeur à Lyon."])


@pytest.fixture
def raw_events() -> list[dict]:
    return [
        {
            "uid": "e1",
            "title_fr": "Concert de jazz",
            "longdescription_fr": "<p>Un <b>concert</b> de jazz au Transbordeur.</p>",
            "firstdate_begin": "2026-06-01T20:00:00+02:00",
            "location_name": "Le Transbordeur",
            "location_city": "Lyon",
            "location_region": "Auvergne-Rhône-Alpes",
            "keywords_fr": ["musique", "jazz"],
            "canonicalurl": "https://openagenda.com/e1",
        },
        {
            "uid": "e2",
            "title_fr": "Exposition photo",
            "description_fr": "Une exposition de photographie contemporaine à Paris.",
            "firstdate_begin": "2026-05-10T10:00:00+02:00",
            "location_name": "Galerie Nord",
            "location_city": "Paris",
            "keywords_fr": ["art", "photo"],
            "canonicalurl": "https://openagenda.com/e2",
        },
        {"uid": "e3", "title_fr": "", "location_city": "Paris"},  # titleless -> must be dropped
    ]
