"""Build the embedding function for the configured provider.

WHY a factory and not a hard-coded model: the course asks to compare an API embedder (Mistral) against
a local one (HuggingFace). Keeping both behind one `get_embeddings(settings)` call means the index
builder, the API and the eval harness never branch on provider — they just embed.

TRADE-OFF the study plan unpacks:
  - mistral-embed: 1024-dim, strong multilingual (our events are French), costs per token, needs a key,
    needs network. Best retrieval quality here.
  - all-MiniLM-L6-v2 (HuggingFace, via sentence-transformers): 384-dim, runs on CPU offline, free,
    weaker on French but fine for a demo. Zero-key path for CI and for "I lost my key" days.

IMPORTANT: the two produce DIFFERENT dimensions, so an index built with one CANNOT be queried with the
other. build_index.py writes the provider into the index metadata and load refuses a mismatch.
"""
from __future__ import annotations

from langchain_core.embeddings import Embeddings

from .config import Settings


def get_embeddings(settings: Settings) -> Embeddings:
    if settings.embed_provider == "mistral":
        from langchain_mistralai import MistralAIEmbeddings

        return MistralAIEmbeddings(
            model=settings.mistral_embed_model,
            api_key=settings.require_mistral_key(),
        )

    if settings.embed_provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        # model_kwargs cpu: never silently try CUDA on a laptop; encode_kwargs normalize so cosine
        # similarity == dot product, which is what Faiss IndexFlatL2/IP expects.
        return HuggingFaceEmbeddings(
            model_name=settings.hf_embed_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    raise ValueError(f"unknown embed_provider: {settings.embed_provider!r}")
