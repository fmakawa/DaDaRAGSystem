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
