"""Single source of truth for configuration.

WHY pydantic-settings and not os.getenv scattered everywhere: one typed object, validated once at
import, is the only place a secret or a knob is read. Everything downstream takes a Settings (or its
fields) as an argument — no module reaches into the environment on its own. That makes the whole
pipeline testable: a test constructs Settings(embed_provider="huggingface", ...) and nothing touches
the network or a real key.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # provider
    embed_provider: Literal["mistral", "huggingface"] = "mistral"
    mistral_api_key: str = ""
    mistral_embed_model: str = "mistral-embed"
    mistral_chat_model: str = "mistral-small-latest"
    hf_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # retrieval / generation
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieve_k: int = 4
    temperature: float = 0.1
    answer_language: str = "English"  # any language name the chat model understands

    # data scope
    event_region: str = "Île-de-France"
    # Some records misspell or omit the region, so the region's departments are matched too.
    event_departments: str = (
        "Paris,Seine-et-Marne,Yvelines,Essonne,Hauts-de-Seine,"
        "Seine-Saint-Denis,Val-de-Marne,Val-d'Oise"
    )
    event_lookback_days: int = 365
    event_horizon_days: int = 365
    max_events: int = 10000

    # api
    rebuild_token: str = "change-me"

    # paths (resolved against repo root so cwd never matters)
    index_dir: str = "index"
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_lt_size(cls, v: int, info) -> int:
        # A splitter with overlap >= size loops forever / drops content. Fail at config time, loudly.
        size = info.data.get("chunk_size", 1000)
        if v >= size:
            raise ValueError(f"chunk_overlap ({v}) must be < chunk_size ({size})")
        return v

    @property
    def departments(self) -> list[str]:
        return [d.strip() for d in self.event_departments.split(",") if d.strip()]

    @property
    def index_path(self) -> Path:
        return REPO_ROOT / self.index_dir

    @property
    def raw_path(self) -> Path:
        return REPO_ROOT / self.raw_dir

    @property
    def processed_path(self) -> Path:
        return REPO_ROOT / self.processed_dir

    def require_mistral_key(self) -> str:
        # Called only on paths that actually hit Mistral, so HF-only runs never need a key.
        if not self.mistral_api_key:
            raise RuntimeError(
                "MISTRAL_API_KEY is empty. Set it in .env, or set EMBED_PROVIDER=huggingface "
                "for a fully local run (note: the chat model still defaults to Mistral — "
                "see docs/ARCHITECTURE.md for the all-local option)."
            )
        return self.mistral_api_key


@lru_cache
def get_settings() -> Settings:
    # Cached so the .env is parsed once per process; tests override by constructing Settings directly.
    return Settings()
