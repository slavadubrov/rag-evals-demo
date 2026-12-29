"""Settings from the environment and from .env. See .env.example."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

# The OpenAI SDK reads the key from the environment, not from these settings.
load_dotenv(ROOT / ".env", override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Qdrant: a local folder, or a server if qdrant_url is set
    qdrant_url: str | None = None
    qdrant_path: Path = ROOT / "qdrant_storage"
    qdrant_collection: str = "scifact"

    # Language models
    rag_evals_default_model: str = "gpt-5.6-luna"
    rag_evals_judge_model: str = "gpt-5.6-luna"
    rag_evals_third_judge: str = "gpt-5.6-terra"
    rag_evals_backend: Literal["auto", "live", "mock"] = "mock"

    openai_api_key: SecretStr | None = None

    # Search models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Limits for each LLM object
    llm_timeout: float = Field(default=60.0, gt=0)
    llm_max_tokens: int = Field(default=4096, gt=0)
    llm_max_calls: int = Field(default=200, gt=0)
    reasoning_effort: str = "low"

    # Limits for --quality-gates
    threshold_recall_at_10: float = Field(default=0.85, ge=0, le=1)
    threshold_mrr: float = Field(default=0.6, ge=0, le=1)
    threshold_filter_false_exclusion: float = Field(default=0.02, ge=0, le=1)
    threshold_faithfulness: float = Field(default=0.85, ge=0, le=1)

    # Paths
    data_dir: Path = ROOT / "data"
    cache_dir: Path = ROOT / "data" / "cache"
    golden_dir: Path = ROOT / "data" / "golden"


settings = Settings()
