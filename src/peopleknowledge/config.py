"""Settings of the API, read from environment variables or from the project's .env file.

Every value has a default that works on the owner's machine with the local
embedded Qdrant, so that ``uvicorn`` can be started without any .env file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    rag_mode: Literal["local", "integration"] = "local"

    # Vector database. Empty QDRANT_URL = local embedded mode (the folder below).
    qdrant_path: Path = PROJECT_ROOT / "datasets" / "indexes" / "qdrant"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "peopleknowledge"

    # Embedding model: must be the one used by scripts/index_chunks.py.
    embedding_model: str = "BAAI/bge-m3"
    # Retrieval options (retrieval/retriever.py), each measured with evaluate_retrieval.py.
    retrieval_hybrid: bool = False  # + BM25 keyword search fused by RRF
    # table rows about other departments/jobs moved last; on: measured best (MRR 0.777 -> 0.818)
    retrieval_profile: bool = True
    retrieval_max_records: int | None = Field(default=3, ge=1)  # table rows kept in the top
    retrieval_candidates: int = Field(default=30, ge=1)  # pool before fusion / rerank / profile
    reranker_model: str | None = None  # e.g. BAAI/bge-reranker-v2-m3 (download it first)

    # Hugging Face cache. Set it (e.g. D:\huggingface) when the system variable is not visible.
    hf_home: str | None = None
    # Never download a model from the API: a missing model is an error, not a 2 GB surprise.
    hf_hub_offline: bool = True

    # Answer generation through Gemini or a local OpenAI-compatible server.
    llm_provider: Literal["local", "gemini"] = "local"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_max_tokens: int = Field(default=2048, ge=1)

    # Local llama.cpp settings. Timeout is shared by both providers.
    llm_base_url: str = "http://localhost:8080/v1"
    llm_api_key: str = "local"
    llm_model: str = "qwen2.5-1.5b-instruct"
    llm_temperature: float = Field(default=0.1, ge=0, le=2)
    llm_max_tokens: int = Field(default=300, ge=1)
    llm_timeout_seconds: float = Field(default=120.0, gt=0)

    # Private HR integration. A public RSA key is required to enable verification.
    hr_jwt_public_key: str | None = None
    hr_jwt_public_key_path: Path | None = None
    hr_jwt_issuer: str = Field(default="peopleknowledge-hr-backend", min_length=1)
    hr_jwt_audience: str = Field(default="peopleknowledge-rag", min_length=1)
    access_matrix_path: Path = PROJECT_ROOT / "datasets" / "metadata" / "access_matrix.yaml"

    gold_path: Path = PROJECT_ROOT / "datasets" / "evaluation" / "rag_questions_gold.jsonl"
    rules_path: Path = PROJECT_ROOT / "datasets" / "metadata" / "canonical_policy_rules.yaml"
    company_profile_path: Path = PROJECT_ROOT / "datasets" / "metadata" / "company_profile.yaml"
    # Every answer of the API is appended here (never rewritten), for the evaluation dashboard.
    answer_history_path: Path = (
        PROJECT_ROOT / "datasets" / "evaluation" / "answer_history.jsonl"
    )

    def apply_hugging_face_environment(self) -> None:
        """Must run BEFORE sentence-transformers is imported."""

        if self.hf_home:
            os.environ["HF_HOME"] = self.hf_home
        if self.hf_hub_offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")


@lru_cache
def get_settings() -> Settings:
    return Settings()
