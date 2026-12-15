from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application configuration loaded from environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ==========================
    # LLM
    # ==========================

    llm_provider: Literal["cerebras", "groq"] = Field(default="cerebras")
    llm_model: str = Field(default="qwen-3-32b")

    # Only the key for the selected provider is required; create_llm()
    # checks it when the client is built, so the app imports without keys.
    cerebras_api_key: SecretStr | None = Field(default=None)
    groq_api_key: SecretStr | None = Field(default=None)

    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=1)
    llm_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="Per-request timeout for the LLM HTTP call.",
    )
    llm_max_retries: int = Field(
        default=3,
        ge=0,
        description="Retries after the first attempt, for transient errors only.",
    )

    # ==========================
    # Embeddings
    # ==========================

    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")

    # ==========================
    # Reranker
    # ==========================

    reranker_model: str = Field(
        default="BAAI/bge-reranker-base"
    )

    # ==========================
    # Retrieval
    # ==========================

    top_k: int = Field(
        default=30,
        ge=1,
        description=(
            "First-stage candidates: how many chunks hybrid retrieval "
            "(BM25 + FAISS + RRF) passes to the reranker."
        ),
    )
    final_top_k: int = Field(
        default=5,
        ge=1,
        description="Chunks kept after cross-encoder reranking and sent to the LLM.",
    )
    rrf_k: int = Field(default=60, ge=1)

    # ==========================
    # Chunking
    # ==========================

    # Sizes are in tokens of the embedding model's tokenizer, not characters,
    # so a chunk always fits the embedder's window (512 for bge-small) with
    # no silent truncation.
    chunk_size_tokens: int = Field(default=256, ge=16)
    chunk_overlap_tokens: int = Field(default=32, ge=0)

    # ==========================
    # Paths
    # ==========================

    data_dir: str = Field(default="data")
    raw_data_dir: str = Field(default="data/raw")
    processed_data_dir: str = Field(default="data/processed")
    index_dir: str = Field(default="data/indexes")

    # ==========================
    # Logging
    # ==========================

    log_level: str = Field(default="INFO")

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.final_top_k > self.top_k:
            raise ValueError(
                "final_top_k must be <= top_k (cannot rerank down to more "
                "chunks than were retrieved)."
            )
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be < chunk_size_tokens.")
        return self


@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.
    """
    return Settings()


settings = get_settings()
