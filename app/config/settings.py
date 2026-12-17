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

    pdf_loader: Literal["plain", "layout"] = Field(
        default="layout",
        description=(
            "plain: page text only. layout: also detects headings and drops "
            "running headers/footers (needed by the section chunker)."
        ),
    )
    chunker: Literal["recursive", "section"] = Field(
        default="section",
        description=(
            "recursive: one text stream, split by size. section: splits "
            "within detected sections, skips back matter, makes parents."
        ),
    )
    parent_chunk_tokens: int = Field(
        default=1024,
        ge=16,
        description="Size of the parent passages the section chunker makes.",
    )
    contextual_headers: bool = Field(
        default=True,
        description="Index each chunk with its document title and section path.",
    )
    skip_back_matter: bool = Field(
        default=True,
        description="Leave reference lists, resources and acknowledgments out of the index.",
    )
    parent_child_retrieval: bool = Field(
        default=False,
        description=(
            "Retrieve and rerank small chunks, then send the LLM the parent "
            "passage around each hit. Needs chunker=section."
        ),
    )
    parent_top_k: int = Field(
        default=3,
        ge=1,
        description=(
            "Parent passages sent to the LLM with parent-child retrieval "
            "(they are ~4x larger than chunks, so fewer than final_top_k)."
        ),
    )
    embedding_batch_size: int = Field(default=64, ge=1)
    index_keep_versions: int = Field(
        default=5,
        ge=1,
        description="Index versions kept on disk for rollback.",
    )

    # ==========================
    # Paths
    # ==========================

    data_dir: str = Field(default="data")
    raw_data_dir: str = Field(default="data/raw")
    processed_data_dir: str = Field(default="data/processed")
    index_dir: str = Field(default="data/indexes")
    eval_summary_path: str = Field(
        default="eval/results/provisional/summary.json",
        description="Evaluation summary shown in the demo UI (GET /eval/summary).",
    )
    llm_cache_dir: str | None = Field(
        default=None,
        description=(
            "If set, cache API answers on disk by (model, params, prompt): "
            "repeated questions are instant and use no quota. For demos."
        ),
    )

    # ==========================
    # Logging
    # ==========================

    log_level: str = Field(default="INFO")
    log_format: Literal["json", "text"] | None = Field(
        default=None,
        description=(
            "json: one object per line, for log shippers. text: for local "
            "reading. Unset: json for the API server, text for CLIs."
        ),
    )

    # ==========================
    # Observability
    # ==========================

    metrics_enabled: bool = Field(default=True, description="Serve Prometheus metrics at /metrics.")

    # Tracing is on only when both keys are set; otherwise a no-op tracer.
    langfuse_public_key: SecretStr | None = Field(default=None)
    langfuse_secret_key: SecretStr | None = Field(default=None)
    langfuse_host: str = Field(default="https://cloud.langfuse.com")
    langfuse_environment: str = Field(default="development")
    trace_content: bool = Field(
        default=True,
        description=(
            "Send question, prompt and answer text (PII-redacted) to the "
            "tracer. False sends only names, timings, usage and metadata."
        ),
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.final_top_k > self.top_k:
            raise ValueError(
                "final_top_k must be <= top_k (cannot rerank down to more "
                "chunks than were retrieved)."
            )
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be < chunk_size_tokens.")
        if self.chunker == "section":
            if self.pdf_loader != "layout":
                raise ValueError("chunker=section needs pdf_loader=layout (it uses headings).")
            if self.parent_chunk_tokens < self.chunk_size_tokens:
                raise ValueError("parent_chunk_tokens must be >= chunk_size_tokens.")
        if self.parent_child_retrieval and self.chunker != "section":
            raise ValueError("parent_child_retrieval needs chunker=section.")
        return self


@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.
    """
    return Settings()


settings = get_settings()
