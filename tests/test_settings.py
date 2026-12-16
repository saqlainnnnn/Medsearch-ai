import pytest
from pydantic import ValidationError

from app.config.settings import Settings


def make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_defaults_retrieve_more_candidates_than_they_keep() -> None:
    config = make_settings()

    assert config.top_k == 30
    assert config.final_top_k == 5
    assert config.top_k > config.final_top_k


def test_chunk_settings_are_in_tokens() -> None:
    config = make_settings()

    assert config.chunk_size_tokens == 256
    assert config.chunk_overlap_tokens == 32


def test_final_top_k_above_top_k_rejected() -> None:
    with pytest.raises(ValidationError, match="final_top_k"):
        make_settings(top_k=5, final_top_k=10)


def test_overlap_not_smaller_than_size_rejected() -> None:
    with pytest.raises(ValidationError, match="chunk_overlap_tokens"):
        make_settings(chunk_size_tokens=64, chunk_overlap_tokens=64)


def test_unknown_provider_rejected() -> None:
    with pytest.raises(ValidationError):
        make_settings(llm_provider="openai")


def test_no_api_key_needed_to_load_settings(monkeypatch) -> None:
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    config = make_settings()

    assert config.cerebras_api_key is None
    assert config.groq_api_key is None


def test_settings_read_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("TOP_K", "40")
    monkeypatch.setenv("FINAL_TOP_K", "8")

    config = make_settings()

    assert (config.top_k, config.final_top_k) == (40, 8)
