from unittest.mock import Mock

import pytest

from app.config.settings import Settings
from app.llm.exceptions import LLMConfigurationError
from app.llm.factory import create_llm


def make_settings(**overrides) -> Settings:
    # _env_file=None: ignore the developer's local .env.
    values = {"cerebras_api_key": None, "groq_api_key": None, **overrides}
    return Settings(_env_file=None, **values)


def test_cerebras_selected(monkeypatch) -> None:
    client_cls = Mock()
    monkeypatch.setattr("app.llm.cerebras.Cerebras", client_cls)

    llm = create_llm(make_settings(llm_provider="cerebras", cerebras_api_key="ck"))

    assert type(llm).__name__ == "CerebrasLLM"
    assert client_cls.call_args.kwargs["api_key"] == "ck"


def test_groq_selected(monkeypatch) -> None:
    client_cls = Mock()
    monkeypatch.setattr("app.llm.groq.Groq", client_cls)

    llm = create_llm(
        make_settings(llm_provider="groq", groq_api_key="gk", llm_model="gm")
    )

    assert type(llm).__name__ == "GroqLLM"
    assert llm.model == "gm"
    assert client_cls.call_args.kwargs["api_key"] == "gk"


def test_settings_are_forwarded(monkeypatch) -> None:
    client_cls = Mock()
    monkeypatch.setattr("app.llm.groq.Groq", client_cls)

    llm = create_llm(
        make_settings(
            llm_provider="groq",
            groq_api_key="gk",
            llm_timeout_seconds=7.0,
            llm_max_retries=5,
        )
    )

    assert client_cls.call_args.kwargs["timeout"] == 7.0
    assert llm._max_retries == 5


@pytest.mark.parametrize("provider", ["cerebras", "groq"])
def test_missing_key_for_selected_provider_raises(provider) -> None:
    with pytest.raises(LLMConfigurationError, match="API_KEY"):
        create_llm(make_settings(llm_provider=provider))


def test_key_for_other_provider_is_not_required(monkeypatch) -> None:
    monkeypatch.setattr("app.llm.groq.Groq", Mock())

    create_llm(make_settings(llm_provider="groq", groq_api_key="gk"))


def test_api_key_is_not_exposed_in_repr() -> None:
    config = make_settings(cerebras_api_key="csk-super-secret")

    assert "csk-super-secret" not in repr(config)
    assert "csk-super-secret" not in str(config.model_dump())
