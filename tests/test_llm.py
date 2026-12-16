from unittest.mock import Mock

import cerebras.cloud.sdk as cerebras_sdk
import groq as groq_sdk
import pytest

from app.llm.cerebras import CerebrasLLM
from app.llm.chat import ProviderCompletion, RetryingChatLLM
from app.llm.exceptions import LLMError
from app.llm.groq import GroqLLM


class TransientError(Exception):
    pass


class PermanentError(Exception):
    pass


class FakeChatLLM(RetryingChatLLM):
    """RetryingChatLLM whose _complete replays scripted outcomes."""

    provider_name = "fake"

    def __init__(self, outcomes: list, max_retries: int = 3) -> None:
        super().__init__(
            model="fake-model",
            temperature=0.0,
            max_tokens=10,
            max_retries=max_retries,
            backoff_initial_seconds=0.0,
            backoff_max_seconds=0.0,
        )
        self._outcomes = list(outcomes)
        self.calls = 0

    def _complete(self, prompt: str) -> ProviderCompletion:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return ProviderCompletion(content=outcome, prompt_tokens=7, completion_tokens=3)

    def _is_transient(self, exc: BaseException) -> bool:
        return isinstance(exc, TransientError)


def test_success_on_first_attempt() -> None:
    llm = FakeChatLLM(["hello"])

    assert llm.generate("p") == "hello"
    assert llm.calls == 1


def test_transient_errors_are_retried_until_success() -> None:
    llm = FakeChatLLM([TransientError(), TransientError(), "ok"])

    assert llm.generate("p") == "ok"
    assert llm.calls == 3


def test_gives_up_after_max_retries_and_wraps_error() -> None:
    llm = FakeChatLLM([TransientError()] * 10, max_retries=2)

    with pytest.raises(LLMError) as info:
        llm.generate("p")

    assert llm.calls == 3  # first attempt + 2 retries
    assert isinstance(info.value.__cause__, TransientError)


def test_permanent_error_is_not_retried() -> None:
    llm = FakeChatLLM([PermanentError("bad request"), "never reached"])

    with pytest.raises(LLMError) as info:
        llm.generate("p")

    assert llm.calls == 1
    assert isinstance(info.value.__cause__, PermanentError)


@pytest.mark.parametrize("empty", [None, ""])
def test_empty_content_raises(empty) -> None:
    with pytest.raises(LLMError, match="empty"):
        FakeChatLLM([empty]).generate("p")


def test_failure_is_logged_without_prompt(caplog) -> None:
    llm = FakeChatLLM([PermanentError("boom")])

    with caplog.at_level("ERROR"), pytest.raises(LLMError):
        llm.generate("SECRET PATIENT PROMPT")

    assert "PermanentError" in caplog.text
    assert "SECRET PATIENT PROMPT" not in caplog.text


def test_retries_are_logged_as_warnings(caplog) -> None:
    llm = FakeChatLLM([TransientError(), "ok"])

    with caplog.at_level("WARNING"):
        llm.generate("p")

    assert "attempt 1/4" in caplog.text


# -----------------------------
# Provider error classification
# -----------------------------

def status_error(sdk, cls_name: str, status: int):
    exc = getattr(sdk, cls_name).__new__(getattr(sdk, cls_name))
    exc.status_code = status
    return exc


def connection_error(sdk, cls_name: str = "APIConnectionError"):
    return getattr(sdk, cls_name).__new__(getattr(sdk, cls_name))


@pytest.mark.parametrize(
    "provider_cls,sdk",
    [(CerebrasLLM, cerebras_sdk), (GroqLLM, groq_sdk)],
)
@pytest.mark.parametrize(
    "make_exc,transient",
    [
        (lambda sdk: status_error(sdk, "RateLimitError", 429), True),
        (lambda sdk: status_error(sdk, "InternalServerError", 503), True),
        (lambda sdk: status_error(sdk, "APIStatusError", 408), True),
        (lambda sdk: connection_error(sdk), True),
        (lambda sdk: connection_error(sdk, "APITimeoutError"), True),
        (lambda sdk: status_error(sdk, "AuthenticationError", 401), False),
        (lambda sdk: status_error(sdk, "BadRequestError", 400), False),
        (lambda sdk: status_error(sdk, "NotFoundError", 404), False),
        (lambda sdk: ValueError("not an SDK error"), False),
    ],
)
def test_provider_classifies_transient_errors(provider_cls, sdk, make_exc, transient) -> None:
    llm = provider_cls.__new__(provider_cls)

    assert llm._is_transient(make_exc(sdk)) is transient


@pytest.mark.parametrize(
    "provider_cls,client_path",
    [(CerebrasLLM, "app.llm.cerebras.Cerebras"), (GroqLLM, "app.llm.groq.Groq")],
)
def test_client_gets_timeout_and_sdk_retries_disabled(monkeypatch, provider_cls, client_path) -> None:
    client_cls = Mock()
    monkeypatch.setattr(client_path, client_cls)

    provider_cls(api_key="k", model="m", timeout_seconds=12.5)

    kwargs = client_cls.call_args.kwargs
    assert kwargs["timeout"] == 12.5
    assert kwargs["max_retries"] == 0
    assert kwargs["api_key"] == "k"


@pytest.mark.parametrize(
    "provider_cls,client_path",
    [(CerebrasLLM, "app.llm.cerebras.Cerebras"), (GroqLLM, "app.llm.groq.Groq")],
)
def test_client_init_failure_is_wrapped(monkeypatch, provider_cls, client_path) -> None:
    monkeypatch.setattr(client_path, Mock(side_effect=RuntimeError("boom")))

    with pytest.raises(LLMError):
        provider_cls(api_key="k", model="m")


def test_provider_sends_prompt_as_user_message(monkeypatch) -> None:
    client = Mock()
    client.chat.completions.create.return_value.choices = [
        Mock(message=Mock(content="answer"))
    ]
    client.chat.completions.create.return_value.usage = Mock(
        prompt_tokens=12, completion_tokens=4
    )
    monkeypatch.setattr("app.llm.groq.Groq", Mock(return_value=client))

    llm = GroqLLM(api_key="k", model="some-model", temperature=0.0, max_tokens=50)

    assert llm.generate("hello") == "answer"
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "some-model"
    assert kwargs["messages"] == [{"role": "user", "content": "hello"}]
    assert kwargs["max_completion_tokens"] == 50
