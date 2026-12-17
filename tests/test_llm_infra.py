"""
Tests for the LLM plumbing added for evaluation: disk cache, rate
limiter, quota detection, factory overrides.
"""

from unittest.mock import Mock

import pytest

from app.config.settings import Settings
from app.llm.base import LLMResponse
from app.llm.cache import CachedLLM
from app.llm.chat import ProviderCompletion, RetryingChatLLM
from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.llm.factory import create_llm
from app.llm.rate_limit import SlidingWindowRateLimiter, estimate_tokens
from tests.evaluation.fakes import ScriptedLLM


# -----------------------------
# CachedLLM
# -----------------------------


def test_cache_miss_then_hit(tmp_path) -> None:
    inner = ScriptedLLM(lambda p: f"echo {p}")
    llm = CachedLLM(inner, tmp_path)

    first = llm.complete("a")
    second = llm.complete("a")

    assert first.text == second.text == "echo a"
    assert first.cached is False
    assert second.cached is True
    assert inner.prompts == ["a"]
    assert (llm.hits, llm.misses) == (1, 1)


def test_cache_persists_across_instances(tmp_path) -> None:
    CachedLLM(ScriptedLLM(lambda p: "x"), tmp_path).complete("a")
    inner = ScriptedLLM(lambda p: "y")

    assert CachedLLM(inner, tmp_path).complete("a").text == "x"
    assert inner.prompts == []


def test_cache_key_depends_on_prompt_model_and_namespace(tmp_path) -> None:
    llm = CachedLLM(ScriptedLLM(lambda p: "x", model="m1"), tmp_path)
    other_model = CachedLLM(ScriptedLLM(lambda p: "x", model="m2"), tmp_path)

    assert llm.key("a") != llm.key("b")
    assert llm.key("a") != other_model.key("a")
    assert llm.key("a") != llm.with_namespace("sample-2").key("a")
    assert llm.key("a") == CachedLLM(ScriptedLLM(lambda p: "z", model="m1"), tmp_path).key("a")


def test_cache_key_depends_on_sampling_params(tmp_path) -> None:
    def chat(temperature: float) -> RetryingChatLLM:
        llm = Mock(spec=RetryingChatLLM)
        llm.model = "m"
        llm.temperature = temperature
        llm.max_tokens = 10
        llm.extra_params = {}
        return llm

    assert CachedLLM(chat(0.0), tmp_path).key("a") != CachedLLM(chat(0.7), tmp_path).key("a")


def test_corrupt_cache_entry_is_ignored(tmp_path) -> None:
    llm = CachedLLM(ScriptedLLM(lambda p: "fresh"), tmp_path)
    path = tmp_path / llm.key("a")[:2] / f"{llm.key('a')}.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")

    response = llm.complete("a")

    assert response.text == "fresh"
    assert response.cached is False
    # The bad entry is overwritten with a good one.
    assert llm.complete("a").cached is True


def test_failed_call_is_not_cached(tmp_path) -> None:
    def boom(prompt: str) -> str:
        raise LLMError("down")

    with pytest.raises(LLMError):
        CachedLLM(ScriptedLLM(boom), tmp_path).complete("a")

    assert list(tmp_path.rglob("*.json")) == []


# -----------------------------
# SlidingWindowRateLimiter
# -----------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_limiter(clock: FakeClock, **kwargs) -> SlidingWindowRateLimiter:
    return SlidingWindowRateLimiter(clock=clock, sleep=clock.sleep, **kwargs)


def test_requests_per_minute_blocks_until_window_frees() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, requests_per_minute=2)

    limiter.acquire(1)
    clock.now = 10.0
    limiter.acquire(1)
    clock.now = 20.0
    limiter.acquire(1)

    # Third request waits until the first leaves the 60 s window.
    assert clock.sleeps == [pytest.approx(40.0)]
    assert clock.now == pytest.approx(60.0)


def test_tokens_per_minute_blocks_until_enough_tokens_expire() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, tokens_per_minute=100)

    limiter.acquire(60)
    clock.now = 5.0
    limiter.acquire(30)
    clock.now = 10.0
    limiter.acquire(50)  # needs the first 60 to expire

    assert clock.now == pytest.approx(60.0)


def test_oversized_request_goes_through_on_empty_window() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, tokens_per_minute=100)

    limiter.acquire(500)

    assert clock.sleeps == []


def test_settle_corrects_reserved_tokens() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, tokens_per_minute=100)

    reservation = limiter.acquire(90)
    limiter.settle(reservation, 20)
    limiter.acquire(70)

    assert clock.sleeps == []


def test_no_limits_never_waits() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock)

    for _ in range(100):
        limiter.acquire(10_000)

    assert clock.sleeps == []


def test_estimate_tokens() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("x" * 400) == 100


# -----------------------------
# RetryingChatLLM: quota and rate limiting
# -----------------------------


class HTTPError(Exception):
    def __init__(self, status: int, retry_after: str | None = None) -> None:
        self.status_code = status
        headers = {} if retry_after is None else {"retry-after": retry_after}
        self.response = Mock(headers=headers)


class ScriptedChat(RetryingChatLLM):
    provider_name = "fake"

    def __init__(self, outcomes: list, **kwargs) -> None:
        super().__init__(
            model="m",
            temperature=0.0,
            max_tokens=100,
            max_retries=3,
            backoff_initial_seconds=0.0,
            backoff_max_seconds=0.0,
            **kwargs,
        )
        self._outcomes = list(outcomes)
        self.calls = 0

    def _complete(self, prompt: str) -> ProviderCompletion:
        self.calls += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def _is_transient(self, exc: BaseException) -> bool:
        return isinstance(exc, HTTPError) and exc.status_code in (429, 503)


def test_long_retry_after_is_a_quota_and_not_retried() -> None:
    llm = ScriptedChat([HTTPError(429, retry_after="3600")])

    with pytest.raises(LLMQuotaExceededError) as info:
        llm.complete("p")

    assert llm.calls == 1
    assert info.value.retry_after_seconds == 3600
    assert isinstance(info.value, LLMError)


def test_short_retry_after_is_retried(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr("tenacity.nap.time.sleep", sleeps.append)
    llm = ScriptedChat(
        [HTTPError(429, retry_after="2"), ProviderCompletion(content="ok")]
    )

    assert llm.complete("p").text == "ok"
    assert sleeps == [pytest.approx(2.0)]


def test_response_carries_usage() -> None:
    llm = ScriptedChat(
        [ProviderCompletion(content="ok", prompt_tokens=11, completion_tokens=4)]
    )

    response = llm.complete("p")

    assert isinstance(response, LLMResponse)
    assert (response.prompt_tokens, response.completion_tokens) == (11, 4)
    assert response.model == "m"
    assert response.latency_ms >= 0


def test_rate_limiter_reserves_then_settles_actual_usage() -> None:
    limiter = Mock()
    reservation = [0.0, 0]
    limiter.acquire.return_value = reservation
    llm = ScriptedChat(
        [ProviderCompletion(content="ok", prompt_tokens=11, completion_tokens=4)],
        rate_limiter=limiter,
    )

    llm.complete("x" * 40)

    limiter.acquire.assert_called_once_with(10 + 100, output_tokens=100)
    limiter.settle.assert_called_once_with(reservation, 15, 4)


# -----------------------------
# Factory overrides
# -----------------------------


def test_factory_overrides_role_parameters(monkeypatch) -> None:
    monkeypatch.setattr("app.llm.groq.Groq", Mock())
    config = Settings(
        _env_file=None,
        llm_provider="groq",
        groq_api_key="gk",
        cerebras_api_key=None,
        llm_model="default",
        llm_temperature=0.3,
    )
    limiter = SlidingWindowRateLimiter(requests_per_minute=5)

    llm = create_llm(
        config,
        model="judge",
        temperature=0.0,
        max_tokens=777,
        extra_params={"response_format": {"type": "json_object"}},
        rate_limiter=limiter,
    )

    assert llm.model == "judge"
    assert llm.temperature == 0.0
    assert llm.max_tokens == 777
    assert llm.extra_params == {"response_format": {"type": "json_object"}}
    assert llm._rate_limiter is limiter


def test_output_token_budget_is_tracked_separately() -> None:
    clock = FakeClock()
    limiter = make_limiter(clock, tokens_per_minute=100_000, output_tokens_per_minute=1000)

    first = limiter.acquire(2000, output_tokens=900)
    limiter.settle(first, 1500, 600)
    limiter.acquire(2000, output_tokens=300)  # 600 + 300 fits
    assert clock.sleeps == []

    limiter.acquire(2000, output_tokens=900)  # needs the window to clear
    assert clock.now == pytest.approx(60.0)


def test_request_too_large_is_not_retried() -> None:
    exc = HTTPError(429)
    exc.args = ("Error code: 429 - Request too large for model on output tokens per minute",)
    llm = ScriptedChat([exc, ProviderCompletion(content="never")])

    with pytest.raises(LLMError) as info:
        llm.complete("p")

    assert llm.calls == 1
    assert not isinstance(info.value, LLMQuotaExceededError)


def test_rate_limiter_reserves_output_budget(tmp_path) -> None:
    limiter = Mock()
    limiter.acquire.return_value = [0.0, 0, 0]
    llm = ScriptedChat(
        [ProviderCompletion(content="ok", prompt_tokens=11, completion_tokens=4)],
        rate_limiter=limiter,
    )

    llm.complete("x" * 40)

    assert limiter.acquire.call_args.kwargs == {"output_tokens": 100}
    assert limiter.settle.call_args.args[1:] == (15, 4)
