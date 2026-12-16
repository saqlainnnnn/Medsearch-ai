import pytest
from prometheus_client.parser import text_string_to_metric_families

from app.llm.base import BaseLLM, LLMResponse
from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.observability.llm import ObservedLLM
from app.observability.metrics import Metrics
from tests.observability.fakes import RecordingTracer


class StubLLM(BaseLLM):
    def __init__(self, response: LLMResponse | None = None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error

    @property
    def model(self) -> str:
        return "stub-model"

    def complete(self, prompt: str) -> LLMResponse:
        if self._error:
            raise self._error
        return self._response


def counter(metrics: Metrics, name: str, **labels: str) -> float:
    for family in text_string_to_metric_families(metrics.render().decode()):
        for s in family.samples:
            if s.name == name and all(s.labels.get(k) == v for k, v in labels.items()):
                return s.value
    return 0.0


def response(cached: bool = False) -> LLMResponse:
    return LLMResponse(text="Answer [1].", model="stub-model", prompt_tokens=120, completion_tokens=8, latency_ms=33.3, cached=cached)


def test_completion_is_a_generation_span_with_usage(recording_tracer: RecordingTracer) -> None:
    tracer, metrics = recording_tracer, Metrics()
    llm = ObservedLLM(StubLLM(response()), metrics=metrics, name="sut")

    with tracer.trace("query") as root:
        assert llm.generate("the prompt") == "Answer [1]."

    gen = root.find("sut")
    assert gen.kind == "generation" and gen.input == "the prompt"
    assert gen.updates[0]["usage"] == {"input": 120, "output": 8}
    assert gen.updates[0]["model"] == "stub-model"
    assert gen.output == "Answer [1]."
    assert counter(metrics, "medsearch_llm_tokens_total", kind="prompt") == 120
    assert counter(metrics, "medsearch_llm_requests_total", outcome="ok", cached="false") == 1


def test_cached_responses_are_counted_but_not_as_tokens() -> None:
    metrics = Metrics()
    ObservedLLM(StubLLM(response(cached=True)), metrics=metrics).complete("p")

    assert counter(metrics, "medsearch_llm_requests_total", outcome="ok", cached="true") == 1
    assert counter(metrics, "medsearch_llm_tokens_total") == 0


@pytest.mark.parametrize(
    ("error", "outcome"),
    [(LLMQuotaExceededError("daily cap", retry_after_seconds=3600), "quota"), (LLMError("down"), "error")],
)
def test_failures_are_counted_marked_and_reraised(
    error: Exception, outcome: str, recording_tracer: RecordingTracer
) -> None:
    tracer, metrics = recording_tracer, Metrics()
    llm = ObservedLLM(StubLLM(error=error), metrics=metrics)

    with pytest.raises(type(error)):
        with tracer.trace("query") as root:
            llm.complete("p")

    assert counter(metrics, "medsearch_llm_requests_total", outcome=outcome) == 1
    assert root.find("llm.completion").error is not None


def test_works_without_metrics_or_trace() -> None:
    assert ObservedLLM(StubLLM(response())).model == "stub-model"
    assert ObservedLLM(StubLLM(response())).complete("p").completion_tokens == 8
