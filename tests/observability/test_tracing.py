import json
import uuid
from unittest.mock import Mock

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from app.config.settings import Settings
from app.core.timing import add_stage_listener, remove_stage_listener, timed
from app.observability.tracing import (
    LangfuseTracer,
    NoopTracer,
    build_tracer,
    get_tracer,
    set_tracer,
)
from tests.observability.fakes import RecordingTracer


@pytest.fixture
def langfuse():
    """
    A real LangfuseTracer exporting to memory: exercises the SDK calls
    without network. A unique public key per test, because the SDK
    shares resources between clients with the same key.
    """
    exporter = InMemorySpanExporter()
    tracers = []

    def make(**kwargs) -> LangfuseTracer:
        tracer = LangfuseTracer(
            public_key=f"pk-lf-{uuid.uuid4().hex}",
            secret_key="sk-lf-test",
            host="http://127.0.0.1:9",
            span_exporter=exporter,
            tracer_provider=TracerProvider(),
            **kwargs,
        )
        tracers.append(tracer)
        return tracer

    yield make, exporter
    for tracer in tracers:
        tracer._client.shutdown()


def spans_by_name(exporter: InMemorySpanExporter) -> dict:
    return {s.name: s for s in exporter.get_finished_spans()}


def test_noop_tracer_yields_inert_handles() -> None:
    tracer = NoopTracer()

    with tracer.trace("q", input="x", tags=["a"]) as root:
        with tracer.span("s") as span:
            span.update(output="y", usage={"input": 1})
        root.score("m", 1.0)

    assert root.trace_id is None
    assert tracer.enabled is False


def test_langfuse_trace_nests_spans_with_tags_and_usage(langfuse) -> None:
    make, exporter = langfuse
    tracer = make()

    with tracer.trace("query", input={"question": "q"}, tags=["eval", "run:1"], metadata={"example_id": "e1"}) as root:
        with tracer.span("search", kind="retriever"):
            pass
        with tracer.span("llm.completion", kind="generation", input="prompt") as gen:
            gen.update(output="answer", model="m", usage={"input": 30, "output": 5})
        root.update(output={"answer": "answer"})
    tracer.flush()

    spans = spans_by_name(exporter)
    root_span, search, gen_span = spans["query"], spans["search"], spans["llm.completion"]
    assert search.parent.span_id == root_span.context.span_id
    assert gen_span.parent.span_id == root_span.context.span_id
    assert {s.context.trace_id for s in spans.values()} == {root_span.context.trace_id}
    assert tuple(root_span.attributes["langfuse.trace.tags"]) == ("eval", "run:1")
    assert root_span.attributes["langfuse.trace.name"] == "query"
    assert json.loads(root_span.attributes["langfuse.trace.metadata.example_id"]) == "e1"
    assert search.attributes["langfuse.observation.type"] == "retriever"
    assert gen_span.attributes["langfuse.observation.model.name"] == "m"
    assert json.loads(gen_span.attributes["langfuse.observation.usage_details"]) == {"input": 30, "output": 5}


def test_langfuse_redacts_pii_before_export(langfuse) -> None:
    make, exporter = langfuse
    tracer = make()

    with tracer.trace("query", input={"question": "I am pat@example.com, MRN: 448812"}) as root:
        root.update(output="reply to pat@example.com")
    tracer.flush()

    attrs = spans_by_name(exporter)["query"].attributes
    assert "pat@example.com" not in attrs["langfuse.observation.input"]
    assert "448812" not in attrs["langfuse.observation.input"]
    assert "[EMAIL]" in attrs["langfuse.observation.output"]


def test_langfuse_without_content_capture_sends_no_text(langfuse) -> None:
    make, exporter = langfuse
    tracer = make(capture_content=False)

    with tracer.trace("query", input={"question": "secret"}) as root:
        with tracer.span("llm", kind="generation", input="prompt") as gen:
            gen.update(output="answer", usage={"input": 3, "output": 1})
        root.update(output="answer", metadata={"grounded": True})
    tracer.flush()

    for span in exporter.get_finished_spans():
        assert "langfuse.observation.input" not in span.attributes
        assert "langfuse.observation.output" not in span.attributes
    assert "langfuse.observation.usage_details" in spans_by_name(exporter)["llm"].attributes


def test_langfuse_marks_failed_spans_and_reraises(langfuse) -> None:
    make, exporter = langfuse
    tracer = make()

    with pytest.raises(RuntimeError):
        with tracer.trace("query"):
            with tracer.span("generate"):
                raise RuntimeError("provider down")
    tracer.flush()

    spans = spans_by_name(exporter)
    assert spans["generate"].attributes["langfuse.observation.level"] == "ERROR"
    assert "provider down" in spans["query"].attributes["langfuse.observation.status_message"]


def test_spans_outside_a_trace_are_not_exported(langfuse) -> None:
    make, exporter = langfuse
    tracer = make()

    with tracer.span("bm25") as span:
        span.update(output="x")
    tracer.flush()

    assert exporter.get_finished_spans() == ()


def test_scores_go_to_the_trace_and_failures_are_swallowed() -> None:
    observation = Mock()
    client = Mock()
    client.start_as_current_observation.return_value.__enter__ = Mock(return_value=observation)
    client.start_as_current_observation.return_value.__exit__ = Mock(return_value=False)
    tracer = LangfuseTracer(client=client)

    with tracer.trace("eval.generation") as root:
        root.score("faithfulness", 1)
        observation.score_trace.side_effect = RuntimeError("network")
        root.score("relevance", 0.5)  # must not raise

    first = observation.score_trace.call_args_list[0].kwargs
    assert first == {"name": "faithfulness", "value": 1.0, "comment": None}


def test_build_tracer_is_noop_without_both_keys() -> None:
    assert isinstance(build_tracer(Settings(_env_file=None)), NoopTracer)
    only_public = Settings(_env_file=None, langfuse_public_key=SecretStr("pk"))
    assert isinstance(build_tracer(only_public), NoopTracer)


def test_build_tracer_degrades_when_client_setup_fails(monkeypatch) -> None:
    def boom(**_):
        raise RuntimeError("bad config")

    monkeypatch.setattr("langfuse.Langfuse", boom)
    config = Settings(_env_file=None, langfuse_public_key=SecretStr("pk"), langfuse_secret_key=SecretStr("sk"))

    assert isinstance(build_tracer(config), NoopTracer)


def test_timed_stages_become_spans_and_feed_listeners() -> None:
    tracer = RecordingTracer()
    previous = set_tracer(tracer)
    seen: list[tuple[str, float]] = []
    listener = lambda stage, ms: seen.append((stage, ms))  # noqa: E731
    add_stage_listener(listener)
    try:
        with tracer.trace("query") as root:
            with timed("bm25"):
                pass
        with timed("dense"):  # outside a trace: listener only
            pass
    finally:
        remove_stage_listener(listener)
        set_tracer(previous)

    assert [c.name for c in root.children] == ["bm25"]
    assert [stage for stage, _ in seen] == ["bm25", "dense"]
    assert get_tracer() is previous


def test_a_failing_stage_listener_does_not_break_the_stage() -> None:
    def broken(stage: str, ms: float) -> None:
        raise ValueError("bad listener")

    add_stage_listener(broken)
    try:
        with timed("rrf"):
            result = 42
    finally:
        remove_stage_listener(broken)

    assert result == 42
