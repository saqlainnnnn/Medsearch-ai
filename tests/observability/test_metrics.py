from prometheus_client.parser import text_string_to_metric_families

from app.observability.metrics import Metrics
from app.schemas.index import ChunkerConfig, IndexManifest


def samples(metrics: Metrics) -> dict[tuple[str, tuple], float]:
    out = {}
    for family in text_string_to_metric_families(metrics.render().decode()):
        for s in family.samples:
            out[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return out


def test_requests_and_stages_are_recorded() -> None:
    m = Metrics()

    m.observe_request("POST", "/query", 200, 1.5)
    m.observe_request("POST", "/query", 200, 0.5)
    m.observe_stage("rerank", 250.0)

    s = samples(m)
    assert s[("medsearch_http_requests_total", (("method", "POST"), ("route", "/query"), ("status", "200")))] == 2
    assert s[("medsearch_http_request_duration_seconds_sum", (("method", "POST"), ("route", "/query")))] == 2.0
    assert s[("medsearch_stage_duration_seconds_sum", (("stage", "rerank"),))] == 0.25


def test_llm_tokens_skip_cached_responses() -> None:
    m = Metrics()

    m.observe_llm("gpt", "ok", prompt_tokens=100, completion_tokens=20)
    m.observe_llm("gpt", "ok", cached=True, prompt_tokens=100, completion_tokens=20)
    m.observe_llm("gpt", "quota")

    s = samples(m)
    assert s[("medsearch_llm_tokens_total", (("kind", "prompt"), ("model", "gpt")))] == 100
    assert s[("medsearch_llm_tokens_total", (("kind", "completion"), ("model", "gpt")))] == 20
    assert s[("medsearch_llm_requests_total", (("cached", "true"), ("model", "gpt"), ("outcome", "ok")))] == 1
    assert s[("medsearch_llm_requests_total", (("cached", "false"), ("model", "gpt"), ("outcome", "quota")))] == 1


def test_index_gauges_replace_previous_index() -> None:
    m = Metrics()
    manifest = IndexManifest(
        version="v1",
        embedding_model="bge",
        embedding_dimension=384,
        chunker=ChunkerConfig(name="SectionAwareChunker", chunk_size=256, chunk_overlap=32),
        chunk_count=401,
    )

    m.set_index(manifest)
    m.set_index(manifest.model_copy(update={"version": "v2"}))

    s = samples(m)
    info = {k: v for k, v in s.items() if k[0] == "medsearch_index_info"}
    assert list(info) == [("medsearch_index_info", (("chunker", "SectionAwareChunker"), ("embedding_model", "bge"), ("version", "v2")))]
    assert s[("medsearch_index_chunks", ())] == 401


def test_instances_are_isolated() -> None:
    a, b = Metrics(), Metrics()
    a.observe_answer(True)

    assert samples(a)[("medsearch_answers_total", (("grounded", "true"),))] == 1
    assert ("medsearch_answers_total", (("grounded", "true"),)) not in samples(b)
