"""Lecture 6 monitoring: production scorers, the view SQL and the HTTP metrics middleware."""

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mlflow.entities import SpanType
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from recipe_curator.app_permissions import grant_app_telemetry_access
from recipe_curator.evaluation import (
    PRODUCTION_SCORERS,
    durations_from_tools,
    final_answer,
    make_production_judges,
    word_count_check,
)
from recipe_curator.http_metrics import METRIC_NAME, HttpMetricsMiddleware, create_duration_histogram
from recipe_curator.monitoring import VIEW_NAME, monitoring_view_sql


def response(answer: str, tool_output: str = "") -> dict[str, Any]:
    """Build a ResponsesAgentResponse as the App's root span records it: tool call, tool output, answer."""
    return {
        "output": [
            {"type": "function_call", "name": "search_recipes", "arguments": "{}", "call_id": "c1"},
            {"type": "function_call_output", "call_id": "c1", "output": tool_output},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": answer}]},
        ]
    }


class FakeTrace:
    """Just enough of mlflow.entities.Trace: the root outputs and the TOOL spans."""

    def __init__(self, answer: str, *tool_outputs: str) -> None:
        self.data = SimpleNamespace(response=response(answer, " ".join(tool_outputs)))
        self._tools = [SimpleNamespace(name="tool", outputs=o) for o in tool_outputs]

    def search_spans(self, span_type: SpanType | None = None) -> list[SimpleNamespace]:
        """Return the TOOL spans."""
        return self._tools if span_type == SpanType.TOOL else []


def test_final_answer_ignores_tool_items() -> None:
    """Word counts must not include the tool JSON that sits in the same output list."""
    outputs = response("Try the apple pie.", tool_output="word " * 500)
    assert final_answer(outputs) == "Try the apple pie."
    assert final_answer({"output": [{"type": "function_call", "name": "x"}]}) == ""
    assert final_answer("plain text") == "plain text"


@pytest.mark.parametrize(("words", "passed"), [(0, False), (4, False), (5, True), (300, True), (301, False)])
def test_word_count_check_bounds(words: int, passed: bool) -> None:
    """An empty answer and a wall of text both fail."""
    assert word_count_check(outputs=response("w " * words)).value is passed


def test_durations_from_tools_catches_prep_plus_cook() -> None:
    """65 min is prep + cook added by the model; the tool said 135."""
    tool = '[{"recipe_name": "Pear Tart", "prep_minutes": 15, "cook_minutes": 50, "total_minutes": 135}]'
    wrong = FakeTrace("It takes 65 minutes in total.", tool)
    right = FakeTrace("It takes 2 hours 15 minutes in total (15 min prep).", tool)
    assert durations_from_tools(trace=wrong).value is False
    assert durations_from_tools(trace=right).value is True


def test_durations_from_tools_reads_text_times_and_skips_answers_without_time() -> None:
    """search_recipes gives "1 hrs 15 mins"; an answer without a time is not assessed."""
    tool = '[{"recipe_name": "Apple Pie", "total_time": "1 hrs 15 mins"}]'
    assert durations_from_tools(trace=FakeTrace("About 75 minutes.", tool)).value is True
    assert durations_from_tools(trace=FakeTrace("About an hour.", tool)) is None
    assert durations_from_tools(trace=FakeTrace("It takes 1 hour.")).value is False  # no tool ran


def test_production_judges_match_view_columns() -> None:
    """The view has one column per scorer that 11_monitor_traces.py writes."""
    names = {word_count_check.name, durations_from_tools.name} | {j.name for j in make_production_judges("x:/y")}
    assert names == set(PRODUCTION_SCORERS)
    sql = monitoring_view_sql("llmops_dev", "katy_chen", "llmops", "recipe-agent-katy-chen-dev")
    assert f"`llmops_dev`.`katy_chen`.`{VIEW_NAME}`" in sql
    assert "`llmops_dev`.`katy_chen`.`llmops_otel_spans`" in sql
    assert "= 'recipe-agent-katy-chen-dev'" in sql
    for name in PRODUCTION_SCORERS:
        assert f"AS {name}" in sql and f"f.{name}" in sql


def test_monitoring_view_rejects_odd_app_names() -> None:
    """The App name is inlined in SQL, so only plain names are accepted."""
    with pytest.raises(ValueError):
        monitoring_view_sql("c", "s", "llmops", "x' OR '1'='1")


def recorded_points(reader: InMemoryMetricReader) -> list[Any]:
    """Return the histogram data points of the request-duration metric."""
    data = reader.get_metrics_data()
    return [
        point
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == METRIC_NAME
        for point in metric.data.data_points
    ]


def test_http_metrics_record_route_method_and_status() -> None:
    """Each request is recorded with its route template and status, including handler failures as 500."""
    reader = InMemoryMetricReader()
    duration = create_duration_histogram(MeterProvider(metric_readers=[reader]).get_meter("test"))
    app = FastAPI()

    @app.get("/items/{item_id}")
    async def item(item_id: int) -> dict:
        return {"id": item_id}

    @app.post("/responses")
    async def boom() -> dict:
        raise RuntimeError("agent failed")

    app.add_middleware(HttpMetricsMiddleware, duration=duration)
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/items/1").status_code == 200
    assert client.get("/items/2").status_code == 200
    assert client.post("/responses").status_code == 500
    assert client.get("/nope").status_code == 404

    counts = {
        (
            p.attributes["http.route"],
            p.attributes["http.request.method"],
            p.attributes["http.response.status_code"],
        ): p.count
        for p in recorded_points(reader)
    }
    assert counts == {
        ("/items/{item_id}", "GET", 200): 2,
        ("/responses", "POST", 500): 1,
        ("unmatched", "GET", 404): 1,
    }


def test_grant_app_telemetry_access_skips_missing_tables() -> None:
    """Existing app_otel_* tables get SELECT, MODIFY; a missing one is skipped."""
    calls: list[tuple] = []
    w = SimpleNamespace(
        tables=SimpleNamespace(list=lambda **_: [SimpleNamespace(name="app_otel_logs")]),
        api_client=SimpleNamespace(do=lambda *args, **kwargs: calls.append((args, kwargs)) or {}),
    )
    assert grant_app_telemetry_access(w, "cat", "sch", "app-spn") == ["app_otel_logs"]
    assert calls == [
        (
            ("PATCH", "/api/2.1/unity-catalog/permissions/table/cat.sch.app_otel_logs"),
            {"body": {"changes": [{"principal": "app-spn", "add": ["SELECT", "MODIFY"]}]}},
        )
    ]
