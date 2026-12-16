"""Tests for the deterministic scorers and the eval cases (no Databricks needed)."""

import pytest
from mlflow.entities import SpanType

from recipe_curator.eval_cases import EVAL_CASES
from recipe_curator.evaluation import (
    mentions_a_duration,
    output_text,
    parse_durations,
    required_tools_called,
    total_time_correct,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It takes 2 hrs 15 mins in total.", [135]),
        ("About 2 hours and 15 minutes.", [135]),
        ("135 minutes (2 h 15 min)", [135, 135]),
        ("15 mins, 50 mins", [15, 50]),
        ("15 minutes of prep and 50 minutes in the oven", [15, 50]),
        ("1.5 hours", [90]),
        ("a quick 30-minute dinner", [30]),
        ("Rated 4.8 and serves 4.", []),
    ],
)
def test_parse_durations(text: str, expected: list[int]) -> None:
    """Durations are summed within one phrase and kept apart across phrases."""
    assert parse_durations(text) == expected


def test_total_time_correct_catches_prep_plus_cook() -> None:
    """Prep + cook (65 min) is not the total (135 min); the superficial check misses this."""
    wrong = "The tart takes about 65 minutes: 15 minutes of prep and 50 minutes in the oven."
    right = "It takes 2 hours 15 minutes in total (15 min prep, 50 min baking, 1 hr 10 min cooling)."
    expectations = {"expected_total_minutes": 135}

    assert total_time_correct(outputs=wrong, expectations=expectations).value is False
    assert total_time_correct(outputs=right, expectations=expectations).value is True
    assert mentions_a_duration(outputs=wrong) is True


def test_total_time_correct_limit() -> None:
    """With max_total_minutes, every stated duration must be within the limit."""
    expectations = {"max_total_minutes": 30}
    assert total_time_correct(outputs="Wings (20 mins), soup (30 mins)", expectations=expectations).value is True
    assert total_time_correct(outputs="Wings (20 mins), stew (1 hrs)", expectations=expectations).value is False
    assert total_time_correct(outputs="Try the wings!", expectations=expectations).value is False


def test_total_time_correct_skips_cases_without_time() -> None:
    """A case without a time expectation gets no assessment rather than a pass."""
    assert total_time_correct(outputs="anything", expectations={"expected_behavior": "x"}) is None


class _Span:
    def __init__(self, name: str) -> None:
        self.name = name


class _Trace:
    def __init__(self, *names: str) -> None:
        self._spans = [_Span(n) for n in names]

    def search_spans(self, span_type: SpanType | None = None) -> list[_Span]:
        return self._spans


def test_required_tools_called_matches_mcp_prefix() -> None:
    """MCP tool spans carry a catalog__schema__ prefix."""
    expectations = {"required_tools": ["get_recipe_cooking_time"]}
    called = _Trace("llmops_dev__katy_chen__get_recipe_cooking_time")
    assert required_tools_called(trace=called, expectations=expectations).value is True
    assert required_tools_called(trace=_Trace("search_recipes"), expectations=expectations).value is False


def test_output_text_reads_responses_items() -> None:
    """A Responses output item's text is found inside its content list."""
    item = {"type": "message", "content": [{"type": "output_text", "text": "Hello"}]}
    assert output_text(item) == "Hello"


def test_eval_cases_are_well_formed() -> None:
    """Every case has a unique id and the categories the assignment asks for are present."""
    ids = [case["tags"]["case_id"] for case in EVAL_CASES]
    assert len(ids) == len(set(ids))
    categories = {case["tags"]["category"] for case in EVAL_CASES}
    assert {"follow_up", "missing_evidence", "known_failure"} <= categories
    for case in EVAL_CASES:
        assert case["inputs"]["input"][-1]["role"] == "user"
        assert "expected_behavior" in case["expectations"]
        assert "known_failure" not in case["expectations"], "the judge must not see the expected grade"
