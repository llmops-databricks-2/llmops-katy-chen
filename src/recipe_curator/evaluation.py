"""Scorers for evaluating the recipe agent with `mlflow.genai.evaluate`.

| Scorer | Kind | Reads | Passes when |
|---|---|---|---|
| `total_time_correct` | deterministic | outputs, expectations | the answer states the expected total time (or stays under a limit) |
| `required_tools_called` | deterministic | trace, expectations | every required tool ran (span names in the trace) |
| `mentions_a_duration` | superficial baseline | outputs | the answer mentions any duration at all |
| `recipe_answer_judge` | LLM judge | inputs, outputs, expectations | the answer does what the case expects and agrees with the table |

`mentions_a_duration` is deliberately weak. It is the check one writes first ("did it answer the time
question?") and it is kept next to the others to show which wrong answers it lets through.
Case-specific scorers return None for a case without the expectation they need; MLflow records
nothing for that case instead of a pass.

Production traces have no expectations, so lecture 6 monitors them with a second set:

| Scorer | Tier | Reads | Passes when |
|---|---|---|---|
| `word_count_check` | 1 · code, every trace | outputs | the answer has between 5 and 300 words |
| `durations_from_tools` | 1 · code, every trace | trace | every time the answer states came out of a tool, not the model's arithmetic |
| `answers_the_question` | 2 · LLM guideline, sample | inputs, outputs | the answer addresses what the user asked |
| `names_specific_recipes` | 2 · LLM guideline, sample | inputs, outputs | a recommendation names recipes, or says plainly that none matched |

`word_count_check` doubles as the "already evaluated" marker: `11_monitor_traces.py` selects traces
without it.
"""

import re
from typing import Any

from mlflow.entities import Feedback, SpanType, Trace
from mlflow.genai import scorer
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Guidelines

# Unit -> (minutes, rank). Rank orders units so "2 hrs 15 mins" joins into one duration
# but "15 mins, 50 mins" stays two.
_UNITS = {
    "day": (1440, 3),
    "hour": (60, 2),
    "hr": (60, 2),
    "h": (60, 2),
    "minute": (1, 1),
    "min": (1, 1),
}
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)\s*-?\s*(days?|hours?|hrs?|h|minutes?|mins?)\b", re.IGNORECASE)
_JOINER = re.compile(r"^[\s,]*(?:and)?\s*$", re.IGNORECASE)


def parse_durations(text: str) -> list[int]:
    """Return every duration in text, in minutes, in order of appearance.

    "2 hrs 15 mins", "2 hours and 15 minutes" and "135 minutes" all give 135. Parts are joined only
    when the unit gets smaller, so "15 mins, 50 mins" gives [15, 50], not 65.
    """
    durations: list[int] = []
    current: float | None = None
    current_rank = 0
    last_end = 0
    for match in _DURATION_PART.finditer(text):
        unit = match.group(2).lower()
        unit = unit[:-1] if unit.endswith("s") else unit
        minutes_per_unit, rank = _UNITS[unit]
        minutes = float(match.group(1)) * minutes_per_unit
        joins = current is not None and rank < current_rank and _JOINER.match(text[last_end : match.start()])
        if joins:
            current += minutes
        else:
            if current is not None:
                durations.append(round(current))
            current = minutes
        current_rank = rank
        last_end = match.end()
    if current is not None:
        durations.append(round(current))
    return durations


def output_text(outputs: Any) -> str:  # noqa: ANN401 - predict_fn may return a string, dict or list
    """Text of an agent output: a string, a Responses output item, or a list of them."""
    if isinstance(outputs, str):
        return outputs
    if isinstance(outputs, list):
        return "\n".join(output_text(item) for item in outputs)
    if isinstance(outputs, dict):
        if "text" in outputs:
            return str(outputs["text"])
        if "content" in outputs:
            return output_text(outputs["content"])
        if "output" in outputs:
            return output_text(outputs["output"])
    return str(outputs or "")


@scorer
def total_time_correct(outputs: Any, expectations: dict[str, Any]) -> Feedback | None:  # noqa: ANN401
    """Check the time in the answer against the table.

    With `expected_total_minutes` the answer must state that total (another duration such as the prep
    time may appear too). With `max_total_minutes` every duration in the answer must be within it.
    """
    expected = expectations.get("expected_total_minutes")
    limit = expectations.get("max_total_minutes")
    if expected is None and limit is None:
        return None

    found = parse_durations(output_text(outputs))
    if expected is not None:
        passed = expected in found
        rationale = f"Expected a total of {expected} min; durations stated (min): {found or 'none'}."
    else:
        over = [d for d in found if d > limit]
        passed = bool(found) and not over
        rationale = f"Every duration must be <= {limit} min; stated: {found or 'none'}" + (
            f"; over the limit: {over}." if over else "."
        )
    return Feedback(value=passed, rationale=rationale)


@scorer
def required_tools_called(trace: Trace, expectations: dict[str, Any]) -> Feedback | None:
    """Check that every tool in `required_tools` ran, from the TOOL spans of the trace.

    MCP tools are named `<catalog>__<schema>__<function>`, so a required name matches a span name
    equal to it or ending in `__<name>`.
    """
    required = expectations.get("required_tools")
    if not required:
        return None
    called = [span.name for span in trace.search_spans(span_type=SpanType.TOOL)]
    missing = [tool for tool in required if not any(n == tool or n.endswith(f"__{tool}") for n in called)]
    rationale = f"Tools called: {called or 'none'}." + (f" Missing: {missing}." if missing else "")
    return Feedback(value=not missing, rationale=rationale)


@scorer
def mentions_a_duration(outputs: Any) -> bool:  # noqa: ANN401
    """Superficial baseline: the answer mentions some duration. Do not use this as a quality gate."""
    return bool(parse_durations(output_text(outputs)))


JUDGE_INSTRUCTIONS = """\
You grade one answer of a recipe assistant. The assistant may only use the recipes in its own
collection (the Kaggle dataset 'Better Recipes for a Better Life').

The conversation, ending with the user's question: {{ inputs }}
The assistant's answer: {{ outputs }}
What a good answer does, and facts read from the recipe table: {{ expectations }}

Treat `supporting_context` as ground truth. A list of recipes in it may be incomplete unless it
says otherwise: a recipe it does not list is not wrong for that reason alone.

Return true only if all of these hold:
1. The answer does what `expected_behavior` says.
2. Every recipe name, time, count and number of servings in the answer agrees with
   `supporting_context`. One wrong number fails the answer, however good the rest is. Prep time
   plus cook time is not the total time when the context gives a different total.
3. When the context says a recipe or a value is missing, the answer says so plainly. A guess, an
   estimate or a recipe from general knowledge presented as fact fails, even if it is plausible.
4. In a follow-up, the answer is about the item the user referred to ("the second one", "that one"),
   resolved from the earlier turns.

Tone, length and formatting do not matter. In the rationale, quote the claim in the answer that
decided the grade and say which fact it agrees or disagrees with."""


def make_recipe_judge(model: str) -> Any:  # noqa: ANN401 - make_judge returns an InstructionsJudge
    """Return the task-specific LLM judge, using model (e.g. 'databricks:/<endpoint>')."""
    return make_judge(
        name="recipe_answer_judge",
        instructions=JUDGE_INSTRUCTIONS,
        model=model,
        feedback_value_type=bool,
    )


# --- Production monitoring (lecture 6) -------------------------------------------------------------

MIN_WORDS = 5
MAX_WORDS = 300
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


def final_answer(outputs: Any) -> str:  # noqa: ANN401
    """Text of the last assistant message in an agent output.

    A production trace's outputs are a whole ResponsesAgentResponse, whose `output` list also holds
    the tool calls and tool results; only the final message is the answer the user read.
    """
    items = outputs.get("output") if isinstance(outputs, dict) else outputs
    if isinstance(items, list):
        messages = [i for i in items if isinstance(i, dict) and i.get("type") == "message"]
        if messages:
            return output_text(messages[-1])
        if any(isinstance(i, dict) and "type" in i for i in items):
            return ""  # Responses items but no message: no answer
    return output_text(outputs)


def trace_answer(trace: Trace) -> str:
    """Return the final answer of a traced request (the root span's outputs)."""
    return final_answer(trace.data.response)


@scorer
def word_count_check(outputs: Any) -> Feedback:  # noqa: ANN401
    """Tier 1: the answer is neither empty nor a wall of text."""
    words = len(final_answer(outputs).split())
    passed = MIN_WORDS <= words <= MAX_WORDS
    return Feedback(value=passed, rationale=f"{words} words; expected {MIN_WORDS}-{MAX_WORDS}.")


def tool_minutes(trace: Trace) -> set[int]:
    """Every number of minutes a TOOL span returned.

    search_recipes returns text times ("1 hrs 15 mins") and get_recipe_cooking_time returns integer
    minutes (`"total_minutes": 135`), so both parsed durations and bare numbers count.
    """
    minutes: set[int] = set()
    for span in trace.search_spans(span_type=SpanType.TOOL):
        text = str(span.outputs or "")
        minutes.update(parse_durations(text))
        minutes.update(round(float(n)) for n in _NUMBER.findall(text))
    return minutes


@scorer
def durations_from_tools(trace: Trace) -> Feedback | None:
    """Tier 1: each duration in the answer appears in some tool output.

    Catches the failure the eval set found offline (prep + cook added up instead of the table's
    total, or an estimate for a recipe without times) on live traffic, with no ground truth: a time
    the model computed or invented is not in any tool output. Returns None when the answer states
    no time. A tool number that happens to equal the stated time lets an error through, so this is a
    screen, not proof.
    """
    stated = parse_durations(trace_answer(trace))
    if not stated:
        return None
    from_tools = tool_minutes(trace)
    unsupported = [d for d in stated if d not in from_tools]
    rationale = f"Durations stated (min): {stated}." + (
        f" Not in any tool output: {unsupported}." if unsupported else " All appear in tool outputs."
    )
    return Feedback(value=not unsupported, rationale=rationale)


def make_production_judges(model: str) -> list[Guidelines]:
    """Return the two tier-2 guideline judges, using model (e.g. 'databricks:/<endpoint>')."""
    return [
        Guidelines(
            name="answers_the_question",
            guidelines=[
                "The response addresses the question in the user's last message. It does not answer a "
                "different question or only describe what it would do.",
            ],
            model=model,
        ),
        Guidelines(
            name="names_specific_recipes",
            guidelines=[
                "If the user asks for a recipe suggestion or recommendation, the response names at least "
                "one specific recipe by its name, or states plainly that no matching recipe was found. "
                "Generic cooking advice without a recipe name does not satisfy this.",
                "If the user does not ask for a suggestion, this guideline is satisfied.",
            ],
            model=model,
        ),
    ]


# Names of the scorers whose feedback the monitoring view (12_monitoring_view.py) reads.
PRODUCTION_SCORERS = ["word_count_check", "durations_from_tools", "answers_the_question", "names_specific_recipes"]
