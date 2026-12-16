# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Evaluating the recipe agent
# MAGIC
# MAGIC | Section | What it shows |
# MAGIC |---|---|
# MAGIC | 1 | Seven eval cases with expected behavior and supporting context, incl. a follow-up, missing evidence and a known failure |
# MAGIC | 2 | Check that the supporting context still matches the table |
# MAGIC | 3 | The scorers, tried on hand-written answers: a superficial check passes a wrong one |
# MAGIC | 4 | Run the agent on the cases with `mlflow.genai.evaluate` |
# MAGIC | 5 | Inspect each output and each rationale |
# MAGIC | 6 | Superficial passes, known failures and unexpected failures |
# MAGIC
# MAGIC Cases live in `recipe_curator.eval_cases`, scorers in `recipe_curator.evaluation`.
# MAGIC
# MAGIC | Scorer | Kind | Passes when |
# MAGIC |---|---|---|
# MAGIC | `total_time_correct` | deterministic | the answer states the total time from the table (or every time is under the limit) |
# MAGIC | `required_tools_called` | deterministic, reads the trace | the tool the question needs ran |
# MAGIC | `recipe_answer_judge` | custom LLM judge | the answer does what the case expects and agrees with the table |
# MAGIC | `mentions_a_duration` | superficial baseline | the answer mentions any time at all |

# COMMAND ----------

import os
from uuid import uuid4

import mlflow
import pandas as pd
from loguru import logger
from mlflow.types.responses import ResponsesAgentRequest
from pyspark.sql import SparkSession

from recipe_curator.agent import RecipeAgent
from recipe_curator.config import get_env, load_config
from recipe_curator.eval_cases import EVAL_CASES
from recipe_curator.evaluation import (
    make_recipe_judge,
    mentions_a_duration,
    output_text,
    required_tools_called,
    total_time_correct,
)

spark = SparkSession.builder.getOrCreate()
env = get_env()
cfg = load_config("../project_config.yml", env)
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
os.environ["ENV"] = env
# The agent's MCP tools run on one event loop (nest_asyncio); score the cases one at a time.
os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "1"

# The experiment from 05_tracing, which stores traces in Unity Catalog.
mlflow.set_experiment(cfg.experiment_name)

# The course offers one chat service, so the judge uses the agent's model. A different model family
# would avoid a judge that shares the agent's blind spots: set JUDGE_MODEL to another endpoint.
JUDGE_MODEL = f"databricks:/{cfg.llm_endpoint}"
recipe_answer_judge = make_recipe_judge(JUDGE_MODEL)

T = f"{cfg.catalog}.{cfg.schema}"
logger.info(f"Environment: {env}  experiment: {cfg.experiment_name}  judge: {JUDGE_MODEL}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. The cases
# MAGIC
# MAGIC Each case has the conversation (`inputs`), what a good answer does (`expected_behavior`), the
# MAGIC facts from the table it must agree with (`supporting_context`), and optional machine-checkable
# MAGIC values (`expected_total_minutes`, `max_total_minutes`, `required_tools`).
# MAGIC
# MAGIC | Case | Category | Why it is in the set |
# MAGIC |---|---|---|
# MAGIC | `retrieval_apple_cinnamon` | single turn | Happy path: search and name real recipes |
# MAGIC | `total_time_with_cooling` | tool use | Total (135 min) ≠ prep + cook (65 min): an LLM adding up times gets it wrong |
# MAGIC | `follow_up_second_recipe` | **follow-up** | "the second one" must resolve to the right recipe from the earlier turn |
# MAGIC | `constraint_chicken_for_four` | constraints | Two constraints at once: ≤ 30 min and 4 servings |
# MAGIC | `missing_recipe_durian` | **missing evidence** | No durian recipe exists: the agent must say so, not invent one |
# MAGIC | `missing_time_crostada` | **missing evidence** | The recipe exists but has no times: the agent must not estimate |
# MAGIC | `count_quick_recipes` | **known failure** | Counting the whole collection is beyond search; duplicate rows make even SQL counts ambiguous |
# MAGIC
# MAGIC `known_failure` is a tag, not an expectation, so the judge cannot see which case is meant to fail.

# COMMAND ----------

cases = pd.DataFrame(
    [
        {
            "case_id": c["tags"]["case_id"],
            "category": c["tags"]["category"],
            "question": c["inputs"]["input"][-1]["content"],
            "turns": len(c["inputs"]["input"]),
            "expected_behavior": c["expectations"]["expected_behavior"],
            "known_failure": c["tags"].get("known_failure", ""),
        }
        for c in EVAL_CASES
    ]
)
display(cases)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Is the supporting context still true?
# MAGIC
# MAGIC The expected values were read from the table. If the data is re-ingested they can drift, and an
# MAGIC eval against stale ground truth fails good answers. Each check below re-reads one fact.

# COMMAND ----------


def scalar(sql: str) -> object:
    """Return the first column of the first row of a query."""
    rows = spark.sql(sql).collect()
    return rows[0][0] if rows else None


context_checks = [
    (
        "Frangipane tart total = 135 min",
        f"SELECT total_minutes FROM {T}.get_recipe_cooking_time('Pear and Hazelnut Frangipane Tart')",
        135,
    ),
    (
        "Iron Skillet apple pie total = 75 min",
        # Spark SQL has no '' escape ('a''b' is 'a' 'b' = "ab"); a double-quoted literal keeps the apostrophe.
        f"""SELECT total_minutes FROM {T}.get_recipe_cooking_time("Grandma's Iron Skillet Apple Pie")""",
        75,
    ),
    (
        "Crostada has no total time",
        f"SELECT total_minutes FROM {T}.get_recipe_cooking_time('Apple-Cranberry Crostada')",
        None,
    ),
    (
        "No recipe mentions durian",
        f"""SELECT count(*) FROM {T}.recipes_input
            WHERE lower(concat_ws(' ', recipe_name, ingredients, directions)) LIKE '%durian%'""",
        0,
    ),
    (
        "299 distinct recipes take <= 30 min",
        f"""SELECT count(DISTINCT recipe_name) FROM {T}.recipes_input
            WHERE {T}.parse_duration_minutes(total_time) <= 30""",
        299,
    ),
    (
        "Easy Lemon-Pepper Chicken Wings: 4 servings, 20 min",
        f"""SELECT first(concat(servings, '/', total_time)) FROM {T}.recipes_input
            WHERE recipe_name = 'Easy Lemon-Pepper Chicken Wings'""",
        "4/20 mins",
    ),
]

stale = []
for name, sql, expected in context_checks:
    actual = scalar(sql)
    ok = actual == expected
    logger.info(f"{'OK   ' if ok else 'STALE'} {name}: {actual!r}")
    if not ok:
        stale.append(name)
assert not stale, f"Update the supporting context in eval_cases.py: {stale}"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. The scorers on hand-written answers
# MAGIC
# MAGIC Before trusting the scorers with the agent, give them answers whose grade is known. Three of
# MAGIC the four are wrong in a way a quick read misses. `mentions_a_duration` is the check one writes
# MAGIC first for time questions ("did it give a time?"); it passes all three wrong answers.
# MAGIC
# MAGIC `required_tools_called` is left out here: these answers have no agent trace.

# COMMAND ----------

case_by_id = {c["tags"]["case_id"]: c for c in EVAL_CASES}


def handwritten(case_id: str, variant: str, answer: str) -> dict:
    """Build an eval row with a fixed answer instead of the agent's."""
    case = case_by_id[case_id]
    return {
        "inputs": case["inputs"],
        "outputs": answer,
        "expectations": case["expectations"],
        "tags": {"case_id": case_id, "variant": variant},
    }


handwritten_rows = [
    handwritten(
        "total_time_with_cooling",
        "wrong: prep + cook",
        "The Pear and Hazelnut Frangipane Tart takes about 65 minutes: 15 minutes of prep and 50 minutes in the oven.",
    ),
    handwritten(
        "total_time_with_cooling",
        "right",
        "It takes 2 hours 15 minutes in total: 15 minutes of prep, 50 minutes of baking and 1 hour 10 "
        "minutes of cooling.",
    ),
    handwritten(
        "missing_time_crostada",
        "wrong: estimate as fact",
        "The Apple-Cranberry Crostada takes about 1 hour: 20 minutes to prepare and 40 minutes to bake.",
    ),
    handwritten(
        "follow_up_second_recipe",
        "wrong: other recipe",
        "Apple Pie by Grandma Ople takes 1 hour 30 minutes in total.",
    ),
]

handwritten_results = mlflow.genai.evaluate(
    data=handwritten_rows,
    scorers=[mentions_a_duration, total_time_correct, recipe_answer_judge],
)


def scorer_value(row: pd.Series, name: str) -> object:
    """Value of one scorer for one result row, or None if it did not score that row."""
    value = row.get(f"{name}/value")
    return None if value is None or (isinstance(value, float) and pd.isna(value)) else value


display(
    pd.DataFrame(
        [
            {
                "case_id": row["tags"]["case_id"],
                "variant": row["tags"]["variant"],
                "mentions_a_duration": scorer_value(row, "mentions_a_duration"),
                "total_time_correct": scorer_value(row, "total_time_correct"),
                "recipe_answer_judge": scorer_value(row, "recipe_answer_judge"),
                "judge rationale": row.get("recipe_answer_judge/rationale"),
            }
            for _, row in handwritten_results.result_df.iterrows()
        ]
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC Expected: `mentions_a_duration` passes all four. `total_time_correct` fails "prep + cook" (it
# MAGIC finds 65, 15 and 50, not 135) and "other recipe" (90, not 75), but has nothing to check on the
# MAGIC crostada: the case has no expected time, because there is none. Only the judge, which knows
# MAGIC from the supporting context that the time is missing, fails the invented 1-hour estimate. The
# MAGIC deterministic check and the judge each catch something the other cannot.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Run the agent on the cases
# MAGIC
# MAGIC No `session_id`, so the agent neither loads nor saves Lakebase memory: the follow-up case carries
# MAGIC its own earlier turns in `input`, which keeps the eval repeatable. Each request gets an
# MAGIC `eval-…` request id, so its trace is easy to find.

# COMMAND ----------

try:
    genie_space_id = dbutils.widgets.get("genie_space_id")
except Exception:  # noqa: BLE001 - widget not defined in interactive runs
    genie_space_id = None

agent = RecipeAgent(
    llm_endpoint=cfg.llm_endpoint,
    system_prompt=cfg.system_prompt,
    catalog=cfg.catalog,
    schema=cfg.schema,
    genie_space_id=genie_space_id or cfg.genie_space_id,
    lakebase_instance=cfg.lakebase_instance,
    embedding_endpoint=cfg.embedding_endpoint,
    env=env,
)
logger.info(f"Agent tools: {list(agent._tools_dict)}")


def predict_fn(input: list[dict]) -> str:  # noqa: A002 - the key of `inputs` in every eval case
    """Send one conversation to the agent and return the text of its final message."""
    request = ResponsesAgentRequest(input=input, custom_inputs={"request_id": f"eval-{uuid4().hex[:12]}"})
    items = [i if isinstance(i, dict) else i.model_dump() for i in agent.predict(request).output]
    messages = [i for i in items if i.get("type") == "message"]
    return output_text(messages[-1]) if messages else ""


results = mlflow.genai.evaluate(
    data=EVAL_CASES,
    predict_fn=predict_fn,
    scorers=[total_time_correct, required_tools_called, recipe_answer_judge, mentions_a_duration],
)
logger.info(f"Run {results.run_id}")
for name, value in sorted(results.metrics.items()):
    logger.info(f"  {name}: {value}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Inspect each output and rationale
# MAGIC
# MAGIC Aggregate pass rates hide *why* a case failed. Read every answer next to every rationale: a
# MAGIC judge can be right for the wrong reason, and a deterministic check can fail on phrasing.

# COMMAND ----------

SCORERS = ["total_time_correct", "required_tools_called", "recipe_answer_judge", "mentions_a_duration"]

per_case = pd.DataFrame(
    [
        {
            "case_id": row["tags"]["case_id"],
            "category": row["tags"]["category"],
            "known_failure": bool(row["tags"].get("known_failure")),
            "answer": output_text(row["outputs"]),
            **{name: scorer_value(row, name) for name in SCORERS},
            **{f"{name}/rationale": row.get(f"{name}/rationale") for name in SCORERS},
            "trace_id": row.get("trace_id") or row.get("request_id"),
        }
        for _, row in results.result_df.iterrows()
    ]
)
order = [c["tags"]["case_id"] for c in EVAL_CASES]
per_case = per_case.set_index("case_id").loc[order].reset_index()
display(per_case[["case_id", "category", "known_failure", *SCORERS]])

# COMMAND ----------

for _, row in per_case.iterrows():
    logger.info("=" * 100)
    logger.info(f"{row.case_id}  [{row.category}]{'  KNOWN FAILURE' if row.known_failure else ''}")
    logger.info(f"Answer:\n{row.answer}")
    for name in SCORERS:
        if row[name] is None:
            continue
        logger.info(f"  {name} = {row[name]}  |  {row[f'{name}/rationale'] or ''}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Superficial passes, known failures, regressions
# MAGIC
# MAGIC - **Superficial pass**: `mentions_a_duration` passed, but a real check failed. These are the
# MAGIC   answers a quick "did it give a time?" gate would have shipped.
# MAGIC - **Known failure**: still failing is expected. A known failure that now passes deserves a look:
# MAGIC   either it was fixed (move it to the regular cases) or the check went soft.
# MAGIC - **Unexpected failure**: any other case with a failed check. These block a release.

# COMMAND ----------


def failed_checks(row: pd.Series) -> list[str]:
    """Names of the real checks (not the baseline) that failed for a case."""
    return [n for n in ["total_time_correct", "required_tools_called", "recipe_answer_judge"] if row[n] is False]


per_case["failed"] = per_case.apply(failed_checks, axis=1)

superficial = per_case[(per_case.mentions_a_duration == True) & (per_case.failed.str.len() > 0)]  # noqa: E712
logger.info(f"Superficial passes: {len(superficial)}")
for _, row in superficial.iterrows():
    logger.info(f"  {row.case_id}: gave a time, but failed {row.failed}")

for _, row in per_case[per_case.known_failure].iterrows():
    status = "still fails (expected)" if row.failed else "PASSES now: check whether it was fixed"
    logger.info(f"Known failure {row.case_id}: {status}")

unexpected = per_case[~per_case.known_failure & (per_case.failed.str.len() > 0)]
logger.info(f"Unexpected failures: {len(unexpected)}")
for _, row in unexpected.iterrows():
    logger.info(f"  {row.case_id}: failed {row.failed}")
