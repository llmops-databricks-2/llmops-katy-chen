# Databricks notebook source
# MAGIC %md
# MAGIC # 11 · Evaluate production traces
# MAGIC
# MAGIC Lecture 6, exercise step 2. Scores App traces that are already in the experiment's Unity
# MAGIC Catalog tables; it sends no requests. `mlflow.genai.evaluate` on trace objects writes each
# MAGIC scorer's feedback onto the **original** trace (`llmops_otel_annotations`), where the monitoring
# MAGIC view (`12_monitoring_view.py`) reads it.
# MAGIC
# MAGIC | Tier | Scorers | Coverage |
# MAGIC |---|---|---|
# MAGIC | 1 · code | `word_count_check`, `durations_from_tools` | every selected trace |
# MAGIC | 2 · LLM guideline | `answers_the_question`, `names_specific_recipes` | a stable-hash sample (`llm_sample_rate`, default 10%) |
# MAGIC
# MAGIC **Selection.** Successful root spans tagged `deployment_name = <App name>` that have no valid
# MAGIC `word_count_check` feedback yet. Tier 1 runs last, so its feedback marks the batch as done only
# MAGIC after the LLM sample succeeded. There is no lookback limit: an old unscored trace is picked up.
# MAGIC A sample of a small batch can be empty.
# MAGIC
# MAGIC LLM judges cost model usage. The `monitoring-evaluate-traces` job runs this notebook and has no schedule.

# COMMAND ----------

import os

import mlflow
from loguru import logger

from recipe_curator.config import load_config
from recipe_curator.evaluation import durations_from_tools, make_production_judges, word_count_check

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("app_name", "")
dbutils.widgets.text("llm_sample_rate", "0.1")
env = dbutils.widgets.get("env")
app_name = dbutils.widgets.get("app_name") or f"recipe-agent-katy-chen-{env}"
llm_sample_rate = float(dbutils.widgets.get("llm_sample_rate"))
if not 0 <= llm_sample_rate <= 1:
    raise ValueError("llm_sample_rate must be between 0 and 1")

cfg = load_config("../project_config.yml", env)
# MLflow reads UC-stored traces through a SQL warehouse.
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(cfg.experiment_name)

# Same model as the offline judge (06_evaluation.py); override with a JUDGE_MODEL env var.
judge_model = os.getenv("JUDGE_MODEL", f"databricks:/{cfg.llm_endpoint}")
llm_scorers = make_production_judges(judge_model)
code_scorers = [word_count_check, durations_from_tools]

prefix = f"`{cfg.catalog}`.`{cfg.schema}`.`{cfg.trace_table_prefix}"
spans, annotations = f"{prefix}_otel_spans`", f"{prefix}_otel_annotations`"
logger.info(f"App {app_name}  experiment {cfg.experiment_name}  sample {llm_sample_rate:.0%}  judge {judge_model}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Select traces that need evaluation
# MAGIC
# MAGIC The `deployment_name` tag scopes the selection to this App: notebook runs (05, 06) write to the
# MAGIC same trace tables. `pmod(xxhash64(trace_id), 10000)` gives each trace a fixed bucket, so a
# MAGIC rerun samples the same traces.

# COMMAND ----------

candidates = spark.sql(
    f"""
    SELECT root.trace_id,
           pmod(xxhash64(root.trace_id), 10000) < :sample_threshold AS llm_sample
    FROM {spans} root
    WHERE root.parent_span_id IS NULL
      AND root.status.code IN ('OK', 'STATUS_CODE_OK')
      AND EXISTS (
          SELECT 1 FROM {annotations} tag
          WHERE tag.target_type = 'TRACE' AND tag.target_id = root.trace_id
            AND tag.annotation_type = 'TAG' AND tag.name = 'deployment_name'
            AND try_cast(tag.value AS STRING) = :app_name AND tag.deleted_at IS NULL
      )
      AND NOT EXISTS (
          SELECT 1 FROM {annotations} feedback
          WHERE feedback.target_type = 'TRACE' AND feedback.target_id = root.trace_id
            AND feedback.annotation_type = 'FEEDBACK' AND feedback.name = :marker
            AND feedback.deleted_at IS NULL AND feedback.value IS NOT NULL
            AND coalesce(try_cast(feedback.metadata:['mlflow.valid'] AS BOOLEAN), true)
      )
    ORDER BY root.time ASC, root.trace_id ASC
    """,
    args={"app_name": app_name, "marker": word_count_check.name, "sample_threshold": int(llm_sample_rate * 10000)},
).collect()
sampled_ids = [row.trace_id for row in candidates if row.llm_sample]
logger.info(f"{len(candidates)} traces to evaluate, {len(sampled_ids)} in the LLM sample")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Evaluate: LLM sample first, then code checks on every trace

# COMMAND ----------

if candidates:
    # MLflow resolves each UC trace id with the active experiment's trace location.
    traces = {row.trace_id: mlflow.get_trace(row.trace_id) for row in candidates}
    missing = [trace_id for trace_id, trace in traces.items() if trace is None]
    if missing:
        raise RuntimeError(f"Could not load {len(missing)} traces, e.g. {missing[:3]}")

    if sampled_ids:
        llm_result = mlflow.genai.evaluate(data=[traces[t] for t in sampled_ids], scorers=llm_scorers)
        logger.info(f"LLM sample: {llm_result.metrics}")
    else:
        logger.info("LLM sample is empty for this batch")

    code_result = mlflow.genai.evaluate(data=list(traces.values()), scorers=code_scorers)
    logger.info(f"Code checks: {code_result.metrics}")
    display(code_result.result_df)
else:
    logger.info("No App traces awaiting evaluation")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Feedback now on the traces
# MAGIC
# MAGIC Counts per scorer, newest first. In the MLflow UI, open one of these traces: the
# MAGIC **Assessments** pane shows each scorer's value and rationale.

# COMMAND ----------

display(
    spark.sql(
        f"""
        SELECT f.name, try_cast(f.value AS STRING) AS value, COUNT(*) AS assessments, MAX(f.created_at) AS latest
        FROM {annotations} f
        WHERE f.target_type = 'TRACE' AND f.annotation_type = 'FEEDBACK' AND f.deleted_at IS NULL
          AND f.name IN ('word_count_check', 'durations_from_tools', 'answers_the_question', 'names_specific_recipes')
        GROUP BY ALL
        ORDER BY latest DESC
        """
    )
)
