# Databricks notebook source
# MAGIC %md
# MAGIC # 12 · Create the live monitoring view
# MAGIC
# MAGIC Lecture 6, exercise step 3 (data side). Creates `recipe_agent_monitoring_live`, a SQL view over
# MAGIC the current trace spans and feedback: one row per App trace, with latency, span and tool counts,
# MAGIC tokens, the error flag, version tags and the latest score of each production scorer
# MAGIC (`recipe_curator.monitoring`). Creating it evaluates nothing and copies nothing; the dashboard
# MAGIC `resources/monitoring.yml` deploys reads it.
# MAGIC
# MAGIC Scores: 1 = pass, 0 = fail, NULL = not assessed. Most traces have NULL LLM scores because only a
# MAGIC sample is judged. Run after the trace tables exist; the bundle runs it on deploy.

# COMMAND ----------

from loguru import logger

from recipe_curator.config import load_config
from recipe_curator.monitoring import VIEW_NAME, monitoring_view_sql

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("app_name", "")
env = dbutils.widgets.get("env")
app_name = dbutils.widgets.get("app_name") or f"recipe-agent-katy-chen-{env}"
cfg = load_config("../project_config.yml", env)

spark.sql(monitoring_view_sql(cfg.catalog, cfg.schema, cfg.trace_table_prefix, app_name))
view = f"`{cfg.catalog}`.`{cfg.schema}`.`{VIEW_NAME}`"
logger.info(f"Created {view} for {app_name}")

# COMMAND ----------

display(spark.sql(f"SELECT * FROM {view} ORDER BY request_time DESC LIMIT 20"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pass rate *and* assessment count
# MAGIC
# MAGIC A pass rate over 2 sampled traces says little. `AVG` skips NULLs, so each rate is over the
# MAGIC assessed traces only; read it next to its count.

# COMMAND ----------

display(
    spark.sql(
        f"""
        SELECT COUNT(*) AS traces,
               SUM(has_error) AS traces_with_error,
               percentile(latency_seconds, 0.5) AS p50_latency_s,
               percentile(latency_seconds, 0.95) AS p95_latency_s,
               COUNT(word_count_check) AS word_count_n, AVG(word_count_check) AS word_count_pass,
               COUNT(durations_from_tools) AS durations_n, AVG(durations_from_tools) AS durations_pass,
               COUNT(answers_the_question) AS answers_n, AVG(answers_the_question) AS answers_pass,
               COUNT(names_specific_recipes) AS names_n, AVG(names_specific_recipes) AS names_pass
        FROM {view}
        """
    )
)
