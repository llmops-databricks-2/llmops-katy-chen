# Databricks notebook source
# MAGIC %md
# MAGIC # 10 · Generate production traces
# MAGIC
# MAGIC Lecture 6, exercise step 1. Sends sample recipe questions to the running App through the
# MAGIC Responses API, the way a client would. Each request gets its own `session_id` and
# MAGIC `request_id`; the App writes one MLflow trace per request to this target's experiment
# MAGIC (`llmops_otel_*` tables), tagged `deployment_name = <App name>`.
# MAGIC
# MAGIC Run it on purpose: every request uses the App, the LLM and the tools. The
# MAGIC `monitoring-propagate-traces` job runs this notebook and has no schedule.
# MAGIC
# MAGIC The questions mix easy cases with the failure modes the offline eval set (`06_evaluation.py`)
# MAGIC found: total time with extra cooling time, a recipe without times, a recipe that is not in the
# MAGIC collection, and a collection-wide count.

# COMMAND ----------

from datetime import datetime
from uuid import uuid4

from databricks.sdk import WorkspaceClient
from loguru import logger
from openai import OpenAI

from recipe_curator.auth import get_app_token
from recipe_curator.config import load_config

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("app_name", "")
dbutils.widgets.text("request_count", "10")
env = dbutils.widgets.get("env")
app_name = dbutils.widgets.get("app_name") or f"recipe-agent-katy-chen-{env}"
request_count = int(dbutils.widgets.get("request_count"))
cfg = load_config("../project_config.yml", env)

w = WorkspaceClient()
app = w.apps.get(name=app_name)
if not app.url or not app.oauth2_app_client_id:
    raise RuntimeError(f"Deploy and start {app_name} first: databricks bundle run recipe-agent -t {env}")

client = OpenAI(api_key=get_app_token(w, app.oauth2_app_client_id), base_url=app.url, timeout=300)
logger.info(f"Calling {app_name} at {app.url}")

# COMMAND ----------

QUESTIONS = [
    "Can you suggest a dessert with apples and cinnamon?",
    "How long does the Pear and Hazelnut Frangipane Tart take from start to finish?",
    "I need a chicken dinner for four people that is ready in 30 minutes or less.",
    "Do you have a recipe for durian ice cream?",
    "How long does the Apple-Cranberry Crostada take to make?",
    "What is a good vegetarian pasta dish for a weeknight?",
    "How many recipes are there per top-level category?",
    "I have chickpeas, tomatoes and spinach. What can I cook?",
    "Which salads are the highest rated?",
    "How long does Grandma's Iron Skillet Apple Pie take in total?",
]
if not 1 <= request_count <= len(QUESTIONS):
    raise ValueError(f"request_count must be between 1 and {len(QUESTIONS)}")

batch = datetime.now().strftime("%Y%m%d-%H%M%S")
results = []
for index, question in enumerate(QUESTIONS[:request_count], start=1):
    request_id = f"monitoring-{batch}-{index:02d}"
    try:
        response = client.responses.create(
            model=f"apps/{app_name}",
            input=[{"role": "user", "content": question}],
            extra_body={"custom_inputs": {"session_id": f"monitoring-{uuid4().hex}", "request_id": request_id}},
        )
        answer = response.output_text
        results.append({"request_id": request_id, "question": question, "ok": True, "answer": answer[:300]})
        logger.info(f"[{index}/{request_count}] {request_id}: {len(answer.split())} words")
    except Exception as e:  # noqa: BLE001 - one failed request should not stop the batch
        results.append({"request_id": request_id, "question": question, "ok": False, "answer": str(e)[:300]})
        logger.warning(f"[{index}/{request_count}] {request_id} failed: {e}")

display(spark.createDataFrame(results))
failed = [r["request_id"] for r in results if not r["ok"]]
if len(failed) == len(results):
    raise RuntimeError("Every request failed: check the App's logs (/logz) and CAN_USE on the App")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Find the traces
# MAGIC
# MAGIC Traces are exported asynchronously and can take a minute to appear. In the experiment's
# MAGIC **Traces** tab, filter on the request ids above (`client_request_id`) or on
# MAGIC `tags.deployment_name`. Or query the UC tables directly, as below.

# COMMAND ----------

display(
    spark.sql(
        f"""
        SELECT root.time, root.trace_id, root.status.code AS status,
               (root.end_time_unix_nano - root.start_time_unix_nano) / 1e9 AS latency_seconds
        FROM `{cfg.catalog}`.`{cfg.schema}`.`{cfg.trace_table_prefix}_otel_spans` root
        WHERE root.parent_span_id IS NULL AND root.time > current_timestamp() - INTERVAL 1 HOUR
        ORDER BY root.time DESC
        LIMIT 20
        """
    )
)
