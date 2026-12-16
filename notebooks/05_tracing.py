# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Tracing the recipe agent
# MAGIC
# MAGIC | Section | What it shows |
# MAGIC |---|---|
# MAGIC | 1 | Configure the trace destination: the experiment stores traces in Unity Catalog tables |
# MAGIC | 2 | (Optional) Grant the runtime service principal access to the trace tables |
# MAGIC | 3 | Create the `RecipeAgent` |
# MAGIC | 4 | Send a two-turn conversation with a session ID, request IDs and version tags |
# MAGIC | 5 | Inspect the trace: tags, session metadata, span tree and token usage |
# MAGIC
# MAGIC ```text
# MAGIC predict [AGENT]               tags: env, agent_version, git_sha, model_version, deployment_name
# MAGIC ├── memory_load [RETRIEVER]          metadata: mlflow.trace.session, mlflow.trace.user
# MAGIC ├── agent_loop [CHAIN]               client_request_id: req-…
# MAGIC │   ├── call_llm [LLM]               token usage
# MAGIC │   ├── search_recipes [TOOL]
# MAGIC │   ├── …get_recipe_cooking_time [TOOL]
# MAGIC │   └── call_llm [LLM]
# MAGIC └── memory_save [CHAIN]
# MAGIC ```

# COMMAND ----------

import os
import subprocess
from datetime import datetime
from uuid import uuid4

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import TableType
from loguru import logger
from mlflow.entities.trace_location import UnityCatalog
from mlflow.types.responses import ResponsesAgentRequest
from pyspark.sql import SparkSession

from recipe_curator.agent import RecipeAgent, get_agent_version
from recipe_curator.config import get_env, load_config

spark = SparkSession.builder.getOrCreate()
w = WorkspaceClient()

env = get_env()
cfg = load_config("../project_config.yml", env)

# Traces in Unity Catalog are read through a SQL warehouse.
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id

# Version tags the agent writes on every trace. In a deployment these come from the CI pipeline.
try:
    git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
except Exception:  # noqa: BLE001 - not a git checkout (e.g. a bundle deployment)
    git_sha = "local"
os.environ["GIT_SHA"] = git_sha
os.environ["ENV"] = env

logger.info(f"Environment:   {env}")
logger.info(f"Experiment:    {cfg.experiment_name}")
logger.info(f"Agent version: {get_agent_version()}  git_sha: {git_sha}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Trace destination: Unity Catalog
# MAGIC
# MAGIC An experiment's trace location is fixed when the experiment is created. Creating it with
# MAGIC `trace_location=UnityCatalog(catalog, schema, prefix)` makes MLflow write spans to
# MAGIC `llmops_otel_*` tables in my schema instead of the MLflow tracking store, so traces can be
# MAGIC governed and queried with SQL like any other table. If the experiment already exists with
# MAGIC another location, use a new `experiment_path` in `project_config.yml` (traces are not migrated).

# COMMAND ----------

trace_location = UnityCatalog(cfg.catalog, cfg.schema, cfg.trace_table_prefix)
expected = (cfg.catalog, cfg.schema, cfg.trace_table_prefix)
existing = mlflow.get_experiment_by_name(cfg.experiment_name)

if existing is None:
    experiment = mlflow.set_experiment(experiment_name=cfg.experiment_name, trace_location=trace_location)
    logger.info(f"Created experiment {experiment.name} with traces in {'.'.join(expected)}_*")
else:
    location = existing.trace_location
    if (
        not isinstance(location, UnityCatalog)
        or (
            location.catalog_name,
            location.schema_name,
            location.table_prefix,
        )
        != expected
    ):
        raise ValueError(
            f"Experiment {cfg.experiment_name} already exists with trace location {location}. "
            "Configure a new experiment_path in project_config.yml."
        )
    experiment = mlflow.set_experiment(experiment_id=existing.experiment_id)
    logger.info(f"Using experiment {experiment.name} (id={experiment.experiment_id})")

trace_tables = [
    t.name
    for t in w.tables.list(catalog_name=cfg.catalog, schema_name=cfg.schema)
    if t.name.startswith(f"{cfg.trace_table_prefix}_otel_")
]
logger.info(f"Trace tables: {trace_tables}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. (Optional) Give the service principal access to the trace tables
# MAGIC
# MAGIC A deployed agent runs as the service principal, so it needs to write the trace tables.
# MAGIC Needs the `databricks_client_id` Unity Catalog secret and grant rights on the schema.

# COMMAND ----------

GRANT_SPN = False

if GRANT_SPN:
    principal = dbutils.secrets.get(catalog=cfg.catalog, schema=cfg.schema, key="databricks_client_id")
    spark.sql(f"GRANT USE CATALOG ON CATALOG `{cfg.catalog}` TO `{principal}`")
    spark.sql(f"GRANT USE SCHEMA ON SCHEMA `{cfg.catalog}`.`{cfg.schema}` TO `{principal}`")
    for table in w.tables.list(catalog_name=cfg.catalog, schema_name=cfg.schema):
        if table.name.startswith(f"{cfg.trace_table_prefix}_otel_"):
            privileges = "SELECT" if table.table_type == TableType.VIEW else "SELECT, MODIFY"
            spark.sql(f"GRANT {privileges} ON TABLE `{cfg.catalog}`.`{cfg.schema}`.`{table.name}` TO `{principal}`")
    logger.info("Granted trace table access to the service principal")
else:
    logger.info("Skipping SPN grants (GRANT_SPN = False)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Create the agent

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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. A traced conversation
# MAGIC
# MAGIC `custom_inputs` carries the IDs. Both turns share one `session_id`, so the MLflow UI groups
# MAGIC them in the **Sessions** view, and the second turn's `memory_load` span shows the first turn.

# COMMAND ----------

timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
session_id = f"s-{timestamp}-{uuid4().hex[:6]}"
user_id = w.current_user.me().user_name

turns = [
    "Can you suggest a dessert with apples and cinnamon?",
    "How many minutes does the first one take in total?",
]
trace_ids = []
for turn, question in enumerate(turns, start=1):
    request = ResponsesAgentRequest(
        input=[{"role": "user", "content": question}],
        custom_inputs={"session_id": session_id, "request_id": f"req-{timestamp}-{turn}", "user_id": user_id},
    )
    response = agent.predict(request)
    trace_ids.append(mlflow.get_last_active_trace_id())
    logger.info(f"User:  {question}")
    logger.info(f"Agent: {response.output[-1].content}")

logger.info(f"Session {session_id}, traces {trace_ids}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Inspect the trace
# MAGIC
# MAGIC Spans are written to Unity Catalog asynchronously; if a lookup comes back empty, wait a
# MAGIC few seconds and rerun the cell.

# COMMAND ----------

# Traces are exported in the background; wait for pending writes before reading them back.
mlflow.flush_trace_async_logging()
trace = mlflow.get_trace(trace_ids[-1])
info = trace.info

logger.info(f"Trace {info.trace_id}  status={info.state}  duration={info.execution_duration} ms")
logger.info(f"client_request_id: {info.client_request_id}")
logger.info("Tags:")
for key in ["env", "agent_version", "git_sha", "model_version", "deployment_name", "llm_endpoint"]:
    logger.info(f"  {key}: {info.tags.get(key)}")
logger.info("Metadata:")
for key in ["mlflow.trace.session", "mlflow.trace.user"]:
    logger.info(f"  {key}: {info.trace_metadata.get(key)}")
logger.info(f"Token usage: {info.token_usage}")

# COMMAND ----------

# Span tree, indented by depth
spans = trace.data.spans
children: dict[str | None, list] = {}
for span in spans:
    children.setdefault(span.parent_id, []).append(span)


def print_tree(parent_id: str | None, depth: int = 0) -> None:
    """Log the spans below parent_id in start order."""
    for span in sorted(children.get(parent_id, []), key=lambda s: s.start_time_ns):
        ms = (span.end_time_ns - span.start_time_ns) / 1e6
        logger.info(f"{'    ' * depth}{span.name} [{span.span_type}] {ms:.0f} ms {span.status.status_code}")
        print_tree(span.span_id, depth + 1)


print_tree(None)

# COMMAND ----------

# Both turns of the conversation, found by session metadata
session_traces = mlflow.search_traces(
    filter_string=f"request_metadata.`mlflow.trace.session` = '{session_id}'",
    order_by=["timestamp_ms ASC"],
    return_type="list",
)
for t in session_traces:
    logger.info(f"{t.info.client_request_id}  {t.info.trace_id}  {t.info.execution_duration} ms")

# COMMAND ----------

# Same traces, by version tag
display(
    mlflow.search_traces(
        filter_string=f"tags.git_sha = '{git_sha}' AND tags.env = '{env}'",
        max_results=10,
    )[["trace_id", "client_request_id", "state", "execution_duration", "tags"]]
)
