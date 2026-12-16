# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Grants for the agent App
# MAGIC
# MAGIC The `agent-app-grants` job runs this notebook **during every bundle deploy**
# MAGIC (`resources/agent_app.yml`), after the App exists, so its service principal does too.
# MAGIC It runs as the deployer, who owns the schema and can grant on it.
# MAGIC
# MAGIC | Principal | Gets | Why |
# MAGIC |---|---|---|
# MAGIC | App SPN (created with the App) | `READ_SECRET` on `databricks_client_id` and `databricks_client_secret`, `USE CATALOG`, `USE SCHEMA` | Read the runtime SPN's credentials at startup. |
# MAGIC | App SPN | `SELECT, MODIFY` on `app_otel_logs`, `app_otel_metrics`, `app_otel_spans` | The platform exports App telemetry as the App SPN. |
# MAGIC | Runtime SPN (acting identity) | `SELECT, MODIFY` on the `llmops_otel_*` trace tables, `SELECT` on the trace views, `CAN_EDIT` on the experiment | Write the App's traces. |
# MAGIC | Runtime SPN | `CAN_RUN` on this target's Genie space | Each target deploys its own space, owned by the deployer. |
# MAGIC
# MAGIC The runtime SPN's Gateway, Lakebase, warehouse and table access was provisioned at
# MAGIC onboarding and is not changed here.

# COMMAND ----------

import os

import mlflow
from databricks.sdk import WorkspaceClient
from loguru import logger
from mlflow.entities.trace_location import UnityCatalog

from recipe_curator.app_permissions import (
    CLIENT_ID_KEY,
    grant_app_secret_access,
    grant_app_telemetry_access,
    grant_runtime_genie_access,
    grant_runtime_trace_access,
    read_uc_secret,
)
from recipe_curator.config import load_config

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("app_name", "")
dbutils.widgets.text("genie_space_id", "")
env = dbutils.widgets.get("env")
app_name = dbutils.widgets.get("app_name")
genie_space_id = dbutils.widgets.get("genie_space_id")
if not (app_name and genie_space_id):
    raise ValueError("Set app_name and genie_space_id (the job passes the bundle's App and Genie space)")

cfg = load_config("../project_config.yml", env)
w = WorkspaceClient()
app = w.apps.get(name=app_name)
logger.info(f"env={env} app={app.name} app SPN={app.service_principal_client_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## App SPN: the two credential secrets

# COMMAND ----------

if not app.service_principal_client_id:
    raise RuntimeError(f"App {app_name} has no service principal yet")
grant_app_secret_access(w, cfg.catalog, cfg.schema, app.service_principal_client_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ## App SPN: its telemetry tables
# MAGIC
# MAGIC The App exports logs and HTTP metrics (`telemetry_export_destinations` in
# MAGIC `resources/agent_app.yml`) as the App SPN, which needs `SELECT, MODIFY` on the `app_otel_*` tables.

# COMMAND ----------

telemetry_tables = grant_app_telemetry_access(w, cfg.catalog, cfg.schema, app.service_principal_client_id)
logger.info(f"App SPN: telemetry access on {telemetry_tables}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Runtime SPN: trace tables, experiment and Genie space
# MAGIC
# MAGIC The experiment is created with its Unity Catalog trace location if it does not
# MAGIC exist yet (as in `05_tracing.py`), so the `llmops_otel_*` tables exist to grant on.

# COMMAND ----------

os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = cfg.warehouse_id
trace_location = UnityCatalog(cfg.catalog, cfg.schema, cfg.trace_table_prefix)
experiment = mlflow.get_experiment_by_name(cfg.experiment_name)
if experiment is None:
    experiment = mlflow.get_experiment(
        mlflow.set_experiment(experiment_name=cfg.experiment_name, trace_location=trace_location).experiment_id
    )
location = experiment.trace_location
if not isinstance(location, UnityCatalog) or (location.catalog_name, location.schema_name, location.table_prefix) != (
    cfg.catalog,
    cfg.schema,
    cfg.trace_table_prefix,
):
    raise RuntimeError(f"Experiment {cfg.experiment_name} does not trace to {trace_location}; got {location}")

runtime_spn_client_id = read_uc_secret(w, cfg.catalog, cfg.schema, CLIENT_ID_KEY)
trace_tables = grant_runtime_trace_access(
    w,
    cfg.catalog,
    cfg.schema,
    runtime_spn_client_id,
    table_prefix=cfg.trace_table_prefix,
    experiment_id=experiment.experiment_id,
)
logger.info(f"Runtime SPN {runtime_spn_client_id}: trace access on {trace_tables}")

grant_runtime_genie_access(w, genie_space_id, runtime_spn_client_id)
