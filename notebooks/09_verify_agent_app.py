# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · Verify the deployed agent App
# MAGIC
# MAGIC Run by the `agent-app-verify` job after `databricks bundle run recipe-agent`. The job
# MAGIC passes the target (`env`), the App name and the ID of the Genie space **this bundle
# MAGIC target deployed**, so the checks compare the App against the bundle, not against itself:
# MAGIC
# MAGIC 1. The active deployment sets `RECIPE_CURATOR_ENV` and `GENIE_SPACE_ID`, and the
# MAGIC    target's Genie space reads this target's `recipes_input`.
# MAGIC 2. The running App reports that target and that Genie space at `/agent/config` (the
# MAGIC    Apps API hides env var values) and has its Genie tools.
# MAGIC 3. One `/responses` call that needs Genie gets an answer.
# MAGIC
# MAGIC The job's Run as identity calls the App and needs `CAN_USE` on it (the deployer has it).

# COMMAND ----------

import json

import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.apps import ApplicationState
from loguru import logger
from openai import OpenAI

from recipe_curator.config import load_config

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("app_name", "")
dbutils.widgets.text("genie_space_id", "")
env = dbutils.widgets.get("env")
app_name = dbutils.widgets.get("app_name")
expected_space_id = dbutils.widgets.get("genie_space_id")
if not (app_name and expected_space_id):
    raise ValueError("Set app_name and genie_space_id (the agent-app-verify job passes both)")

cfg = load_config("../project_config.yml", env)
w = WorkspaceClient()
app = w.apps.get(name=app_name)
if app.app_status is None or app.app_status.state != ApplicationState.RUNNING or not app.active_deployment:
    raise RuntimeError(f"App {app_name} is not running a deployment; run `databricks bundle run recipe-agent -t {env}`")
logger.info(f"App {app.name} at {app.url}, deployment {app.active_deployment.deployment_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Deployment configuration

# COMMAND ----------

# The Apps API returns env var names only, never their values: the values are checked against
# what the running App reports in step 2.
deployed_names = {var.name for var in app.active_deployment.env_vars or []}
missing = {"RECIPE_CURATOR_ENV", "GENIE_SPACE_ID"} - deployed_names
if missing:
    raise AssertionError(f"Deployment lacks env vars {sorted(missing)}; it has {sorted(deployed_names)}")
logger.info(f"Deployment sets {sorted(deployed_names)} ✔")

space = w.genie.get_space(space_id=expected_space_id, include_serialized_space=True)
space_tables = [t["identifier"] for t in json.loads(space.serialized_space)["data_sources"]["tables"]]
expected_table = f"{cfg.catalog}.{cfg.schema}.recipes_input"
if expected_table not in space_tables:
    raise AssertionError(f"Genie space {space.title} reads {space_tables}, expected {expected_table}")
logger.info(f"Genie space '{space.title}' ({expected_space_id}) reads {expected_table} ✔")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. What the running App reports
# MAGIC
# MAGIC Apps accept OAuth tokens only: exchange this notebook's token for one scoped to
# MAGIC the App (as in lecture 5.1). Tokens are never printed.

# COMMAND ----------

notebook_token = w.config.authenticate()["Authorization"].removeprefix("Bearer ")
token_response = requests.post(
    f"{w.config.host}/oidc/v1/token",
    data={
        "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
        "subject_token": notebook_token,
        "subject_token_type": "urn:databricks:params:oauth:token-type:personal-access-token",
        "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
        "scope": "all-apis",
        "audience": app.oauth2_app_client_id,
    },
    timeout=30,
)
token_response.raise_for_status()
app_token = token_response.json()["access_token"]

reported = requests.get(f"{app.url}/agent/config", headers={"Authorization": f"Bearer {app_token}"}, timeout=60)
reported.raise_for_status()
reported = reported.json()
logger.info(f"/agent/config: {reported}")
for key, expected in {
    "configured": True,
    "env": env,
    "genie_space_id": expected_space_id,
    "catalog": cfg.catalog,
    "schema": cfg.schema,
}.items():
    if reported.get(key) != expected:
        raise AssertionError(f"App reports {key}={reported.get(key)!r}, expected {expected!r}")
logger.info("App runs with the intended environment and Genie space ✔")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. One request through the Responses API
# MAGIC
# MAGIC A collection-wide count needs Genie. The first request may wait for the agent to
# MAGIC finish building its tools.

# COMMAND ----------

client = OpenAI(api_key=app_token, base_url=app.url, timeout=300)
response = client.responses.create(
    model=f"apps/{app_name}",
    input=[{"role": "user", "content": "How many recipes are there per top-level category?"}],
    extra_body={"custom_inputs": {"request_id": f"verify-{env}"}},
)
logger.info(response.output_text)
if not response.output_text.strip():
    raise AssertionError("The App returned an empty answer")

# The agent is built by now. Its tools are search_recipes, the cooking-time UC function and the
# Genie space's MCP tools; the agent skips an MCP server it cannot reach, so check Genie loaded.
config = requests.get(f"{app.url}/agent/config", headers={"Authorization": f"Bearer {app_token}"}, timeout=60)
tools = config.json()["tools"] or []
genie_tools = [t for t in tools if t != "search_recipes" and "get_recipe_cooking_time" not in t]
if not genie_tools:
    raise AssertionError(f"No Genie tools loaded; the agent has {tools}")
logger.info(f"Agent tools: {tools} ✔")
