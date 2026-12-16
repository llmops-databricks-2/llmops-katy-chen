"""Databricks App entry point: serve RecipeAgent over the MLflow Responses API.

Started by `uv run start-server` (resources/agent_app.yml). Endpoints:

* POST /responses and /invocations: the agent (OpenAI Responses API format, optional streaming).
* GET  /agent/info: MLflow's agent metadata.
* GET  /agent/config: which environment, Genie space and identity this App runs with.

Identity: Databricks injects the **App SPN**'s credentials. They are used only to read the
**runtime SPN**'s client id and secret from the two Unity Catalog secrets; the process then switches
to the runtime SPN, so the LLM, Genie, Lakebase and trace writes all run as that SPN
(see recipe_curator.app_permissions for the grants each one needs).
"""

import asyncio
import os
import threading
from collections.abc import AsyncGenerator
from dataclasses import asdict, dataclass

import mlflow
import uvicorn
from databricks.sdk import WorkspaceClient
from loguru import logger
from mlflow.genai.agent_server import AgentServer, invoke, stream
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse, ResponsesAgentStreamEvent

from recipe_curator.agent import RecipeAgent, get_agent_version
from recipe_curator.app_permissions import CLIENT_ID_KEY, CLIENT_SECRET_KEY, read_uc_secret
from recipe_curator.config import ProjectConfig, load_config
from recipe_curator.http_metrics import setup_http_metrics

ENV_VAR = "RECIPE_CURATOR_ENV"
GENIE_SPACE_VAR = "GENIE_SPACE_ID"


@dataclass(frozen=True)
class AppRuntime:
    """What the running App is configured with; served at /agent/config."""

    env: str
    genie_space_id: str
    catalog: str
    schema: str
    experiment_path: str
    runtime_spn_client_id: str
    app_name: str
    agent_version: str


server = AgentServer(agent_type="ResponsesAgent")
app = server.app
# Request-duration histogram to app_otel_metrics; a no-op without App telemetry (lecture 6).
setup_http_metrics(app)

_cfg: ProjectConfig | None = None
_runtime: AppRuntime | None = None
_agent: RecipeAgent | None = None
_agent_lock = threading.Lock()


def load_app_config() -> ProjectConfig:
    """Read the environment and Genie space the bundle set on the App, and load project_config.yml."""
    env = os.environ.get(ENV_VAR, "")
    if env not in ("dev", "acc", "prd"):
        raise RuntimeError(f"{ENV_VAR} must be dev, acc or prd, got {env!r}")
    genie_space_id = os.environ.get(GENIE_SPACE_VAR, "")
    if not genie_space_id:
        raise RuntimeError(f"{GENIE_SPACE_VAR} is not set")
    # Apps run from the root of the uploaded source, where project_config.yml lives.
    return load_config("project_config.yml", env).model_copy(update={"genie_space_id": genie_space_id})


def switch_to_runtime_spn(cfg: ProjectConfig) -> str:
    """Read the runtime SPN's credentials as the App SPN, then make the process use them."""
    app_spn = WorkspaceClient()  # the App SPN, from the credentials Databricks injects
    client_id = read_uc_secret(app_spn, cfg.catalog, cfg.schema, CLIENT_ID_KEY)
    client_secret = read_uc_secret(app_spn, cfg.catalog, cfg.schema, CLIENT_SECRET_KEY)
    os.environ["DATABRICKS_HOST"] = app_spn.config.host
    os.environ["DATABRICKS_CLIENT_ID"] = client_id
    os.environ["DATABRICKS_CLIENT_SECRET"] = client_secret
    # LakebaseMemory prefers these names; set them to the same SPN.
    os.environ["LAKEBASE_SP_CLIENT_ID"] = client_id
    os.environ["LAKEBASE_SP_CLIENT_SECRET"] = client_secret
    os.environ["LAKEBASE_SP_HOST"] = app_spn.config.host
    return client_id


def configure() -> AppRuntime:
    """One-time process setup: config, identity and MLflow experiment (traces go to UC tables)."""
    global _cfg, _runtime
    cfg = load_app_config()
    client_id = switch_to_runtime_spn(cfg)
    os.environ.setdefault("MLFLOW_TRACKING_URI", "databricks")
    os.environ.setdefault("MLFLOW_TRACING_SQL_WAREHOUSE_ID", cfg.warehouse_id)
    mlflow.set_experiment(cfg.experiment_name)
    _cfg = cfg
    _runtime = AppRuntime(
        env=os.environ[ENV_VAR],
        genie_space_id=cfg.genie_space_id or "",
        catalog=cfg.catalog,
        schema=cfg.schema,
        experiment_path=cfg.experiment_path,
        runtime_spn_client_id=client_id,
        app_name=os.environ.get("DATABRICKS_APP_NAME", "local"),
        agent_version=get_agent_version(),
    )
    logger.info(f"App configured: {_runtime}")
    return _runtime


def get_agent() -> RecipeAgent:
    """Build the agent once (MCP tool discovery and Lakebase take a few seconds)."""
    global _agent
    with _agent_lock:
        if _agent is None:
            if _cfg is None or _runtime is None:
                raise RuntimeError("configure() has not run")
            _agent = RecipeAgent(
                llm_endpoint=_cfg.llm_endpoint,
                system_prompt=_cfg.system_prompt,
                catalog=_cfg.catalog,
                schema=_cfg.schema,
                genie_space_id=_cfg.genie_space_id,
                lakebase_instance=_cfg.lakebase_instance,
                embedding_endpoint=_cfg.embedding_endpoint,
                env=_runtime.env,
            )
            logger.info(f"Agent ready with tools: {list(_agent._tools_dict)}")
        return _agent


# The agent is synchronous (and uses asyncio.run internally), so it runs in a worker thread:
# the event loop stays free, and asyncio.to_thread copies the MLflow span context along.
@invoke()
async def handle_invoke(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Answer one request."""
    agent = await asyncio.to_thread(get_agent)
    return await asyncio.to_thread(agent.predict, request)


@stream()
async def handle_stream(request: ResponsesAgentRequest) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Answer one request as output-item events."""
    agent = await asyncio.to_thread(get_agent)
    events = await asyncio.to_thread(lambda: list(agent.predict_stream(request)))
    for event in events:
        yield event


@app.get("/agent/config")
async def agent_config() -> dict:
    """Report the environment, Genie space and acting SPN this App runs with, and its tools."""
    if _runtime is None:
        return {"configured": False}
    tools = list(_agent._tools_dict) if _agent is not None else None
    return {"configured": True, **asdict(_runtime), "tools": tools}


def _warm_up() -> None:
    try:
        get_agent()
    except Exception:  # noqa: BLE001 - logged; the first request retries
        logger.exception("Agent warm-up failed; the first request will retry")


def main() -> None:
    """Configure the process, start building the agent, and serve on the App's port."""
    configure()
    threading.Thread(target=_warm_up, daemon=True).start()
    port = int(os.environ.get("DATABRICKS_APP_PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, loop="asyncio")  # noqa: S104 - Apps proxy in front


if __name__ == "__main__":
    main()
