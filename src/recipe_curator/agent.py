"""Recipe Curator agent: a traced MLflow ResponsesAgent with recipe tools and Lakebase memory.

Trace layout for one request (span type in brackets):

    predict [AGENT]                      <- root span from ResponsesAgent; trace tags + session metadata
    ├── memory_load [RETRIEVER]          <- earlier turns of the session
    ├── agent_loop [CHAIN]
    │   ├── call_llm [LLM]               <- one span per LLM turn, with token usage
    │   ├── <tool name> [TOOL]           <- search_recipes / cooking time / Genie
    │   └── call_llm [LLM] ...
    └── memory_save [CHAIN]
"""

import asyncio
import json
import os
from collections.abc import Generator
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any
from uuid import uuid4

import backoff
import mlflow
import nest_asyncio
import openai
from databricks.sdk import WorkspaceClient
from loguru import logger
from mlflow import MlflowClient
from mlflow.entities import SpanEvent, SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from openai import OpenAI

from recipe_curator.auth import get_gateway_token
from recipe_curator.config import ProjectConfig
from recipe_curator.mcp import ToolInfo, create_mcp_tools
from recipe_curator.memory import LakebaseMemory
from recipe_curator.vector_search import LakebasePgVectorManager

TOOL_INSTRUCTIONS = (
    "Use search_recipes to find recipes and cite the recipe names you used. "
    "Use the get_recipe_cooking_time tool for any question about how long a recipe takes; "
    "do not add up times yourself. "
    "Use the Genie tools for questions about the whole recipe collection, such as counts, "
    "rankings, averages or filtering by category, rating or servings. "
    "Use the earlier conversation to resolve follow-up questions such as 'that one'. "
    "If no recipe matches, say so."
)


def get_agent_version() -> str:
    """Version of the installed recipe-curator package (version.txt), or 'local'."""
    try:
        return version("recipe-curator")
    except PackageNotFoundError:
        return "local"


class RecipeAgent(ResponsesAgent):
    """Tool-calling recipe agent with MLflow tracing and Lakebase session memory."""

    def __init__(
        self,
        llm_endpoint: str,
        system_prompt: str,
        catalog: str,
        schema: str,
        genie_space_id: str | None = None,
        lakebase_instance: str | None = None,
        embedding_endpoint: str = "databricks-gte-large-en",
        lakebase_user: str | None = None,
        env: str | None = None,
    ) -> None:
        nest_asyncio.apply()

        self.system_prompt = f"{system_prompt} {TOOL_INSTRUCTIONS}"
        self.llm_endpoint = llm_endpoint
        self.env = env or os.getenv("ENV", "dev")
        self.workspace_client = WorkspaceClient()
        self.model_serving_client = OpenAI(
            api_key=get_gateway_token(self.workspace_client),
            base_url=f"{self.workspace_client.config.host}/ai-gateway/mlflow/v1",
        )

        self.memory: LakebaseMemory | None = None
        tools: list[ToolInfo] = []
        host = self.workspace_client.config.host

        if lakebase_instance:
            self.memory = LakebaseMemory(
                project_id=lakebase_instance,
                workspace=self.workspace_client,
                database_user=lakebase_user,
            )
            vector_store = LakebasePgVectorManager(
                catalog=catalog,
                schema=schema,
                lakebase_instance=lakebase_instance,
                embedding_model=embedding_endpoint,
                workspace=self.workspace_client,
                database_user=lakebase_user,
            )
            tools.append(self._search_recipes_tool(vector_store))

        # UC function (03/04 notebooks) and optional Genie space, both via managed MCP.
        mcp_urls = [f"{host}/api/2.0/mcp/functions/{catalog}/{schema}/get_recipe_cooking_time"]
        if genie_space_id:
            mcp_urls.append(f"{host}/api/2.0/mcp/genie/{genie_space_id}")
        for url in mcp_urls:
            try:
                tools.extend(asyncio.run(create_mcp_tools(w=self.workspace_client, url_list=[url])))
            except Exception as e:  # noqa: BLE001 - one missing MCP server should not break the agent
                logger.warning(f"Skipping MCP tools from {url}: {e}")

        self._tools_dict = {tool.name: tool for tool in tools}

    @staticmethod
    def _search_recipes_tool(vector_store: LakebasePgVectorManager) -> ToolInfo:
        def search_recipes(query: str, num_results: int = 5) -> str:
            num_results = max(1, min(int(num_results), 20))
            rows = vector_store.hybrid_search(query=query, num_results=num_results)
            return json.dumps(
                [
                    {
                        "recipe_name": row.get("recipe_name"),
                        "section": row.get("section"),
                        "rating": row.get("rating"),
                        "total_time": row.get("total_time"),
                        "servings": row.get("servings"),
                        "excerpt": (row.get("text") or "")[:300],
                        "score": round(float(row.get("score") or 0.0), 4),
                    }
                    for row in rows
                ],
                indent=2,
                default=str,
            )

        return ToolInfo(
            name="search_recipes",
            exec_fn=search_recipes,
            spec={
                "type": "function",
                "function": {
                    "name": "search_recipes",
                    "description": (
                        "Search the recipe collection with hybrid semantic and keyword search. "
                        "Use it to find recipes by dish, ingredient, technique or description."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "What to search for, e.g. 'easy apple dessert'"},
                            "num_results": {"type": "integer", "description": "Number of chunks, 1-20 (default 5)"},
                        },
                        "required": ["query"],
                    },
                },
            },
        )

    def get_tool_specs(self) -> list[dict]:
        """Return tool specifications for the Responses API."""
        return [
            {
                "type": "function",
                "name": tool_info.spec["function"]["name"],
                "description": tool_info.spec["function"].get("description", ""),
                "parameters": tool_info.spec["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for tool_info in self._tools_dict.values()
        ]

    def execute_tool(self, tool_name: str, args: dict) -> str:
        """Run one tool in a TOOL span named after the tool; errors go back to the LLM."""
        with mlflow.start_span(name=tool_name, span_type=SpanType.TOOL) as span:
            span.set_inputs(args)
            try:
                result = str(self._tools_dict[tool_name].exec_fn(**args))
            except Exception as e:  # noqa: BLE001 - let the LLM see the error, mark the span failed
                logger.exception(f"Tool {tool_name} failed")
                span.add_event(SpanEvent.from_exception(e))
                span.set_status("ERROR")
                result = f"Error: {e}"
            span.set_outputs(result)
            return result

    @backoff.on_exception(backoff.expo, openai.RateLimitError, max_tries=5)
    @mlflow.trace(span_type=SpanType.LLM, name="call_llm")
    def call_llm(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Call the LLM once and return one Responses output item (function call or message)."""
        response = self.model_serving_client.responses.create(
            model=self.llm_endpoint,
            input=messages,
            tools=self.get_tool_specs(),
            max_output_tokens=1024,
        )
        span = mlflow.get_current_active_span()
        if span is not None:
            attributes: dict[str, Any] = {"llm_endpoint": self.llm_endpoint}
            if response.usage:
                # MLflow sums this attribute over LLM spans into the trace's token usage.
                attributes["mlflow.chat.tokenUsage"] = {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            span.set_attributes(attributes)

        for item in response.output:
            if getattr(item, "type", None) != "function_call":
                continue
            call_id = getattr(item, "call_id", None) or getattr(item, "id", None) or str(uuid4())
            return self.create_function_call_item(id=call_id, call_id=call_id, name=item.name, arguments=item.arguments)

        return self.create_text_output_item(text=response.output_text or "", id=response.id or str(uuid4()))

    def handle_tool_call(self, tool_call: dict[str, Any], messages: list[dict[str, Any]]) -> ResponsesAgentStreamEvent:
        """Execute a tool call, append its output to the history and return it as an event."""
        args = json.loads(tool_call["arguments"] or "{}")
        result = self.execute_tool(tool_name=tool_call["name"], args=args)
        tool_call_output = self.create_function_call_output_item(tool_call["call_id"], result)
        messages.append(tool_call_output)
        return ResponsesAgentStreamEvent(type="response.output_item.done", item=tool_call_output)

    @mlflow.trace(span_type=SpanType.RETRIEVER, name="memory_load")
    def load_memory(self, session_id: str) -> list[dict[str, Any]]:
        """Load previous messages of the session from Lakebase."""
        return self.memory.load_messages(session_id) if self.memory else []

    @mlflow.trace(span_type=SpanType.CHAIN, name="memory_save")
    def save_memory(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Append this turn's messages to the session in Lakebase."""
        if self.memory:
            self.memory.save_messages(session_id, messages)

    @staticmethod
    def _extract_output_items(events: list[ResponsesAgentStreamEvent]) -> list[dict[str, Any]]:
        """Extract the Responses output items from completed stream events."""
        return [
            e.item if isinstance(e.item, dict) else e.item.model_dump()
            for e in events
            if e.type == "response.output_item.done"
        ]

    @mlflow.trace(span_type=SpanType.CHAIN, name="agent_loop")
    def call_and_run_tools(self, messages: list[dict[str, Any]], max_iter: int = 10) -> list[ResponsesAgentStreamEvent]:
        """Run the LLM <-> tool loop until the model answers or max_iter is reached."""
        events: list[ResponsesAgentStreamEvent] = []
        for _ in range(max_iter):
            last_msg = messages[-1]
            if last_msg.get("type") == "message" and last_msg.get("role") == "assistant":
                return events
            if last_msg.get("type") == "function_call":
                events.append(self.handle_tool_call(last_msg, messages))
            else:
                llm_output = self.call_llm(messages)
                messages.append(llm_output)
                events.append(ResponsesAgentStreamEvent(type="response.output_item.done", item=llm_output))

        events.append(
            ResponsesAgentStreamEvent(
                type="response.output_item.done",
                item=self.create_text_output_item("Max iterations reached. Stopping.", str(uuid4())),
            )
        )
        return events

    def _tag_trace(self, session_id: str | None, request_id: str | None, user_id: str | None) -> None:
        """Attach version tags and session/request metadata to the current trace."""
        metadata = {}
        if session_id:
            metadata["mlflow.trace.session"] = session_id
        if user_id:
            metadata["mlflow.trace.user"] = user_id
        mlflow.update_current_trace(
            tags={
                "env": self.env,
                "agent_version": get_agent_version(),
                "git_sha": os.getenv("GIT_SHA", "local"),
                "model_version": os.getenv("MODEL_VERSION", "local"),
                "deployment_name": os.getenv("DATABRICKS_APP_NAME", os.getenv("MODEL_SERVING_ENDPOINT_NAME", "local")),
                "llm_endpoint": self.llm_endpoint,
            },
            metadata=metadata,
            client_request_id=request_id,
        )

    # ResponsesAgent wraps predict and predict_stream in an AGENT root span itself, so they are
    # not decorated here; both share _respond so neither nests the other's root span.
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        """Answer a request (non-streaming)."""
        events = self._respond(request)
        return ResponsesAgentResponse(
            output=self._extract_output_items(events),
            custom_outputs=request.custom_inputs,
        )

    def predict_stream(self, request: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
        """Answer a request as a stream of output-item events."""
        yield from self._respond(request)

    def _respond(self, request: ResponsesAgentRequest) -> list[ResponsesAgentStreamEvent]:
        """Answer a request; custom_inputs may carry session_id, request_id and user_id."""
        custom = request.custom_inputs or {}
        session_id = custom.get("session_id")
        request_id = custom.get("request_id") or f"req-{uuid4().hex[:12]}"
        self._tag_trace(session_id, request_id, custom.get("user_id"))

        previous_messages = self.load_memory(session_id) if session_id and self.memory else []
        request_input = [i.model_dump() for i in request.input]
        messages = [{"role": "system", "content": self.system_prompt}, *previous_messages, *request_input]

        events = self.call_and_run_tools(messages)

        if session_id and self.memory:
            self.save_memory(session_id, request_input + self._extract_output_items(events))
        return events


def log_register_agent(
    cfg: ProjectConfig,
    git_sha: str,
    run_id: str,
    agent_code_path: str,
    model_name: str,
    evaluation_metrics: dict | None = None,
) -> mlflow.entities.model_registry.RegisteredModel:
    """Log the agent with MLflow and register it in Unity Catalog with alias 'latest-model'."""
    model_config = {
        "catalog": cfg.catalog,
        "schema": cfg.schema,
        "genie_space_id": cfg.genie_space_id,
        "system_prompt": cfg.system_prompt,
        "llm_endpoint": cfg.llm_endpoint,
        "embedding_endpoint": cfg.embedding_endpoint,
        "lakebase_instance": cfg.lakebase_instance,
    }
    test_request = {"input": [{"role": "user", "content": "Can you suggest a dessert with apples and cinnamon?"}]}

    mlflow.set_experiment(cfg.experiment_name)
    ts = datetime.now().strftime("%Y-%m-%d")
    with mlflow.start_run(run_name=f"recipe-agent-{ts}", tags={"git_sha": git_sha, "run_id": run_id}):
        model_info = mlflow.pyfunc.log_model(
            name="agent",
            python_model=agent_code_path,
            input_example=test_request,
            model_config=model_config,
        )
        if evaluation_metrics:
            mlflow.log_metrics(evaluation_metrics)

    logger.info(f"Registering model: {model_name}")
    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=model_name,
        env_pack="databricks_model_serving",
        tags={"git_sha": git_sha, "run_id": run_id},
    )
    logger.info(f"Registered version: {registered_model.version}")
    MlflowClient().set_registered_model_alias(name=model_name, alias="latest-model", version=registered_model.version)
    return registered_model
