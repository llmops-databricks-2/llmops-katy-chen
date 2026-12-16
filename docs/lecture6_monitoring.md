# Lecture 6: monitoring the recipe agent in production

How the lecture 6 hands-on exercise maps onto this repository, and the answers to steps 4 and 5.

## Run it

```bash
databricks bundle deploy -t dev                              # App telemetry, jobs, view (on deploy), dashboard
databricks bundle run recipe-agent -t dev                    # redeploy the App so telemetry and HTTP metrics start
databricks bundle run monitoring-propagate-traces -t dev     # step 1: 10 requests -> 10 traces
databricks bundle run monitoring-evaluate-traces -t dev      # step 2: score the new traces
```

Then open the `recipe-agent-monitoring-katy-chen-dev` dashboard (step 3) and run
`notebooks/13_inspect_app_telemetry.py` (step 4). Nothing is scheduled: App calls, LLM judges and
telemetry ingestion all cost money. Stop the App when you're done:
`databricks apps stop recipe-agent-katy-chen-dev`.

| Step | Where |
|---|---|
| 1 · Generate traces | `notebooks/10_propagate_traces.py`, job `monitoring-propagate-traces` |
| 2 · Evaluate new traces | `notebooks/11_monitor_traces.py`, job `monitoring-evaluate-traces`; scorers in `recipe_curator.evaluation` |
| 3 · Dashboard | view `recipe_agent_monitoring_live` (`notebooks/12_monitoring_view.py`, `recipe_curator.monitoring`); `dashboards/recipe_agent_monitoring.lvdash.json` |
| 4 · Operational telemetry | `telemetry_export_destinations` in `resources/agent_app.yml`, `recipe_curator.http_metrics`, `notebooks/13_inspect_app_telemetry.py` |
| 5 · Review and improve | `durations_from_tools` scorer, review workflow below |

### Differences from the course's arXiv code

- **Tool spans** carry the tool's name (`search_recipes`, `…__get_recipe_cooking_time`, Genie tools),
  not `execute_tool`, so the view counts spans of type TOOL.
- **`call_llm` spans exist** in this agent, so `llm_call_count` and `total_tokens` have values.
- **`MLFLOW_ENABLE_OTLP_EXPORTER=false` on the App.** App telemetry sets
  `OTEL_EXPORTER_OTLP_ENDPOINT`. Without this override, MLflow 3 sends the agent's traces to that
  collector *instead of* the experiment, and the `llmops_otel_*` tables the monitoring reads stop
  getting new App traces.
- **The App SPN gets `SELECT, MODIFY` on `app_otel_*`** (`08_app_grants.py`), because the platform
  exports telemetry as the App's identity.

## Step 4: what each signal can miss

| Signal | Sees | Misses |
|---|---|---|
| MLflow traces + feedback | What the agent did: tools, LLM calls, latency inside `predict`, scorer results | Requests that fail before the agent's root span (auth, bad payload, App not running); the HTTP status; unsampled traces for LLM scores |
| App HTTP metrics (`app.http.request.duration`) | Every request that entered the App process, with route, status and duration | Proxy rejections, 502s during a redeploy, network/DNS failures, an App that is down; the last export interval if the process is killed. Nothing about answer quality. |
| App log lines | Build, startup and App errors, HTTP access lines | Not a counter: one request can appear twice (App server + proxy) and lines can be dropped under load. Severity is not the HTTP status. |
| (Not built) external health probe | Whether an outside caller can reach the App at all | Whether a real request gets a correct answer |

The key gap: **a wrong answer with status 200 looks healthy in every operational signal.** Only
trace feedback (and people) see quality. The reverse also holds: an outage produces *no* traces and
*no* metrics. A silent dashboard is not a healthy one, which is why the lecture adds an
independent probe.

## Step 5: a quality problem the current scorers don't catch

**Problem.** The tool instructions tell the agent to use `get_recipe_cooking_time` for timing
questions and not add up times itself. The offline eval set (`06_evaluation.py`) shows the two
ways it fails anyway: it reports prep + cook (65 min) instead of the table's total (135 min), or it
invents an estimate for a recipe that has no times (Apple-Cranberry Crostada). In production there
are no expectations, so `total_time_correct` can't run. The lecture's scorers (word count, tone)
would pass both answers.

**Check (implemented): `durations_from_tools`, tier 1, every trace.** It parses every duration in
the final answer and requires each one to appear in some TOOL span output (a text time like
"1 hrs 15 mins" or integer minutes like `"total_minutes": 135`). A time the model computed or
invented is not in any tool output, so it fails. It needs no ground truth and no LLM, so it runs on
every trace. Limits: it returns no assessment when the answer states no time, and a tool number that
happens to equal a wrong answer slips through. It's a screen, not proof.

**Human review workflow.** Every week, a reviewer reads:

1. every trace where `durations_from_tools = 0`, to confirm a real error or fix the check;
2. a random 10 of the traces where it passed, to estimate how many errors it misses;
3. every trace where an LLM guideline failed.

Confirmed failures become new rows in `eval_cases.py`, so the offline eval (and CI) catches them
before the next release. The dashboard's trace table links each `trace_id` to the experiment for
this review.

## Observations (fill in after running)

- Requests sent / traces seen / scored:
- LLM sample size in the first batch (it may be 0 at 10%):
- `durations_from_tools` failures and what they were:
- Metric vs log vs trace counts in notebook 13, section 5:
- One question about production behaviour:
