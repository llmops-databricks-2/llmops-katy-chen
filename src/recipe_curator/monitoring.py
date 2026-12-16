"""The live monitoring view over the App's MLflow traces (lecture 6).

`recipe_agent_monitoring_live` is a SQL view, not a copy: every query reads the current
`<prefix>_otel_spans` and `<prefix>_otel_annotations` tables. One row per App trace:

| Column | From |
|---|---|
| `request_time`, `latency_seconds`, `span_count`, `has_error` | all spans of the trace |
| `llm_call_count`, `total_tokens` | `call_llm` spans and their `mlflow.chat.tokenUsage` attribute |
| `tool_call_count` | spans of type TOOL (the agent names each after its tool) |
| `agent_version`, `git_sha` | trace tags written by the agent |
| one column per scorer | latest valid feedback: 1 = pass/yes/true, 0 = fail/no/false, NULL = not assessed |

NULL is not a failure: LLM scores exist only on the sampled traces, and `durations_from_tools`
only on answers that state a time.
"""

from recipe_curator.evaluation import PRODUCTION_SCORERS

VIEW_NAME = "recipe_agent_monitoring_live"


def _score_column(name: str) -> str:
    return (
        f"MAX(CASE WHEN name = '{name}' THEN CASE lower(score) "
        "WHEN 'true' THEN 1 WHEN 'pass' THEN 1 WHEN 'yes' THEN 1 "
        f"WHEN 'false' THEN 0 WHEN 'fail' THEN 0 WHEN 'no' THEN 0 END END) AS {name}"
    )


def monitoring_view_sql(catalog: str, schema: str, table_prefix: str, app_name: str) -> str:
    """CREATE OR REPLACE VIEW statement for the App's live monitoring view."""
    if not app_name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"Unexpected App name {app_name!r}")
    spans = f"`{catalog}`.`{schema}`.`{table_prefix}_otel_spans`"
    annotations = f"`{catalog}`.`{schema}`.`{table_prefix}_otel_annotations`"
    scorer_list = ", ".join(f"'{name}'" for name in PRODUCTION_SCORERS)
    score_columns = ",\n            ".join(_score_column(name) for name in PRODUCTION_SCORERS)
    score_select = ", ".join(f"f.{name}" for name in PRODUCTION_SCORERS)
    return f"""
CREATE OR REPLACE VIEW `{catalog}`.`{schema}`.`{VIEW_NAME}`
COMMENT 'One row per {app_name} trace: span metrics and latest scorer feedback (live over {table_prefix}_otel_*).'
AS
WITH app_traces AS (
    SELECT DISTINCT target_id AS trace_id
    FROM {annotations}
    WHERE target_type = 'TRACE' AND annotation_type = 'TAG' AND name = 'deployment_name'
      AND try_cast(value AS STRING) = '{app_name}' AND deleted_at IS NULL
),
trace_tags AS (
    SELECT target_id AS trace_id,
        MAX(CASE WHEN name = 'agent_version' THEN try_cast(value AS STRING) END) AS agent_version,
        MAX(CASE WHEN name = 'git_sha' THEN try_cast(value AS STRING) END) AS git_sha
    FROM {annotations}
    WHERE target_type = 'TRACE' AND annotation_type = 'TAG' AND deleted_at IS NULL
      AND name IN ('agent_version', 'git_sha')
    GROUP BY target_id
),
span_metrics AS (
    SELECT s.trace_id,
        MIN(s.time) AS request_time,
        (MAX(s.end_time_unix_nano) - MIN(s.start_time_unix_nano)) / 1e9 AS latency_seconds,
        COUNT(*) AS span_count,
        NULLIF(SUM(CASE WHEN s.name = 'call_llm' THEN 1 ELSE 0 END), 0) AS llm_call_count,
        SUM(CASE WHEN upper(try_cast(s.attributes:['mlflow.spanType'] AS STRING)) LIKE '%TOOL%' THEN 1 ELSE 0 END)
            AS tool_call_count,
        SUM(try_cast(try_parse_json(try_cast(s.attributes:['mlflow.chat.tokenUsage'] AS STRING)):total_tokens AS BIGINT))
            AS total_tokens,
        MAX(CASE WHEN s.status.code IN ('ERROR', 'STATUS_CODE_ERROR') THEN 1 ELSE 0 END) AS has_error
    FROM {spans} s INNER JOIN app_traces a ON s.trace_id = a.trace_id
    GROUP BY s.trace_id
),
ranked_feedback AS (
    SELECT target_id AS trace_id, name, try_cast(value AS STRING) AS score,
        ROW_NUMBER() OVER (
            PARTITION BY target_id, name
            ORDER BY updated_at DESC NULLS LAST, created_at DESC, annotation_id DESC
        ) AS rn
    FROM {annotations}
    WHERE target_type = 'TRACE' AND annotation_type = 'FEEDBACK' AND name IN ({scorer_list})
      AND deleted_at IS NULL AND coalesce(try_cast(metadata:['mlflow.valid'] AS BOOLEAN), true)
),
scores AS (
    SELECT trace_id,
            {score_columns}
    FROM ranked_feedback WHERE rn = 1 GROUP BY trace_id
)
SELECT s.*, t.agent_version, t.git_sha, {score_select}
FROM span_metrics s
LEFT JOIN trace_tags t ON s.trace_id = t.trace_id
LEFT JOIN scores f ON s.trace_id = f.trace_id
"""
