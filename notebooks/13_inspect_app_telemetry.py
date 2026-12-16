# Databricks notebook source
# MAGIC %md
# MAGIC # 13 · Inspect App telemetry next to trace feedback
# MAGIC
# MAGIC Lecture 6, exercise step 4. Read-only queries over two separate streams:
# MAGIC
# MAGIC | Stream | Tables | Written by |
# MAGIC |---|---|---|
# MAGIC | App telemetry | `app_otel_logs`, `app_otel_metrics` | the platform's collector (`telemetry_export_destinations`) and `recipe_curator.http_metrics` |
# MAGIC | MLflow traces | `llmops_otel_spans`, `llmops_otel_annotations` | the agent (`mlflow` tracing) and `11_monitor_traces.py` (feedback) |
# MAGIC
# MAGIC Logs and traces can hold user questions and answers: check who can read the output before sharing it.

# COMMAND ----------

from recipe_curator.config import load_config

dbutils.widgets.text("env", "dev")
dbutils.widgets.text("app_name", "")
dbutils.widgets.text("hours", "24")
env = dbutils.widgets.get("env")
app_name = dbutils.widgets.get("app_name") or f"recipe-agent-katy-chen-{env}"
hours = int(dbutils.widgets.get("hours"))
cfg = load_config("../project_config.yml", env)

schema = f"`{cfg.catalog}`.`{cfg.schema}`"
logs, metrics = f"{schema}.`app_otel_logs`", f"{schema}.`app_otel_metrics`"
spans = f"{schema}.`{cfg.trace_table_prefix}_otel_spans`"
annotations = f"{schema}.`{cfg.trace_table_prefix}_otel_annotations`"
params = {"app_name": app_name, "hours": hours}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. App and platform log lines
# MAGIC
# MAGIC Build output, the App's own (loguru) lines and HTTP access lines share this table. The body
# MAGIC tells them apart.

# COMMAND ----------

display(
    spark.sql(
        f"""
        SELECT time, severity_text, body
        FROM {logs}
        WHERE service_name = :app_name AND time > current_timestamp() - make_interval(0, 0, 0, 0, :hours)
        ORDER BY time DESC
        LIMIT 100
        """,
        args=params,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Lines about agent requests
# MAGIC
# MAGIC One request can show up as both an App-server line and a proxy-format line, so this is for
# MAGIC reading, not counting.

# COMMAND ----------

display(
    spark.sql(
        f"""
        SELECT time, severity_text, body
        FROM {logs}
        WHERE service_name = :app_name AND time > current_timestamp() - make_interval(0, 0, 0, 0, :hours)
          AND try_cast(body AS STRING) LIKE '%POST /responses%'
        ORDER BY time DESC
        LIMIT 100
        """,
        args=params,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Errors: by severity, and by HTTP status
# MAGIC
# MAGIC Severity is not the HTTP status: a 5xx access line can have severity `UNKNOWN` or `INFO`.

# COMMAND ----------

display(
    spark.sql(
        f"""
        SELECT time, severity_text, body,
               upper(severity_text) IN ('ERROR', 'FATAL') AS error_severity,
               try_cast(body AS STRING) RLIKE 'HTTP/[0-9.]+" 5[0-9][0-9] ' AS http_5xx_line
        FROM {logs}
        WHERE service_name = :app_name AND time > current_timestamp() - make_interval(0, 0, 0, 0, :hours)
          AND (upper(severity_text) IN ('ERROR', 'FATAL')
               OR try_cast(body AS STRING) RLIKE 'HTTP/[0-9.]+" 5[0-9][0-9] ')
        ORDER BY time DESC
        LIMIT 100
        """,
        args=params,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. App-side HTTP metrics
# MAGIC
# MAGIC Delta histograms: `count` is requests per export interval, `sum / count` the mean duration.
# MAGIC Only requests that entered the App process are here.

# COMMAND ----------

display(
    spark.sql(
        f"""
        SELECT try_cast(histogram.attributes:['http.route'] AS STRING) AS route,
               try_cast(histogram.attributes:['http.request.method'] AS STRING) AS method,
               try_cast(histogram.attributes:['http.response.status_code'] AS INT) AS status,
               SUM(histogram.count) AS requests,
               SUM(histogram.sum) / NULLIF(SUM(histogram.count), 0) AS avg_duration_seconds,
               MAX(time) AS latest
        FROM {metrics}
        WHERE service_name = :app_name AND name = 'app.http.request.duration'
          AND time > current_timestamp() - make_interval(0, 0, 0, 0, :hours)
        GROUP BY 1, 2, 3
        ORDER BY latest DESC
        """,
        args=params,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Three counts of the same traffic
# MAGIC
# MAGIC Requests to `/responses` per hour, seen by each source. They should be close, not equal:
# MAGIC
# MAGIC - **metrics** miss requests that never reached the process (proxy 502 during a redeploy, App
# MAGIC   down) and the last interval of a killed process;
# MAGIC - **log lines** are double-counted (App-server + proxy line) and can be dropped under load;
# MAGIC - **traces** miss requests that failed before the agent's root span started (auth, bad
# MAGIC   payload) and include only the agent's view, not the HTTP status.

# COMMAND ----------

display(
    spark.sql(
        f"""
        WITH metric_counts AS (
            SELECT date_trunc('HOUR', time) AS hour, SUM(histogram.count) AS metric_requests,
                   SUM(CASE WHEN try_cast(histogram.attributes:['http.response.status_code'] AS INT) >= 500
                            THEN histogram.count ELSE 0 END) AS metric_5xx
            FROM {metrics}
            WHERE service_name = :app_name AND name = 'app.http.request.duration'
              AND try_cast(histogram.attributes:['http.route'] AS STRING) = '/responses'
              AND time > current_timestamp() - make_interval(0, 0, 0, 0, :hours)
            GROUP BY 1
        ),
        log_counts AS (
            SELECT date_trunc('HOUR', time) AS hour, COUNT(*) AS log_lines
            FROM {logs}
            WHERE service_name = :app_name AND try_cast(body AS STRING) LIKE '%POST /responses%'
              AND time > current_timestamp() - make_interval(0, 0, 0, 0, :hours)
            GROUP BY 1
        ),
        trace_counts AS (
            SELECT date_trunc('HOUR', root.time) AS hour, COUNT(*) AS traces,
                   SUM(CASE WHEN root.status.code IN ('ERROR', 'STATUS_CODE_ERROR') THEN 1 ELSE 0 END) AS trace_errors
            FROM {spans} root
            WHERE root.parent_span_id IS NULL
              AND root.time > current_timestamp() - make_interval(0, 0, 0, 0, :hours)
              AND EXISTS (
                  SELECT 1 FROM {annotations} tag
                  WHERE tag.target_type = 'TRACE' AND tag.target_id = root.trace_id
                    AND tag.annotation_type = 'TAG' AND tag.name = 'deployment_name'
                    AND try_cast(tag.value AS STRING) = :app_name AND tag.deleted_at IS NULL
              )
            GROUP BY 1
        )
        SELECT hour, metric_requests, metric_5xx, log_lines, traces, trace_errors
        FROM metric_counts FULL OUTER JOIN log_counts USING (hour) FULL OUTER JOIN trace_counts USING (hour)
        ORDER BY hour DESC
        """,
        args=params,
    )
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Scorer feedback on the App's traces
# MAGIC
# MAGIC Quality lives only here: a 200 response with a wrong cooking time looks healthy in every
# MAGIC query above.

# COMMAND ----------

display(
    spark.sql(
        f"""
        SELECT f.name, try_cast(f.value AS STRING) AS value, COUNT(*) AS assessments, MAX(f.created_at) AS latest
        FROM {annotations} f
        WHERE f.target_type = 'TRACE' AND f.annotation_type = 'FEEDBACK' AND f.deleted_at IS NULL
          AND EXISTS (
              SELECT 1 FROM {annotations} tag
              WHERE tag.target_type = 'TRACE' AND tag.target_id = f.target_id
                AND tag.annotation_type = 'TAG' AND tag.name = 'deployment_name'
                AND try_cast(tag.value AS STRING) = :app_name AND tag.deleted_at IS NULL
          )
        GROUP BY ALL
        ORDER BY latest DESC
        """,
        args={"app_name": app_name},
    )
)
