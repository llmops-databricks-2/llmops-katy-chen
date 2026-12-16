"""Permissions for the agent App: two service principals, two sets of grants.

* The **App SPN** is created by Databricks with the App. It only needs to *read the runtime
  SPN's credentials*: READ_SECRET on the two UC secrets plus USE CATALOG / USE SCHEMA to reach
  them. Its only table access is writing its own telemetry tables (`app_otel_*`), because the
  platform exports App logs and metrics as the App SPN.
* The **runtime (acting) SPN** is the course-provisioned SPN whose client id and secret live in
  those UC secrets. The App switches to it at startup, so every LLM, Genie, Lakebase and MLflow
  call runs as this SPN. It needs explicit access to the UC trace tables and the experiment,
  and CAN_RUN on the Genie space each bundle target deploys.

Grants go through the UC permissions REST API rather than `w.grants.update`, because the SDK's
`Privilege` enum has no READ_SECRET, and rather than SQL, because SQL warehouses reject
`GRANT ... ON SECRET` (UC_SECRETS_NOT_ENABLED).
"""

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import TableType
from databricks.sdk.service.iam import AccessControlRequest, PermissionLevel
from databricks.sdk.service.ml import ExperimentAccessControlRequest, ExperimentPermissionLevel
from loguru import logger

CLIENT_ID_KEY = "databricks_client_id"
CLIENT_SECRET_KEY = "databricks_client_secret"
CREDENTIAL_SECRET_KEYS = (CLIENT_ID_KEY, CLIENT_SECRET_KEY)


def grant(w: WorkspaceClient, securable_type: str, full_name: str, principal: str, privileges: list[str]) -> None:
    """Add privileges on one UC securable to a principal (idempotent; existing grants are kept)."""
    w.api_client.do(
        "PATCH",
        f"/api/2.1/unity-catalog/permissions/{securable_type}/{full_name}",
        body={"changes": [{"principal": principal, "add": privileges}]},
    )
    logger.info(f"Granted {', '.join(privileges)} on {securable_type} {full_name} to {principal}")


def read_uc_secret(w: WorkspaceClient, catalog: str, schema: str, key: str) -> str:
    """Return the value of the UC secret catalog.schema.key (caller needs READ_SECRET on it)."""
    full_name = f"{catalog}.{schema}.{key}"
    response = w.api_client.do("GET", f"/api/2.1/unity-catalog/secrets/{full_name}", query={"include_value": "true"})
    value = response.get("effective_value")
    if not value:
        raise PermissionError(f"No value returned for UC secret {full_name}: READ_SECRET is missing")
    return value


def grant_app_secret_access(w: WorkspaceClient, catalog: str, schema: str, app_spn_client_id: str) -> None:
    """Let the App SPN read the two credential secrets, and nothing else."""
    grant(w, "catalog", catalog, app_spn_client_id, ["USE_CATALOG"])
    grant(w, "schema", f"{catalog}.{schema}", app_spn_client_id, ["USE_SCHEMA"])
    for key in CREDENTIAL_SECRET_KEYS:
        grant(w, "secret", f"{catalog}.{schema}.{key}", app_spn_client_id, ["READ_SECRET"])


APP_TELEMETRY_TABLES = ("app_otel_logs", "app_otel_metrics", "app_otel_spans")


def grant_app_telemetry_access(w: WorkspaceClient, catalog: str, schema: str, app_spn_client_id: str) -> list[str]:
    """Let the App SPN write its telemetry tables (the platform exports as the App's identity).

    Returns the tables granted; a table not created yet is skipped with a warning, and the next
    deploy's grants run covers it.
    """
    existing = {t.name for t in w.tables.list(catalog_name=catalog, schema_name=schema)}
    granted = []
    for name in APP_TELEMETRY_TABLES:
        if name not in existing:
            logger.warning(f"{catalog}.{schema}.{name} does not exist yet: skipped")
            continue
        grant(w, "table", f"{catalog}.{schema}.{name}", app_spn_client_id, ["SELECT", "MODIFY"])
        granted.append(name)
    return granted


def grant_runtime_trace_access(
    w: WorkspaceClient,
    catalog: str,
    schema: str,
    runtime_spn_client_id: str,
    table_prefix: str = "llmops",
    experiment_id: str | None = None,
) -> list[str]:
    """Give the acting SPN explicit access to the UC trace tables (and the experiment, if given).

    MLflow writes spans to `<prefix>_otel_*` tables: the SPN gets SELECT and MODIFY on tables and
    SELECT on views. Returns the names of the trace tables and views it was granted.
    """
    grant(w, "catalog", catalog, runtime_spn_client_id, ["USE_CATALOG"])
    grant(w, "schema", f"{catalog}.{schema}", runtime_spn_client_id, ["USE_SCHEMA"])

    granted = []
    for table in w.tables.list(catalog_name=catalog, schema_name=schema):
        if not table.name.startswith(f"{table_prefix}_otel_"):
            continue
        privileges = ["SELECT"] if table.table_type == TableType.VIEW else ["SELECT", "MODIFY"]
        grant(w, "table", table.full_name, runtime_spn_client_id, privileges)
        granted.append(table.name)
    if not granted:
        raise RuntimeError(
            f"No {table_prefix}_otel_* trace tables in {catalog}.{schema}: create the experiment with a "
            "Unity Catalog trace location first (notebooks/05_tracing.py or the app-grants job)."
        )

    if experiment_id:
        w.experiments.update_permissions(
            experiment_id,
            access_control_list=[
                ExperimentAccessControlRequest(
                    service_principal_name=runtime_spn_client_id,
                    permission_level=ExperimentPermissionLevel.CAN_EDIT,
                )
            ],
        )
        logger.info(f"Granted CAN_EDIT on experiment {experiment_id} to {runtime_spn_client_id}")
    return granted


def grant_runtime_genie_access(w: WorkspaceClient, genie_space_id: str, runtime_spn_client_id: str) -> None:
    """Let the acting SPN query the Genie space (each bundle target deploys its own space)."""
    w.permissions.update(
        "genie",
        genie_space_id,
        access_control_list=[
            AccessControlRequest(service_principal_name=runtime_spn_client_id, permission_level=PermissionLevel.CAN_RUN)
        ],
    )
    logger.info(f"Granted CAN_RUN on Genie space {genie_space_id} to {runtime_spn_client_id}")
