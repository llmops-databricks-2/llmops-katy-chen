"""The App's configuration and permission helpers, without a workspace."""

from pathlib import Path
from typing import Any

import pytest

from recipe_curator import app
from recipe_curator.app_permissions import grant_app_secret_access, read_uc_secret

ROOT = Path(__file__).resolve().parents[1]


class FakeApiClient:
    """Records REST calls and returns a canned response."""

    def __init__(self, response: dict | None = None) -> None:
        self.calls: list[tuple[str, str, dict[str, Any]]] = []
        self.response = response or {}

    def do(self, method: str, path: str, **kwargs: Any) -> dict:  # noqa: ANN401
        """Record one call."""
        self.calls.append((method, path, kwargs))
        return self.response


class FakeWorkspace:
    """Just enough of WorkspaceClient for the helpers under test."""

    def __init__(self, response: dict | None = None) -> None:
        self.api_client = FakeApiClient(response)


def test_load_app_config_uses_target_and_genie_space(monkeypatch: pytest.MonkeyPatch) -> None:
    """The App takes its catalog from RECIPE_CURATOR_ENV and its Genie space from GENIE_SPACE_ID."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv(app.ENV_VAR, "acc")
    monkeypatch.setenv(app.GENIE_SPACE_VAR, "space-123")
    cfg = app.load_app_config()
    assert cfg.catalog == "llmops_acc"
    assert cfg.genie_space_id == "space-123"


@pytest.mark.parametrize(("env", "space"), [("", "space-123"), ("test", "space-123"), ("dev", "")])
def test_load_app_config_rejects_missing_settings(monkeypatch: pytest.MonkeyPatch, env: str, space: str) -> None:
    """A wrong environment or a missing Genie space stops the App at startup."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv(app.ENV_VAR, env)
    monkeypatch.setenv(app.GENIE_SPACE_VAR, space)
    with pytest.raises(RuntimeError):
        app.load_app_config()


def test_app_spn_gets_only_the_two_secrets_and_their_parents() -> None:
    """READ_SECRET on both credential secrets, USE on catalog and schema, nothing more."""
    w = FakeWorkspace()
    grant_app_secret_access(w, "llmops_dev", "katy_chen", "app-spn")
    grants = [(path.rsplit("/permissions/", 1)[1], kw["body"]["changes"]) for _, path, kw in w.api_client.calls]
    assert grants == [
        ("catalog/llmops_dev", [{"principal": "app-spn", "add": ["USE_CATALOG"]}]),
        ("schema/llmops_dev.katy_chen", [{"principal": "app-spn", "add": ["USE_SCHEMA"]}]),
        ("secret/llmops_dev.katy_chen.databricks_client_id", [{"principal": "app-spn", "add": ["READ_SECRET"]}]),
        ("secret/llmops_dev.katy_chen.databricks_client_secret", [{"principal": "app-spn", "add": ["READ_SECRET"]}]),
    ]
    assert all(method == "PATCH" for method, _, _ in w.api_client.calls)


def test_read_uc_secret_requests_the_value() -> None:
    """The value is only returned with include_value=true."""
    w = FakeWorkspace({"effective_value": "the-value"})
    assert read_uc_secret(w, "c", "s", "k") == "the-value"
    method, path, kwargs = w.api_client.calls[0]
    assert (method, path, kwargs["query"]) == ("GET", "/api/2.1/unity-catalog/secrets/c.s.k", {"include_value": "true"})


def test_read_uc_secret_without_read_secret_fails_clearly() -> None:
    """Without READ_SECRET the API returns metadata only."""
    with pytest.raises(PermissionError):
        read_uc_secret(FakeWorkspace({"full_name": "c.s.k"}), "c", "s", "k")


def test_server_exposes_responses_and_config() -> None:
    """The App serves the Responses API and reports its configuration (unconfigured here)."""
    from fastapi.testclient import TestClient

    paths = {route.path for route in app.app.routes}
    assert {"/responses", "/invocations", "/agent/config", "/agent/info"} <= paths
    assert TestClient(app.app).get("/agent/config").json() == {"configured": False}
