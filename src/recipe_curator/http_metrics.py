"""App-side HTTP metrics: one OpenTelemetry histogram of request durations.

When the App has telemetry export configured (`telemetry_export_destinations` in
resources/agent_app.yml), Databricks sets `OTEL_EXPORTER_OTLP_ENDPOINT` (a local gRPC collector),
`OTEL_SERVICE_NAME` (the App name) and `OTEL_RESOURCE_ATTRIBUTES`, and the collector writes what it
receives to `<catalog>.<schema>.app_otel_metrics`.

Every request that reaches the App is recorded in `app.http.request.duration` (seconds) with its
route template, method and response status. The exporter sends delta histograms, so per row
`histogram.count` is the number of requests in that interval and `sum / count` is the mean duration.

Coverage: only requests that enter this process. A proxy rejection, a network failure or an App that
is not running produces nothing here; the trace alert and an external probe cover those.
"""

import os
import time
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from loguru import logger
from opentelemetry.metrics import Histogram, Meter

METRIC_NAME = "app.http.request.duration"
EXPORT_INTERVAL_MS = 30_000

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def route_of(scope: Scope) -> str:
    """Route template of a request ("/responses"), never the raw path, to keep attributes bounded."""
    route = scope.get("route")
    return getattr(route, "path", None) or "unmatched"


class HttpMetricsMiddleware:
    """Pure ASGI middleware (streaming responses pass through untouched) that times each request."""

    def __init__(self, app: ASGIApp, duration: Histogram) -> None:
        self.app = app
        self.duration = duration

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Run the request and record its duration once it finishes or fails."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        status: int | None = None

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
            await send(message)

        start = time.perf_counter()
        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            status = status or 500  # failed before a status was sent
            raise
        finally:
            self.duration.record(
                time.perf_counter() - start,
                {
                    "http.route": route_of(scope),
                    "http.request.method": scope.get("method", ""),
                    "http.response.status_code": status or 500,
                },
            )


def create_duration_histogram(meter: Meter) -> Histogram:
    """Create the request-duration histogram on any meter (tests pass one with an in-memory reader)."""
    return meter.create_histogram(METRIC_NAME, unit="s", description="Duration of HTTP requests handled by the App")


def setup_http_metrics(app: Any) -> bool:  # noqa: ANN401 - a FastAPI/Starlette app
    """Add the middleware and an OTLP gRPC metric exporter if the App exports telemetry.

    Returns False (and changes nothing) when OTEL_EXPORTER_OTLP_ENDPOINT is unset, e.g. locally.
    """
    if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        logger.info("OTEL_EXPORTER_OTLP_ENDPOINT not set: HTTP metrics disabled")
        return False

    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.metrics import Histogram as SdkHistogram
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import AggregationTemporality, PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource

    # Reads endpoint and protocol from the OTEL_* variables; an http:// endpoint means no TLS.
    exporter = OTLPMetricExporter(preferred_temporality={SdkHistogram: AggregationTemporality.DELTA})
    reader = PeriodicExportingMetricReader(exporter, export_interval_millis=EXPORT_INTERVAL_MS)
    # Resource.create() picks up OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES (app.name, ...).
    # shutdown_on_exit flushes the last interval at interpreter exit (a killed process loses it).
    # Not a FastAPI shutdown handler: Starlette 1.x removed add_event_handler / on_event.
    provider = MeterProvider(resource=Resource.create(), metric_readers=[reader], shutdown_on_exit=True)
    duration = create_duration_histogram(provider.get_meter("recipe_curator.http"))

    app.add_middleware(HttpMetricsMiddleware, duration=duration)
    logger.info(f"HTTP metrics: exporting {METRIC_NAME} every {EXPORT_INTERVAL_MS // 1000}s")
    return True
