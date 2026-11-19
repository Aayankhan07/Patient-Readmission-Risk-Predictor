"""Observability wiring: structured logs, request IDs, metrics, traces (P1 item 9).

Every request gets an ``X-Request-ID`` (accepted from the caller or generated)
and a trace id taken from a W3C ``traceparent`` header or the active
OpenTelemetry span. Both are attached to every log line emitted while handling
the request, so a log entry can be joined to a trace without grepping for
timestamps.

Prometheus metrics are exposed on ``/metrics`` for scraping. OpenTelemetry
export is opt-in: set ``OTEL_EXPORTER_OTLP_ENDPOINT`` to enable it.
"""

import json
import logging
import os
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware

REQUEST_ID: ContextVar[str] = ContextVar("request_id", default="-")
TRACE_ID: ContextVar[str] = ContextVar("trace_id", default="-")

_logging_configured = False
_request_logger = logging.getLogger("prrp.request")

HTTP_REQUESTS = Counter(
    "prrp_http_requests_total",
    "HTTP requests by method, route template and status.",
    ["method", "route", "status"],
)
HTTP_LATENCY = Histogram(
    "prrp_http_request_duration_seconds",
    "HTTP request latency by route template.",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
PREDICTIONS = Counter(
    "prrp_predictions_total",
    "Scored patients by risk tier.",
    ["tier", "mode"],
)
BATCH_ROWS = Counter(
    "prrp_batch_rows_total",
    "Batch rows by outcome.",
    ["outcome"],
)
CACHE_EVENTS = Counter(
    "prrp_cache_events_total",
    "Cache activity by backend and event.",
    ["backend", "event"],
)
EXPLANATION_CIRCUIT_OPEN = Gauge(
    "prrp_explanation_circuit_open",
    "1 when the explanation circuit breaker is open, 0 otherwise.",
)
MODEL_THRESHOLD = Gauge(
    "prrp_model_threshold",
    "Stored decision threshold of the served model.",
)
APP_INFO = Gauge(
    "prrp_app_info",
    "Static build information.",
    ["version", "auth_mode"],
)


class JsonFormatter(logging.Formatter):
    """One JSON object per log record, with request and trace correlation."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": REQUEST_ID.get(),
            "trace_id": TRACE_ID.get(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging() -> None:
    """Installs the JSON formatter on the root logger once."""
    global _logging_configured
    if _logging_configured:
        return

    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    # uvicorn installs its own handlers; make its records JSON too.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers = [handler]
        logger.propagate = False
    _logging_configured = True


def _trace_id_from_header(header: str | None) -> str | None:
    """Extracts the trace id from a W3C traceparent header."""
    if not header:
        return None
    parts = header.split("-")
    if len(parts) == 4 and len(parts[1]) == 32:
        return parts[1]
    return None


def _active_trace_id() -> str | None:
    try:
        from opentelemetry import trace

        span_context = trace.get_current_span().get_span_context()
        if span_context.is_valid:
            return format(span_context.trace_id, "032x")
    except Exception:
        return None
    return None


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Adds request/trace ids, records metrics and logs one line per request."""

    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        trace_id = (
            _trace_id_from_header(request.headers.get("traceparent"))
            or _active_trace_id()
            or "-"
        )
        request_token = REQUEST_ID.set(request_id)
        trace_token = TRACE_ID.set(trace_id)
        started = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            duration = time.perf_counter() - started
            route = _route_template(request)
            HTTP_REQUESTS.labels(request.method, route, "500").inc()
            HTTP_LATENCY.labels(request.method, route).observe(duration)
            _request_logger.exception(
                "request.failed",
                extra={
                    "fields": {
                        "method": request.method,
                        "path": request.url.path,
                        "duration_ms": round(duration * 1000, 2),
                    },
                },
            )
            REQUEST_ID.reset(request_token)
            TRACE_ID.reset(trace_token)
            raise

        duration = time.perf_counter() - started
        route = _route_template(request)
        HTTP_REQUESTS.labels(request.method, route, str(response.status_code)).inc()
        HTTP_LATENCY.labels(request.method, route).observe(duration)
        response.headers["x-request-id"] = request_id
        _request_logger.info(
            "request.completed",
            extra={
                "fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "route": route,
                    "status": response.status_code,
                    "duration_ms": round(duration * 1000, 2),
                },
            },
        )
        REQUEST_ID.reset(request_token)
        TRACE_ID.reset(trace_token)
        return response


def _route_template(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", None) or request.url.path


def setup_tracing(app: FastAPI) -> bool:
    """Instruments the app with OpenTelemetry when an OTLP endpoint is set.

    Returns True when tracing is active. Without an endpoint (the default) the
    app runs uninstrumented rather than emitting spans into a void.
    """
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return False

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:  # pragma: no cover - optional extra not installed
        logging.getLogger("prrp.tracing").warning(
            "OTEL_EXPORTER_OTLP_ENDPOINT is set but OpenTelemetry is not installed.",
        )
        return False

    provider = TracerProvider(
        resource=Resource.create(
            {
                "service.name": os.environ.get("OTEL_SERVICE_NAME", "prrp-api"),
                "deployment.environment": os.environ.get("ENVIRONMENT", "local"),
            },
        ),
    )
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)),
    )
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    logging.getLogger("prrp.tracing").info(
        "OpenTelemetry tracing enabled",
        extra={"fields": {"endpoint": endpoint}},
    )
    return True


def metrics_response() -> Response:
    """Returns the Prometheus exposition payload."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def record_model_metrics(threshold: float, version: str, auth_mode: str) -> None:
    """Publishes model and build metadata as gauges."""
    MODEL_THRESHOLD.set(float(threshold))
    APP_INFO.labels(version=version, auth_mode=auth_mode).set(1)
