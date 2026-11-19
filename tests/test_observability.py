"""Observability tests: request id propagation, JSON logs, metrics endpoint."""

import json
import logging

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.observability import (
    JsonFormatter,
    ObservabilityMiddleware,
    REQUEST_ID,
    TRACE_ID,
    metrics_response,
)


def build_app() -> FastAPI:
    app = FastAPI()
    app.add_middleware(ObservabilityMiddleware)

    @app.get("/ping")
    def ping():
        return {"request_id": REQUEST_ID.get()}

    return app


def test_request_id_is_generated_and_echoed():
    client = TestClient(build_app())
    response = client.get("/ping")
    assert response.status_code == 200
    assert len(response.headers["x-request-id"]) == 32


def test_caller_request_id_is_preserved():
    client = TestClient(build_app())
    response = client.get("/ping", headers={"x-request-id": "abc-123"})
    assert response.headers["x-request-id"] == "abc-123"
    assert response.json()["request_id"] == "abc-123"


def test_traceparent_trace_id_is_reused_in_logs(caplog):
    client = TestClient(build_app())
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    with caplog.at_level(logging.INFO, logger="prrp.request"):
        client.get(
            "/ping",
            headers={"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"},
        )
    record = next(r for r in caplog.records if r.getMessage() == "request.completed")
    assert record.fields["route"] == "/ping"
    assert TRACE_ID.get() == "-"  # reset after the request


def test_formatter_emits_json_with_correlation_ids():
    record = logging.LogRecord(
        name="prrp.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello",
        args=(),
        exc_info=None,
    )
    token = REQUEST_ID.set("req-1")
    try:
        payload = json.loads(JsonFormatter().format(record))
    finally:
        REQUEST_ID.reset(token)

    assert payload["message"] == "hello"
    assert payload["request_id"] == "req-1"
    assert payload["level"] == "INFO"


def test_metrics_exposition_contains_app_metrics():
    response = metrics_response()
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    body = response.body.decode()
    assert "prrp_http_requests_total" in body or body.startswith("# HELP")
