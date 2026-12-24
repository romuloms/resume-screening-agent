"""Provider failures, produced by the real OpenAI client against a local server.

No request leaves the machine: the server below plays the provider.
"""

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from botocore.exceptions import ClientError, NoCredentialsError, ReadTimeoutError
from fastapi.testclient import TestClient
from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException

from screening_agent import api
from screening_agent.errors import classify_failure
from screening_agent.graph import build_graph

BODY = {
    "job_description": "We are hiring a backend engineer with Python and FastAPI experience.",
    "resume_text": "Backend engineer with five years building FastAPI services for LLM apps.",
}
SPEND_LIMIT = (
    "Your API key has reached its configured spend limit. Update your limit at "
    "https://platform.openai.com/goto/api-keys/key_123?target_org_id=org-456."
)
# A real rate limit message also talks about limits and billing: it must not look like a quota.
RATE_LIMIT = (
    "Rate limit reached for gpt-4.1-mini in organization org-456 on tokens per min (TPM): "
    "Limit 200000. Add a payment method at https://platform.openai.com/account/billing."
)


def _error(message, type_, code=None):
    return json.dumps({"error": {"message": message, "type": type_, "code": code}})


def _completion(content):
    message = {"role": "assistant", "content": content}
    choice = {"index": 0, "finish_reason": "stop", "message": message}
    return json.dumps(
        {"id": "c", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]}
    )


@pytest.fixture
def provider(monkeypatch):
    """Starts the fake provider; returns a function that sets its reply and calls the API."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            status, body = self.server.reply
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()

    def screen(status, body, base_url=f"http://127.0.0.1:{server.server_port}/v1"):
        server.reply = (status, body)
        llm = init_chat_model(
            "gpt-4.1-mini",
            model_provider="openai",
            api_key="fake",
            base_url=base_url,
            max_retries=0,  # the SDK's own retries only make the test slower
        )
        api.app.dependency_overrides[api.get_graph] = lambda: build_graph(llm)
        api.app.dependency_overrides[api.get_cache] = lambda: None
        return TestClient(api.app).post("/screenings", json=BODY)

    monkeypatch.setattr(api, "get_callbacks", list)  # never trace to Langfuse
    screen.received = received
    yield screen
    api.app.dependency_overrides.clear()
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    ("status", "body", "expected_status", "code"),
    [
        (429, _error(SPEND_LIMIT, "insufficient_quota"), 503, "provider_quota_exceeded"),
        (429, _error(SPEND_LIMIT, "other"), 503, "provider_quota_exceeded"),
        (
            429,
            _error("No credits.", "other", "credit_balance_exhausted"),
            503,
            "provider_quota_exceeded",
        ),
        (
            429,
            _error(RATE_LIMIT, "tokens", "rate_limit_exceeded"),
            503,
            "provider_rate_limited",
        ),
        (401, _error("Incorrect API key", "invalid_request_error"), 500, "provider_misconfigured"),
        (403, _error("No access", "invalid_request_error"), 500, "provider_misconfigured"),
        (404, _error("No such model", "invalid_request_error"), 500, "provider_misconfigured"),
        (500, _error("Server error", "server_error"), 503, "provider_unavailable"),
        (400, _error("Bad request", "invalid_request_error"), 502, "screening_failed"),
    ],
)
def test_provider_errors_get_their_own_code(provider, status, body, expected_status, code):
    response = provider(status, body)
    assert (response.status_code, response.json()["code"]) == (expected_status, code)
    # Provider messages carry ids of the account: they go to the log, not to the client.
    assert "org-456" not in response.text
    assert len(provider.received) == 1  # the graph does not repeat what the SDK already retries
    # Only a temporary failure tells the client to try again.
    temporary = code in ("provider_rate_limited", "provider_unavailable")
    assert ("Retry-After" in response.headers) == temporary


def test_unreachable_provider(provider):
    response = provider(200, "", base_url="http://127.0.0.1:1/v1")
    assert (response.status_code, response.json()["code"]) == (503, "provider_unavailable")


def test_known_failure_is_logged_in_one_line_with_the_provider_message(provider, caplog):
    with caplog.at_level(logging.ERROR, logger="screening_agent"):
        provider(429, _error(SPEND_LIMIT, "insufficient_quota"))
    [record] = caplog.records
    assert record.exc_info is None
    assert "provider_quota_exceeded" in record.getMessage()
    assert "https://platform.openai.com/goto/api-keys" in record.getMessage()


def test_invalid_model_output_is_retried_once_and_never_logged(provider, caplog):
    # The output can quote the resume, so it must stay out of the log and the response.
    response = provider(200, _completion('{"requirements": "PRIVATE resume text"}'))
    assert (response.status_code, response.json()["code"]) == (502, "invalid_model_output")
    assert len(provider.received) == 2
    assert "PRIVATE" not in caplog.text + response.text


def test_missing_credentials_are_reported_as_configuration(monkeypatch):
    def no_key(settings):
        raise ValueError("Missing credentials")

    monkeypatch.setattr(api, "get_chat_model", no_key)
    api.get_graph.cache_clear()
    api.app.dependency_overrides[api.get_cache] = lambda: None
    try:
        response = TestClient(api.app).post("/screenings", json=BODY)
    finally:
        api.app.dependency_overrides.clear()
        api.get_graph.cache_clear()
    assert (response.status_code, response.json()["code"]) == (500, "provider_misconfigured")


def _bedrock(code):
    return ClientError({"Error": {"Code": code, "Message": "x"}}, "Converse")


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (_bedrock("ThrottlingException"), "provider_rate_limited"),
        (_bedrock("ServiceQuotaExceededException"), "provider_quota_exceeded"),
        (_bedrock("ExpiredTokenException"), "provider_misconfigured"),
        (_bedrock("ServiceUnavailableException"), "provider_unavailable"),
        (_bedrock("ModelTimeoutException"), "provider_timeout"),
        (NoCredentialsError(), "provider_misconfigured"),
        (ReadTimeoutError(endpoint_url="x"), "provider_timeout"),
        (OutputParserException("x"), "invalid_model_output"),
    ],
)
def test_bedrock_and_parser_errors(error, code):
    assert classify_failure(error).code == code


@pytest.mark.parametrize("error", [RuntimeError("bug"), _bedrock("ValidationException")])
def test_unknown_errors_are_not_guessed(error):
    assert classify_failure(error) is None
