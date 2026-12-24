"""Turns a failed screening into a stable code the client can act on.

LangChain already maps OpenAI errors to provider-neutral classes. Bedrock errors arrive as
plain botocore exceptions, so they are mapped here by their AWS error code.
"""

from dataclasses import dataclass

from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    HTTPClientError,
    ReadTimeoutError,
)
from botocore.exceptions import ConnectionError as BotoConnectionError
from langchain_core.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
    OutputParserException,
)
from pydantic import ValidationError


@dataclass(frozen=True)
class Failure:
    code: str
    status: int
    detail: str
    retry_after: int | None = None  # seconds; set only when trying again can work


# 503, not 429, for provider limits: 429 would tell the client that it sent too many requests.
QUOTA_EXCEEDED = Failure(
    "provider_quota_exceeded",
    503,
    "The AI provider account is out of credit or reached its spend limit. "
    "Trying again will not work until the limit is raised.",
)
RATE_LIMITED = Failure(
    "provider_rate_limited", 503, "The AI provider is limiting requests. Try again shortly.", 30
)
UNAVAILABLE = Failure(
    "provider_unavailable", 503, "The AI provider is unavailable. Try again shortly.", 30
)
TIMEOUT = Failure("provider_timeout", 504, "The AI provider took too long to answer.")
MISCONFIGURED = Failure(
    "provider_misconfigured",
    500,
    "The server cannot use the AI provider. Check its credentials, permissions and model name.",
)
INVALID_OUTPUT = Failure(
    "invalid_model_output", 502, "The model returned an answer in an invalid format."
)
UNEXPECTED = Failure("screening_failed", 502, "The screening could not be completed.")

# The only errors the graph retries. The provider SDKs already retry the transient ones.
INVALID_OUTPUT_ERRORS = (ValidationError, OutputParserException)

# https://developers.openai.com/api/docs/guides/error-codes
_QUOTA_CODES = {
    "insufficient_quota",
    "credit_balance_exhausted",
    "api_key_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
}

_BEDROCK_CODES = {
    "ThrottlingException": RATE_LIMITED,
    "TooManyRequestsException": RATE_LIMITED,
    "ServiceQuotaExceededException": QUOTA_EXCEEDED,
    "AccessDeniedException": MISCONFIGURED,
    "ExpiredTokenException": MISCONFIGURED,
    "InvalidSignatureException": MISCONFIGURED,
    "ResourceNotFoundException": MISCONFIGURED,
    "UnrecognizedClientException": MISCONFIGURED,
    "InternalServerException": UNAVAILABLE,
    "ModelNotReadyException": UNAVAILABLE,
    "ServiceUnavailableException": UNAVAILABLE,
    "ModelTimeoutException": TIMEOUT,
}

# First match wins, so the timeouts come before the connection errors they inherit from.
_BY_TYPE = (
    (INVALID_OUTPUT_ERRORS, INVALID_OUTPUT),
    ((ModelTimeoutError, ReadTimeoutError, ConnectTimeoutError), TIMEOUT),
    ((ModelConnectionError, ModelAPIError, BotoConnectionError, HTTPClientError), UNAVAILABLE),
    ((ModelAuthenticationError, ModelPermissionDeniedError, ModelNotFoundError), MISCONFIGURED),
    (BotoCoreError, MISCONFIGURED),  # what is left: no credentials, no region, expired SSO...
)


class ScreeningError(Exception):
    """A screening that failed, already classified. The API turns it into a response."""

    def __init__(self, failure: Failure):
        super().__init__(failure.code)
        self.failure = failure


def _is_quota(exc: ModelRateLimitError) -> bool:
    """A spend limit and a rate limit are both HTTP 429, but only the second one passes."""
    codes = {getattr(exc, "code", None), getattr(exc, "type", None)}
    return bool(codes & _QUOTA_CODES) or "spend limit" in str(exc).lower()


def classify_failure(exc: Exception) -> Failure | None:
    """Return the known failure behind an exception, or None if it may be a bug of ours."""
    if isinstance(exc, ModelRateLimitError):
        return QUOTA_EXCEEDED if _is_quota(exc) else RATE_LIMITED
    if isinstance(exc, ClientError):
        return _BEDROCK_CODES.get(exc.response.get("Error", {}).get("Code"))
    return next((failure for types, failure in _BY_TYPE if isinstance(exc, types)), None)
