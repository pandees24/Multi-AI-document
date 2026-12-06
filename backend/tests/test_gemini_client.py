"""Offline unit tests for GeminiClient wrapper using MOCKED Google GenAI SDK.

Mocks are used ONLY inside tests, never in production application code.

Tests:
- HTTP 503 retry with exponential backoff (2s, 5s delays recorded).
- Fallback model progression when primary model fails with 503.
- HTTP 429 rate limit retries and raises RateLimitError.
- All models 503 raises GeminiServiceUnavailableError.
- Secret API key is never printed or leaked in exceptions or messages.
"""

from unittest.mock import MagicMock, patch
import pytest
from google.genai.errors import APIError

from backend.app.exceptions import (
    GeminiServiceUnavailableError,
    InvalidAPIKeyError,
    RateLimitError,
)
from backend.app.gemini_client import GeminiClient


class FakeAPIError(Exception):
    """Custom fake API error with configurable HTTP status code."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code
        self.message = message


def test_503_retry_with_exponential_backoff():
    """Verifies that HTTP 503 triggers up to 2 retries with backoff delays 2.0s, 5.0s."""
    recorded_sleeps = []

    def mock_sleep(seconds: float):
        recorded_sleeps.append(seconds)

    client = GeminiClient(
        api_key="secret-key-1234567890",
        primary_model="gemini-2.5-flash",
        fallback_models=[],
        sleep_fn=mock_sleep,
    )

    # Mock the internal client
    mock_genai = MagicMock()
    # 1st attempt: 503 -> sleep 2.0
    # 2nd attempt: 503 -> sleep 5.0
    # 3rd attempt: Success!
    success_resp = MagicMock()
    success_resp.text = "Grounded response after retries"

    mock_genai.models.generate_content.side_effect = [
        FakeAPIError("The service is unavailable (503)", code=503),
        FakeAPIError("High demand 503", code=503),
        success_resp,
    ]

    client._client = mock_genai

    response = client.generate_content("What is the invoice total?")
    assert response == "Grounded response after retries"
    # Verify exponential backoff sequence [2.0, 5.0]
    assert recorded_sleeps == [2.0, 5.0]
    assert mock_genai.models.generate_content.call_count == 3


def test_503_exhaustion_switches_to_fallback_model():
    """When primary model fails 503 across retries, client proceeds to fallback model."""
    recorded_sleeps = []

    def mock_sleep(seconds: float):
        recorded_sleeps.append(seconds)

    client = GeminiClient(
        api_key="secret-key-1234567890",
        primary_model="gemini-2.5-flash",
        fallback_models=["gemini-2.0-flash"],
        sleep_fn=mock_sleep,
    )

    mock_genai = MagicMock()
    fallback_success = MagicMock()
    fallback_success.text = "Answer from fallback model"

    # Primary model fails 3 times with 503
    # Fallback model succeeds on 1st attempt
    mock_genai.models.generate_content.side_effect = [
        FakeAPIError("503 Service Unavailable", code=503),
        FakeAPIError("503 Service Unavailable", code=503),
        FakeAPIError("503 Service Unavailable", code=503),
        fallback_success,
    ]

    client._client = mock_genai

    response = client.generate_content("Test query")
    assert response == "Answer from fallback model"

    # Verify models called: first 3 calls to primary, 4th to fallback
    calls = mock_genai.models.generate_content.call_args_list
    assert calls[0].kwargs["model"] == "gemini-2.5-flash"
    assert calls[1].kwargs["model"] == "gemini-2.5-flash"
    assert calls[2].kwargs["model"] == "gemini-2.5-flash"
    assert calls[3].kwargs["model"] == "gemini-2.0-flash"


def test_all_models_503_raises_gemini_service_unavailable():
    """When all candidate models fail with 503, raises GeminiServiceUnavailableError."""
    client = GeminiClient(
        api_key="secret-key-1234567890",
        primary_model="gemini-2.5-flash",
        fallback_models=["gemini-2.0-flash"],
        sleep_fn=lambda _: None,
    )

    mock_genai = MagicMock()
    # Both models fail all retries
    mock_genai.models.generate_content.side_effect = FakeAPIError("503 Unavailable", code=503)
    client._client = mock_genai

    with pytest.raises(GeminiServiceUnavailableError, match="Gemini service unavailable"):
        client.generate_content("Test query")


def test_429_rate_limit_retries_and_raises():
    """HTTP 429 retries twice and then raises RateLimitError."""
    client = GeminiClient(
        api_key="secret-key-1234567890",
        primary_model="gemini-2.5-flash",
        fallback_models=[],
        sleep_fn=lambda _: None,
    )

    mock_genai = MagicMock()
    mock_genai.models.generate_content.side_effect = FakeAPIError("Resource exhausted", code=429)
    client._client = mock_genai

    with pytest.raises(RateLimitError, match="rate limit"):
        client.generate_content("Test query")


def test_api_key_is_never_leaked_in_exceptions():
    """Ensures secret API keys are never printed in error messages."""
    secret = "AIzaSyD_TOP_SECRET_API_KEY_NEVER_PRINT_THIS_12345"
    client = GeminiClient(
        api_key=secret,
        primary_model="gemini-2.5-flash",
        fallback_models=[],
        sleep_fn=lambda _: None,
    )

    mock_genai = MagicMock()
    # SDK returns an error message that happens to contain the key
    mock_genai.models.generate_content.side_effect = FakeAPIError(
        f"Invalid request for key {secret}",
        code=400,
    )
    client._client = mock_genai

    with pytest.raises(InvalidAPIKeyError) as exc_info:
        client.generate_content("Query")

    err_str = str(exc_info.value)
    # The actual secret key must NOT appear in the exception text
    assert secret not in err_str
    assert "Secret key is masked" in err_str
