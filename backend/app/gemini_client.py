"""Unified Gemini Client Wrapper.

Single central point for all Gemini API interactions across the system
(financial field extraction, RAG answer generation, etc.).

Features:
- Transient error resilience: On HTTP 503 (service unavailable / high demand) or
  HTTP 429 (rate limit), retries at most 2 times with exponential backoff (2s, 5s).
- Fallback model progression: If the primary model still fails with 503, attempts
  fallback models in sequence from GEMINI_FALLBACK_MODELS (e.g. gemini-2.0-flash, gemini-1.5-flash).
- Bounded execution: Never retries endlessly. Raises clear, actionable custom exceptions.
- Security: Never logs, displays, or exposes the API key in messages, errors, or stack traces.
"""

import logging
import re
import time
from typing import Any, Callable, List, Optional

from google import genai
from google.genai import types
from google.genai.errors import APIError

from backend.app.config import get_settings
from backend.app.exceptions import (
    GeminiServiceUnavailableError,
    InvalidAPIKeyError,
    LLMError,
    LLMNetworkError,
    ModelNotFoundError,
    RateLimitError,
)

logger = logging.getLogger(__name__)


def _mask_key(key: str) -> str:
    """Safely masks an API key for diagnostic messages without exposing secrets."""
    if not key:
        return "[NOT SET]"
    if len(key) <= 8:
        return "********"
    return f"{key[:4]}...{key[-4:]}"


class GeminiClient:
    """Resilient client wrapper for Google Gemini LLM API calls."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        primary_model: Optional[str] = None,
        fallback_models: Optional[List[str]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.gemini_api_key
        self.primary_model = primary_model or settings.gemini_model
        self.fallback_models = fallback_models if fallback_models is not None else settings.gemini_fallback_models
        self.sleep_fn = sleep_fn
        self._client: Optional[genai.Client] = None

    def _get_underlying_client(self) -> genai.Client:
        """Instantiates or reuses the Google genai SDK Client without leaking key."""
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise InvalidAPIKeyError(
                "GEMINI_API_KEY is not configured. Please set a valid key in .env. "
                "The key is never printed."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _get_candidate_models(self, requested_model: Optional[str] = None) -> List[str]:
        """Builds ordered list of models to try: requested/primary followed by fallbacks."""
        first_choice = requested_model or self.primary_model
        candidates = [first_choice]
        for fb in self.fallback_models:
            if fb and fb not in candidates:
                candidates.append(fb)
        return candidates

    @staticmethod
    def _is_503(error: Exception) -> bool:
        """Determines if the exception represents HTTP 503 (Service Unavailable / High Demand)."""
        code = getattr(error, "code", None)
        if code == 503:
            return True
        err_str = str(error).lower()
        return "503" in err_str or "unavailable" in err_str or "high demand" in err_str

    @staticmethod
    def _is_429(error: Exception) -> bool:
        """Determines if the exception represents HTTP 429 (Resource Exhausted / Rate Limit)."""
        code = getattr(error, "code", None)
        if code == 429:
            return True
        err_str = str(error).lower()
        return "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str

    @staticmethod
    def _is_auth_error(error: Exception) -> bool:
        """Determines if the exception represents HTTP 400/401/403 invalid API key."""
        code = getattr(error, "code", None)
        if code in (400, 401, 403):
            err_str = str(error).lower()
            if any(term in err_str for term in ["key", "auth", "credential", "permission", "invalid"]):
                return True
        return False

    @staticmethod
    def _sanitize_message(msg: str, key: str) -> str:
        """Removes any unintentional appearance of the API key from message text."""
        if not key:
            return msg
        return msg.replace(key, "[PROTECTED_API_KEY]")

    def generate_content(
        self,
        contents: Any,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        response_mime_type: Optional[str] = None,
        response_schema: Optional[Any] = None,
    ) -> str:
        """Executes a content generation call with bounded exponential retries and fallback models.

        Retry policy:
          - On 503 or 429: up to 2 retries (backoff delays: 2s, 5s).
          - If 503 persists on current model and fallback models exist in GEMINI_FALLBACK_MODELS,
            moves to the next fallback model.
          - If all candidates fail with 503, raises GeminiServiceUnavailableError.
          - If 429 persists after retries, raises RateLimitError.
          - Never prints or exposes the API key.

        Args:
            contents: Prompt text or list of content parts.
            system_instruction: Optional system instruction for grounding / persona.
            model: Override model name; defaults to primary_model.
            temperature: Sampling temperature (0.0 for deterministic factual extraction/RAG).
            response_mime_type: e.g. "application/json" for structured outputs.
            response_schema: Optional Pydantic model or schema definition.

        Returns:
            The generated text string.
        """
        client = self._get_underlying_client()
        candidate_models = self._get_candidate_models(model)
        backoff_delays = [2.0, 5.0]  # At most 2 retries (attempt 0 fail -> wait 2s; attempt 1 fail -> wait 5s)

        last_exception: Optional[Exception] = None
        models_attempted: List[str] = []

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type
        if response_schema:
            config_kwargs["response_schema"] = response_schema

        config = types.GenerateContentConfig(**config_kwargs)

        for current_model in candidate_models:
            models_attempted.append(current_model)
            model_503_count = 0

            for attempt in range(len(backoff_delays) + 1):
                try:
                    logger.info(
                        "Invoking Gemini model '%s' (attempt %d/%d)",
                        current_model,
                        attempt + 1,
                        len(backoff_delays) + 1,
                    )
                    response = client.models.generate_content(
                        model=current_model,
                        contents=contents,
                        config=config,
                    )
                    text = response.text
                    if text is None:
                        return ""
                    return text

                except Exception as e:
                    last_exception = e
                    sanitized_err = self._sanitize_message(str(e), self.api_key)

                    if self._is_auth_error(e):
                        logger.error("Authentication/Permission error with Gemini API: %s", sanitized_err)
                        raise InvalidAPIKeyError(
                            f"Gemini API rejected credentials ({getattr(e, 'code', 'Auth Error')}). "
                            "Please verify GEMINI_API_KEY in .env. Secret key is masked."
                        ) from e

                    is_503 = self._is_503(e)
                    is_429 = self._is_429(e)

                    if is_503 or is_429:
                        status_type = "503 Service Unavailable (high demand)" if is_503 else "429 Rate Limit Exceeded"
                        if attempt < len(backoff_delays):
                            delay = backoff_delays[attempt]
                            logger.warning(
                                "[%s] on model '%s' (attempt %d/%d). Retrying in %gs...",
                                status_type,
                                current_model,
                                attempt + 1,
                                len(backoff_delays) + 1,
                                delay,
                            )
                            self.sleep_fn(delay)
                            continue
                        else:
                            logger.warning(
                                "[%s] persisted on model '%s' after %d retries. Trying next candidate model if available.",
                                status_type,
                                current_model,
                                len(backoff_delays),
                            )
                            break  # Move to next fallback model in candidate_models

                    # Model not found or deprecated
                    if getattr(e, "code", None) == 404 or "not found" in str(e).lower():
                        logger.warning("Model '%s' not found (404). Trying next fallback model if available.", current_model)
                        break

                    # Any other unexpected non-transient APIError or network error
                    logger.error("Non-retryable Gemini error on model '%s': %s", current_model, sanitized_err)
                    raise LLMError(f"Gemini call failed on model '{current_model}': {sanitized_err}") from e

            # If loop broke due to 503, 429, or 404, continue outer loop to next model in candidate_models

        # If we exhausted all candidate models
        last_msg = self._sanitize_message(str(last_exception), self.api_key) if last_exception else "Unknown error"
        if last_exception and self._is_429(last_exception):
            raise RateLimitError(
                f"Gemini rate limit (429) persisted across all attempted models {models_attempted} "
                f"after backoff retries. Context: {last_msg}"
            )
        raise GeminiServiceUnavailableError(
            f"Gemini service unavailable (503 / High Demand) across all attempted models {models_attempted} "
            f"after backoff retries (2s, 5s). Context: {last_msg}"
        )


_client_instance: Optional[GeminiClient] = None


def get_gemini_client(force_new: bool = False) -> GeminiClient:
    """Returns singleton instance of GeminiClient."""
    global _client_instance
    if _client_instance is None or force_new:
        _client_instance = GeminiClient()
    return _client_instance

