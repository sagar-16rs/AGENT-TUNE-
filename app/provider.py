"""Nebius Token Factory OpenAI-compatible provider integration.

Isolates all provider-specific HTTP/SDK communication, configuration validation,
concurrency limiting, error classification, secret redaction, and bounded retries
with exponential backoff, jitter, and Retry-After support.
"""

from __future__ import annotations

import json
import logging
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable

from app.config import redact_secrets, settings

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]

logger = logging.getLogger("agenttune.provider")

_CONCURRENCY_SEMAPHORE = threading.BoundedSemaphore(
    max(1, settings.max_concurrent_requests)
)

RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})


@dataclass
class ModelResult:
    """Normalized result from a single model inference call."""

    text: str
    model: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None = None
    retries_used: int = 0
    retry_reasons: list[str] = field(default_factory=list)
    error_type: str | None = None


class ProviderError(RuntimeError):
    """Raised when provider configuration or model inference fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        retries_used: int = 0,
        error_category: str = "provider_error",
    ) -> None:
        active_key = getattr(settings, "api_key", "") or ""
        sanitized = redact_secrets(message, extra_secrets=(active_key,))
        super().__init__(sanitized)
        self.status_code = status_code
        self.retryable = retryable
        self.retries_used = retries_used
        self.error_category = error_category


def validate_provider_config(model: str | None = None) -> None:
    """Validate API credentials, base URL, and model ID before live calls."""
    if not settings.api_key or settings.api_key.startswith("replace-with"):
        raise ProviderError(
            "NEBIUS_API_KEY is missing. Add it to .env and restart the server.",
            status_code=401,
            retryable=False,
            error_category="configuration_error",
        )
    if not settings.base_url or not settings.base_url.startswith(
        ("http://", "https://")
    ):
        raise ProviderError(
            "NEBIUS_BASE_URL is missing or invalid. Expected an http(s) URL.",
            status_code=400,
            retryable=False,
            error_category="configuration_error",
        )
    if model is not None:
        cleaned = model.strip()
        if not cleaned or cleaned.startswith("replace-with"):
            raise ProviderError(
                "Set exact Nano and Super model IDs from your Nebius Token Factory catalog in .env.",
                status_code=400,
                retryable=False,
                error_category="configuration_error",
            )


def _client(timeout: float | None = None) -> Any:
    validate_provider_config()
    effective_timeout = (
        timeout if timeout is not None else settings.request_timeout_seconds
    )
    if OpenAI is not None:
        return OpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            timeout=effective_timeout,
            max_retries=0,
        )
    return None


def _extract_status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    response = getattr(exc, "response", None)
    if response is not None:
        resp_status = getattr(response, "status_code", None)
        if isinstance(resp_status, int):
            return resp_status
    return None


def _extract_retry_after(exc: BaseException) -> float | None:
    """Extract Retry-After delay in seconds from an HTTP error if available."""
    headers = getattr(exc, "headers", None)
    if headers is None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
    if not headers:
        return None
    raw = None
    if hasattr(headers, "get"):
        raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        delay = float(str(raw).strip())
        return max(0.0, min(delay, 30.0))
    except ValueError:
        return None


def _classify_exception(exc: BaseException) -> tuple[bool, str, int | None]:
    """Return (is_retryable, category, status_code) for a provider exception."""
    status = _extract_status_code(exc)
    name = type(exc).__name__.lower()
    msg = str(exc).lower()

    if status is not None:
        if status == 429:
            return True, "rate_limit_429", 429
        if status in NON_RETRYABLE_STATUS_CODES:
            return False, f"client_error_{status}", status
        if status in RETRYABLE_STATUS_CODES or status >= 500:
            return True, f"server_error_{status}", status

    if (
        isinstance(exc, (TimeoutError, ConnectionError))
        or "timeout" in name
        or "timed out" in msg
    ):
        return True, "timeout", status
    if "ratelimit" in name or "rate limit" in msg or "429" in msg:
        return True, "rate_limit_429", 429
    if "connection" in name or "network" in msg:
        return True, "connection_error", status
    if "internalserver" in name or "503" in msg or "502" in msg or "504" in msg:
        return True, "transient_server_error", status
    if "authentication" in name or "permission" in name or "401" in msg or "403" in msg:
        return False, "authentication_error", status or 401
    if "notfound" in name or "badrequest" in name or "404" in msg or "400" in msg:
        return False, "invalid_request", status or 400

    return False, "unclassified_provider_error", status


def _compute_backoff(
    attempt: int,
    retry_after: float | None = None,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
) -> float:
    if retry_after is not None and retry_after > 0:
        return min(retry_after, max_delay)
    exp = min(max_delay, base_delay * (2**attempt))
    jitter = random.uniform(0.0, min(0.25, exp * 0.25))
    return round(min(max_delay, exp + jitter), 4)


def _urllib_chat_completion(
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> Any:
    """Fallback OpenAI-compatible HTTP client using standard-library urllib."""
    base = settings.base_url.rstrip("/")
    url = f"{base}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    class _Msg:
        def __init__(self, content: str | None):
            self.content = content

    class _Choice:
        def __init__(self, c: dict[str, Any]):
            msg = c.get("message") or {}
            self.message = _Msg(msg.get("content"))
            self.finish_reason = c.get("finish_reason")

    class _Usage:
        def __init__(self, u: dict[str, Any]):
            self.prompt_tokens = u.get("prompt_tokens")
            self.completion_tokens = u.get("completion_tokens")

    class _Resp:
        def __init__(self, d: dict[str, Any]):
            self.choices = [_Choice(c) for c in (d.get("choices") or [])]
            self.usage = _Usage(d["usage"]) if d.get("usage") else None

    return _Resp(data)


def call_model(
    model: str,
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 256,
    *,
    temperature: float = 0.2,
    max_retries: int | None = None,
    timeout: float | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ModelResult:
    """Call Nebius Token Factory with bounded retries, backoff, and response validation."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ProviderError(
            "prompt must be a non-empty string.",
            status_code=400,
            retryable=False,
            error_category="validation_error",
        )

    if max_tokens < 1 or max_tokens > 4096:
        raise ProviderError(
            "max_tokens must be between 1 and 4096.",
            status_code=400,
            retryable=False,
            error_category="validation_error",
        )

    validate_provider_config(model)

    retry_budget = (
        settings.max_retries if max_retries is None else max(0, min(max_retries, 5))
    )
    effective_timeout = (
        settings.request_timeout_seconds if timeout is None else max(1.0, timeout)
    )

    messages = [
        {
            "role": "system",
            "content": system_prompt
            or (
                "You are AgentTune, an engineering assistant. "
                "Answer the user's task directly. Be concise but complete. "
                "Do not provide private reasoning or a thinking transcript. "
                "Give conclusions and brief supporting reasons. "
                "State uncertainty when appropriate. "
                "Do not claim that an action was executed unless a tool "
                "actually executed it."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    client = _client(timeout=effective_timeout)
    started = perf_counter()
    retry_reasons: list[str] = []
    attempt = 0
    active_key = getattr(settings, "api_key", "") or ""

    with _CONCURRENCY_SEMAPHORE:
        while True:
            try:
                if client is not None:
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                else:
                    response = _urllib_chat_completion(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=effective_timeout,
                    )

                choices = getattr(response, "choices", None)
                if not choices or not isinstance(choices, (list, tuple)):
                    raise ProviderError(
                        "Token Factory returned a malformed response: missing choices.",
                        retryable=False,
                        retries_used=attempt,
                        error_category="malformed_response",
                    )

                choice = choices[0]
                message_obj = getattr(choice, "message", None)
                if message_obj is None:
                    raise ProviderError(
                        "Token Factory returned a malformed response: missing choice.message.",
                        retryable=False,
                        retries_used=attempt,
                        error_category="malformed_response",
                    )

                content = getattr(message_obj, "content", None)
                text = content if isinstance(content, str) else ""
                usage = getattr(response, "usage", None)

                input_tokens = (
                    getattr(usage, "prompt_tokens", None) if usage else None
                )
                output_tokens = (
                    getattr(usage, "completion_tokens", None) if usage else None
                )

                elapsed = (perf_counter() - started) * 1000.0
                return ModelResult(
                    text=text,
                    model=model,
                    latency_ms=round(elapsed, 2),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    finish_reason=getattr(choice, "finish_reason", None),
                    retries_used=attempt,
                    retry_reasons=retry_reasons,
                )

            except ProviderError:
                raise
            except Exception as exc:
                is_retryable, category, status_code = _classify_exception(exc)
                safe_msg = redact_secrets(
                    f"{type(exc).__name__}: {exc}",
                    extra_secrets=(active_key,),
                )

                if is_retryable and attempt < retry_budget:
                    retry_after = _extract_retry_after(exc)
                    delay = _compute_backoff(attempt, retry_after=retry_after)
                    reason = (
                        f"Attempt {attempt + 1} failed ({category}); "
                        f"retrying in {delay:.2f}s"
                    )
                    retry_reasons.append(reason)
                    logger.warning("Provider retry: %s", reason)
                    attempt += 1
                    sleep_fn(delay)
                    continue

                raise ProviderError(
                    f"Token Factory request failed ({category}): {safe_msg}",
                    status_code=status_code,
                    retryable=is_retryable,
                    retries_used=attempt,
                    error_category=category,
                ) from exc
