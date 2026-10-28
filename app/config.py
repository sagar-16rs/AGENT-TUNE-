"""Centralized environment configuration and secret redaction for AgentTune."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv

load_dotenv()


def _parse_float(env_name: str, default: float) -> float:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return val if val >= 0 else default
    except ValueError:
        return default


def _parse_int(env_name: str, default: int) -> int:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= 0 else default
    except ValueError:
        return default


def _parse_bool(env_name: str, default: bool = False) -> bool:
    raw = os.getenv(env_name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    api_key: str = os.getenv("NEBIUS_API_KEY", "").strip()
    base_url: str = os.getenv(
        "NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1/"
    ).strip()
    nano_model: str = os.getenv("NEBIUS_MODEL_NANO", "").strip()
    super_model: str = os.getenv("NEBIUS_MODEL_SUPER", "").strip()
    judge_model: str = os.getenv("NEBIUS_MODEL_JUDGE", "").strip()

    # USD per 1,000,000 tokens. Zero or negative means unconfigured / unknown.
    nano_input_price: float = _parse_float("NANO_INPUT_USD_PER_MILLION", 0.0)
    nano_output_price: float = _parse_float("NANO_OUTPUT_USD_PER_MILLION", 0.0)
    super_input_price: float = _parse_float("SUPER_INPUT_USD_PER_MILLION", 0.0)
    super_output_price: float = _parse_float("SUPER_OUTPUT_USD_PER_MILLION", 0.0)
    judge_input_price: float = _parse_float("JUDGE_INPUT_USD_PER_MILLION", 0.0)
    judge_output_price: float = _parse_float("JUDGE_OUTPUT_USD_PER_MILLION", 0.0)

    # Default acceptance and runtime thresholds
    quality_threshold: float = _parse_float("QUALITY_THRESHOLD", 0.70)
    maximum_quality_drop: float = _parse_float("MAXIMUM_QUALITY_DROP", 0.02)
    maximum_latency_cv: float = _parse_float("MAXIMUM_LATENCY_CV", 0.20)
    request_timeout_seconds: float = _parse_float("NEBIUS_TIMEOUT_SECONDS", 60.0)
    max_retries: int = _parse_int("NEBIUS_MAX_RETRIES", 2)
    max_concurrent_requests: int = max(
        1, _parse_int("NEBIUS_MAX_CONCURRENCY", 4)
    )
    enable_llm_judge: bool = _parse_bool("ENABLE_LLM_JUDGE", False)

    @property
    def is_live_ready(self) -> bool:
        return bool(
            self.api_key
            and self.nano_model
            and not self.nano_model.startswith("replace-with")
            and self.super_model
            and not self.super_model.startswith("replace-with")
        )

    @property
    def pricing_configured(self) -> bool:
        return (
            self.nano_input_price > 0
            and self.nano_output_price > 0
            and self.super_input_price > 0
            and self.super_output_price > 0
        )


settings = Settings()

# Common patterns for API keys, bearer tokens, and secret assignments.
_SECRET_PATTERNS = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"(NEBIUS_API_KEY\s*=\s*)[^\s\"']+", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"),
    re.compile(r"\bv1\.[A-Za-z0-9._\-]{20,}\b"),
)


def redact_secrets(value: Any, extra_secrets: tuple[str, ...] = ()) -> Any:
    """Recursively redact API keys and bearer tokens from strings, lists, and dicts."""
    if isinstance(value, str):
        sanitized = value
        active_keys = [
            k
            for k in (settings.api_key, *extra_secrets)
            if k and len(k.strip()) >= 4
        ]
        for secret in active_keys:
            sanitized = sanitized.replace(secret, "[REDACTED]")
        for pattern in _SECRET_PATTERNS:
            if pattern.groups >= 1:
                sanitized = pattern.sub(r"\1[REDACTED]", sanitized)
            else:
                sanitized = pattern.sub("[REDACTED]", sanitized)
        return sanitized

    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if any(
                term in key_lower
                for term in ("api_key", "apikey", "secret", "password", "authorization")
            ) and not key_lower.endswith("_configured"):
                result[k] = "[REDACTED]" if v else ""
            else:
                result[k] = redact_secrets(v, extra_secrets=extra_secrets)
        return result

    if isinstance(value, list):
        return [redact_secrets(item, extra_secrets=extra_secrets) for item in value]

    if isinstance(value, tuple):
        return tuple(redact_secrets(item, extra_secrets=extra_secrets) for item in value)

    return value
