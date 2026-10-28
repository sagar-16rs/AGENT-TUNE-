"""Tests for provider validation, bounded retries, Retry-After, error classification, and secret redaction."""

from __future__ import annotations

from types import SimpleNamespace
import pytest

from app import provider
from app.config import redact_secrets
from app.provider import ProviderError, call_model, validate_provider_config


def test_secret_redaction_strips_api_keys_and_bearer_tokens():
    secret = "nebius-dummy-token-987654321"
    synthetic_sk = "sk-" + "dummytesttoken123456"
    raw = {
        "api_key": secret,
        "api_key_configured": True,
        "error": f"Request failed with Authorization: Bearer {secret}",
        "nested": [synthetic_sk, f"key={secret}"],
    }
    cleaned = redact_secrets(raw, extra_secrets=(secret,))
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["api_key_configured"] is True
    assert secret not in cleaned["error"]
    assert "[REDACTED]" in cleaned["error"]
    assert synthetic_sk not in cleaned["nested"][0]
    assert secret not in cleaned["nested"][1]


def test_provider_validation_rejects_missing_key_or_placeholder_model(monkeypatch):
    monkeypatch.setattr(
        provider,
        "settings",
        SimpleNamespace(
            api_key="",
            base_url="https://api.tokenfactory.nebius.com/v1/",
            nano_model="nvidia/nano",
            super_model="nvidia/super",
            request_timeout_seconds=10.0,
            max_retries=2,
        ),
    )
    with pytest.raises(ProviderError, match="NEBIUS_API_KEY is missing"):
        validate_provider_config("nvidia/nano")

    monkeypatch.setattr(
        provider,
        "settings",
        SimpleNamespace(
            api_key="valid-test-key",
            base_url="https://api.tokenfactory.nebius.com/v1/",
            nano_model="replace-with-exact-nano-model-id",
            super_model="nvidia/super",
            request_timeout_seconds=10.0,
            max_retries=2,
        ),
    )
    with pytest.raises(ProviderError, match="Set exact Nano and Super model IDs"):
        validate_provider_config("replace-with-exact-nano-model-id")


def test_provider_retries_429_with_retry_after_and_succeeds(monkeypatch):
    monkeypatch.setattr(
        provider,
        "settings",
        SimpleNamespace(
            api_key="test-key-xyz98765",
            base_url="https://api.tokenfactory.nebius.com/v1/",
            nano_model="nvidia/nano",
            super_model="nvidia/super",
            request_timeout_seconds=10.0,
            max_retries=2,
        ),
    )

    class FakeRateLimitError(Exception):
        status_code = 429
        headers = {"Retry-After": "1.25"}

    calls = {"count": 0}
    sleeps: list[float] = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise FakeRateLimitError("Rate limit exceeded for test-key-xyz98765")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Recovered response"),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=18, completion_tokens=7),
            )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    monkeypatch.setattr(provider, "_client", lambda timeout=None: fake_client)

    result = call_model(
        "nvidia/nano",
        "Test prompt",
        max_tokens=128,
        sleep_fn=lambda d: sleeps.append(d),
    )

    assert result.text == "Recovered response"
    assert result.retries_used == 1
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(1.25)
    assert result.input_tokens == 18
    assert result.output_tokens == 7


def test_provider_does_not_retry_non_retryable_401(monkeypatch):
    monkeypatch.setattr(
        provider,
        "settings",
        SimpleNamespace(
            api_key="secret-key-99999",
            base_url="https://api.tokenfactory.nebius.com/v1/",
            nano_model="nvidia/nano",
            super_model="nvidia/super",
            request_timeout_seconds=10.0,
            max_retries=3,
        ),
    )

    class FakeAuthError(Exception):
        status_code = 401

    calls = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            raise FakeAuthError("Invalid API key secret-key-99999")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    monkeypatch.setattr(provider, "_client", lambda timeout=None: fake_client)

    with pytest.raises(ProviderError) as exc_info:
        call_model("nvidia/nano", "Test prompt", sleep_fn=lambda _: None)

    assert calls["count"] == 1
    assert exc_info.value.retries_used == 0
    assert exc_info.value.retryable is False
    assert "secret-key-99999" not in str(exc_info.value)


def test_provider_handles_malformed_response(monkeypatch):
    monkeypatch.setattr(
        provider,
        "settings",
        SimpleNamespace(
            api_key="valid-key-12345",
            base_url="https://api.tokenfactory.nebius.com/v1/",
            nano_model="nvidia/nano",
            super_model="nvidia/super",
            request_timeout_seconds=10.0,
            max_retries=1,
        ),
    )

    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(choices=[], usage=None)

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    monkeypatch.setattr(provider, "_client", lambda timeout=None: fake_client)

    with pytest.raises(ProviderError, match="malformed response"):
        call_model("nvidia/nano", "Test prompt")
