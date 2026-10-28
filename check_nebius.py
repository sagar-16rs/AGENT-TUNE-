
from app.config import settings
from app.provider import call_model, ProviderError

print("Checking Nebius configuration...")

if not settings.api_key:
    raise SystemExit("Missing NEBIUS_API_KEY in .env")

if not settings.nano_model or not settings.super_model:
    raise SystemExit(
        "Set NEBIUS_MODEL_NANO and NEBIUS_MODEL_SUPER in .env"
    )

print("API key: configured (value hidden)")
print("Base URL:", settings.base_url)
print("Nano model:", settings.nano_model)
print("Super model:", settings.super_model)


try:
    result = call_model(
        settings.nano_model,
        "Return the single word OK.",
        system_prompt=(
            "You are a concise response endpoint. "
            "Return only the final answer requested by the user. "
            "Do not include analysis, a thinking process, or an explanation."
        ),
        max_tokens=256,
    )

    print("\nLIVE INFERENCE SUCCESS")
    print("Returned model:", result.model)
    print("Latency:", result.latency_ms, "ms")
    print("Input tokens:", result.input_tokens)
    print("Output tokens:", result.output_tokens)
    print("Finish reason:", result.finish_reason)
    print("Response:", repr(result.text))

    if result.text.strip() == "OK":
        print("FORMAT CHECK: PASSED")
    else:
        print("FORMAT CHECK: FAILED — model did not return exactly OK")

except ProviderError as exc:
    print("\nLIVE INFERENCE FAILED")
    print(str(exc))


