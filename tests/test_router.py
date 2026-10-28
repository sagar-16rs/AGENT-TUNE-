
import pytest

from app.router import classify_prompt


def test_empty_prompt_is_rejected():
    with pytest.raises(ValueError):
        classify_prompt("   ")


def test_simple_prompt_routes_to_lightweight_model():
    decision = classify_prompt(
        "Explain what an HTTP 429 response means."
    )

    assert decision.model_kind == "nano"
    assert decision.complexity == "routine"


def test_multi_hypothesis_debugging_routes_to_stronger_model():
    decision = classify_prompt(
        "Compare configuration drift, dependency health, and regional "
        "network issues. Give ranked hypotheses and a diagnostic experiment."
    )

    assert decision.model_kind == "super"
    assert decision.complexity == "complex"
    assert decision.reasons


def test_routing_is_deterministic():
    prompt = (
        "Design an evaluation plan comparing latency, cost, and quality "
        "with regression analysis."
    )

    assert classify_prompt(prompt) == classify_prompt(prompt)
