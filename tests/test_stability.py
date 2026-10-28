
import pytest

from app.optimizer import evaluate_latency_stability


def test_accepts_stable_latency():
    accepted, reason = evaluate_latency_stability(
        {"count": 3, "mean": 100.0, "standard_deviation": 10.0}
    )
    assert accepted is True
    assert "within" in reason


def test_rejects_unstable_latency():
    accepted, reason = evaluate_latency_stability(
        {"count": 3, "mean": 100.0, "standard_deviation": 25.0}
    )
    assert accepted is False
    assert "exceeds" in reason


def test_rejects_single_trial():
    accepted, reason = evaluate_latency_stability(
        {"count": 1, "mean": 100.0, "standard_deviation": None}
    )
    assert accepted is False
    assert "two trials" in reason


def test_rejects_invalid_mean():
    accepted, reason = evaluate_latency_stability(
        {"count": 3, "mean": 0.0, "standard_deviation": 0.0}
    )
    assert accepted is False
    assert "positive mean" in reason


def test_rejects_negative_variability_limit():
    with pytest.raises(ValueError):
        evaluate_latency_stability(
            {"count": 3, "mean": 100.0, "standard_deviation": 10.0},
            maximum_coefficient_of_variation=-0.1,
        )
