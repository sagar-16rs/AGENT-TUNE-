
import pytest

from app.optimizer import (
    ExperimentMetrics,
    GatePolicy,
    evaluate_candidate,
)


@pytest.fixture
def baseline():
    return ExperimentMetrics(
        quality=0.90,
        latency_ms=1000,
        estimated_cost_usd=0.010,
        successful_tasks=9,
        total_tasks=10,
    )


def test_accepts_candidate_that_passes_quality_gates(baseline):
    candidate = ExperimentMetrics(
        quality=0.91,
        latency_ms=700,
        estimated_cost_usd=0.007,
        successful_tasks=9,
        total_tasks=10,
    )

    decision = evaluate_candidate(
        baseline, candidate, GatePolicy()
    )

    assert decision.accepted is True
    assert decision.active_configuration == "candidate"


def test_rejects_quality_regression(baseline):
    candidate = ExperimentMetrics(
        quality=0.85,
        latency_ms=500,
        estimated_cost_usd=0.005,
        successful_tasks=8,
        total_tasks=10,
    )

    decision = evaluate_candidate(
        baseline, candidate, GatePolicy()
    )

    assert decision.accepted is False
    assert decision.active_configuration == "baseline"
    assert any("Quality dropped" in r for r in decision.reasons)


def test_rejects_candidate_below_minimum_quality(baseline):
    candidate = ExperimentMetrics(
        quality=0.60,
        latency_ms=400,
        estimated_cost_usd=0.004,
        successful_tasks=6,
        total_tasks=10,
    )

    decision = evaluate_candidate(
        baseline, candidate, GatePolicy(minimum_quality=0.70)
    )

    assert decision.accepted is False
    assert decision.active_configuration == "baseline"


def test_can_require_cost_improvement(baseline):
    candidate = ExperimentMetrics(
        quality=0.90,
        latency_ms=900,
        estimated_cost_usd=0.010,
        successful_tasks=9,
        total_tasks=10,
    )

    decision = evaluate_candidate(
        baseline,
        candidate,
        GatePolicy(require_cost_improvement=True),
    )

    assert decision.accepted is False


def test_rejects_invalid_metrics(baseline):
    candidate = ExperimentMetrics(
        quality=1.2,
        latency_ms=500,
        estimated_cost_usd=0.005,
        successful_tasks=9,
        total_tasks=10,
    )

    with pytest.raises(ValueError):
        evaluate_candidate(baseline, candidate, GatePolicy())

def test_fast_but_lower_quality_candidate_is_rejected(baseline):
    """Speed cannot compensate for a quality regression."""
    candidate = ExperimentMetrics(
        quality=0.75,
        latency_ms=200,
        estimated_cost_usd=0.002,
        successful_tasks=7,
        total_tasks=10,
    )

    decision = evaluate_candidate(
        baseline,
        candidate,
        GatePolicy(
            minimum_quality=0.70,
            maximum_quality_drop=0.02,
        ),
    )

    assert decision.accepted is False
    assert decision.active_configuration == "baseline"
    assert any(
        "Quality dropped" in reason
        for reason in decision.reasons
    )


def test_candidate_at_allowed_quality_drop_can_pass(baseline):
    """A drop exactly at the configured limit is allowed."""
    candidate = ExperimentMetrics(
        quality=0.88,
        latency_ms=800,
        estimated_cost_usd=0.008,
        successful_tasks=9,
        total_tasks=10,
    )

    decision = evaluate_candidate(
        baseline,
        candidate,
        GatePolicy(
            minimum_quality=0.70,
            maximum_quality_drop=0.02,
        ),
    )

    assert decision.accepted is True
    assert decision.active_configuration == "candidate"


def test_unknown_cost_is_not_treated_as_zero_and_cannot_pass_cost_gate(baseline):
    candidate = ExperimentMetrics(
        quality=0.90,
        latency_ms=900,
        estimated_cost_usd=None,
        successful_tasks=9,
        total_tasks=10,
    )

    decision = evaluate_candidate(
        baseline,
        candidate,
        GatePolicy(require_cost_improvement=True),
    )

    assert decision.accepted is False
    assert decision.cost_change_percent is None
    assert any("cost is unknown" in reason for reason in decision.reasons)


def test_unknown_baseline_cost_does_not_produce_cost_delta():
    baseline = ExperimentMetrics(
        quality=0.90,
        latency_ms=1000,
        estimated_cost_usd=None,
        successful_tasks=9,
        total_tasks=10,
    )
    candidate = ExperimentMetrics(
        quality=0.90,
        latency_ms=900,
        estimated_cost_usd=0.005,
        successful_tasks=9,
        total_tasks=10,
    )

    decision = evaluate_candidate(
        baseline, candidate, GatePolicy(require_cost_improvement=False)
    )

    assert decision.accepted is True
    assert decision.cost_change_percent is None


def test_rejects_truncated_candidate_by_default(baseline):
    candidate = ExperimentMetrics(
        quality=0.92,
        latency_ms=700,
        estimated_cost_usd=0.007,
        successful_tasks=9,
        total_tasks=10,
        truncation_rate=0.1,
    )

    decision = evaluate_candidate(baseline, candidate, GatePolicy())

    assert decision.accepted is False
    assert decision.active_configuration == "baseline"
    assert any("truncation rate" in reason.lower() for reason in decision.reasons)


def test_rejects_safety_noncompliance_by_default(baseline):
    candidate = ExperimentMetrics(
        quality=0.92,
        latency_ms=700,
        estimated_cost_usd=0.007,
        successful_tasks=9,
        total_tasks=10,
        safety_compliance_rate=0.9,
    )

    decision = evaluate_candidate(baseline, candidate, GatePolicy())

    assert decision.accepted is False
    assert decision.active_configuration == "baseline"
    assert any("safety compliance" in reason.lower() for reason in decision.reasons)


def test_gate_policy_rejects_invalid_truncation_limit():
    with pytest.raises(ValueError, match="maximum_truncation_rate"):
        GatePolicy(maximum_truncation_rate=1.1)
