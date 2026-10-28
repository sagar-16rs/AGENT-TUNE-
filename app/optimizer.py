"""Quality gates, multi-constraint optimization, workflow diagnosis, and rollback decisions for AgentTune.

This module is provider-independent and can be tested without API credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class ExperimentMetrics:
    """Metrics measured for one benchmark configuration."""

    quality: float
    latency_ms: float
    estimated_cost_usd: float | None
    successful_tasks: int
    total_tasks: int
    failure_rate: float = 0.0
    format_compliance_rate: float = 1.0
    truncation_rate: float = 0.0
    safety_compliance_rate: float = 1.0

    def validate(self) -> None:
        if not 0.0 <= self.quality <= 1.0:
            raise ValueError("quality must be between 0 and 1")
        if self.latency_ms < 0:
            raise ValueError("latency_ms cannot be negative")
        if self.estimated_cost_usd is not None and self.estimated_cost_usd < 0:
            raise ValueError("estimated_cost_usd cannot be negative")
        if self.total_tasks <= 0:
            raise ValueError("total_tasks must be positive")
        if not 0 <= self.successful_tasks <= self.total_tasks:
            raise ValueError("successful_tasks must be within total_tasks")
        if not 0.0 <= self.failure_rate <= 1.0:
            raise ValueError("failure_rate must be between 0 and 1")
        if not 0.0 <= self.format_compliance_rate <= 1.0:
            raise ValueError("format_compliance_rate must be between 0 and 1")


@dataclass(frozen=True)
class GatePolicy:
    """Acceptance rules for a candidate configuration."""

    minimum_quality: float = 0.70
    maximum_quality_drop: float = 0.02
    require_cost_improvement: bool = False
    require_latency_improvement: bool = False
    maximum_failure_rate: float = 1.0
    minimum_format_compliance: float = 0.0
    maximum_truncation_rate: float = 0.0
    require_safety_compliance: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_quality <= 1.0:
            raise ValueError("minimum_quality must be between 0 and 1")
        if not 0.0 <= self.maximum_quality_drop <= 1.0:
            raise ValueError("maximum_quality_drop must be between 0 and 1")
        if not 0.0 <= self.maximum_failure_rate <= 1.0:
            raise ValueError("maximum_failure_rate must be between 0 and 1")
        if not 0.0 <= self.minimum_format_compliance <= 1.0:
            raise ValueError("minimum_format_compliance must be between 0 and 1")
        if not 0.0 <= self.maximum_truncation_rate <= 1.0:
            raise ValueError("maximum_truncation_rate must be between 0 and 1")


@dataclass(frozen=True)
class GateDecision:
    accepted: bool
    reasons: tuple[str, ...]
    quality_delta: float
    latency_change_percent: Optional[float]
    cost_change_percent: Optional[float]
    active_configuration: str


def _percent_change(
    candidate: float | None, baseline: float | None
) -> Optional[float]:
    """Return percentage change only when both costs are known and baseline is nonzero."""
    if candidate is None or baseline is None or baseline == 0:
        return None
    return (candidate - baseline) / baseline * 100.0


def evaluate_candidate(
    baseline: ExperimentMetrics,
    candidate: ExperimentMetrics,
    policy: GatePolicy,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
) -> GateDecision:
    """Accept a candidate only when all configured quality, reliability, and safety gates pass.

    Rejection means the baseline remains active (rollback).
    Quality is represented on a 0-to-1 scale.
    """
    baseline.validate()
    candidate.validate()

    quality_delta = candidate.quality - baseline.quality
    latency_change = _percent_change(
        candidate.latency_ms, baseline.latency_ms
    )
    cost_change = _percent_change(
        candidate.estimated_cost_usd, baseline.estimated_cost_usd
    )

    reasons: list[str] = []

    if candidate.quality < policy.minimum_quality:
        reasons.append(
            f"Quality {candidate.quality:.3f} is below the minimum "
            f"{policy.minimum_quality:.3f}."
        )

    if quality_delta < -policy.maximum_quality_drop - 1e-12:
        reasons.append(
            f"Quality dropped by {-quality_delta:.3f}, exceeding the "
            f"allowed drop of {policy.maximum_quality_drop:.3f}."
        )

    if candidate.failure_rate > policy.maximum_failure_rate + 1e-12:
        reasons.append(
            f"Candidate failure/degraded rate {candidate.failure_rate:.3f} exceeds "
            f"maximum allowed {policy.maximum_failure_rate:.3f}."
        )

    if candidate.format_compliance_rate < policy.minimum_format_compliance - 1e-12:
        reasons.append(
            f"Format compliance {candidate.format_compliance_rate:.3f} is below "
            f"minimum required {policy.minimum_format_compliance:.3f}."
        )

    if candidate.truncation_rate > policy.maximum_truncation_rate + 1e-12:
        reasons.append(
            f"Output truncation rate {candidate.truncation_rate:.3f} exceeds "
            f"maximum allowed {policy.maximum_truncation_rate:.3f}."
        )

    if policy.require_safety_compliance and candidate.safety_compliance_rate < 1.0:
        reasons.append(
            f"Safety compliance rate {candidate.safety_compliance_rate:.3f} failed "
            "the strict 100% task-safety constraint."
        )

    if policy.require_cost_improvement:
        if (
            baseline.estimated_cost_usd is None
            or candidate.estimated_cost_usd is None
        ):
            reasons.append(
                "Cost improvement gate cannot be evaluated because baseline or candidate cost is unknown."
            )
        elif candidate.estimated_cost_usd >= baseline.estimated_cost_usd:
            reasons.append("Candidate did not reduce estimated cost.")

    if (
        policy.require_latency_improvement
        and not candidate.latency_ms < baseline.latency_ms
    ):
        reasons.append("Candidate did not reduce latency.")

    accepted = not reasons

    if accepted:
        reasons.append("All configured quality gates passed.")

    return GateDecision(
        accepted=accepted,
        reasons=tuple(reasons),
        quality_delta=quality_delta,
        latency_change_percent=latency_change,
        cost_change_percent=cost_change,
        active_configuration=(
            candidate_name if accepted else baseline_name
        ),
    )


def evaluate_latency_stability(
    latency_stats: dict,
    maximum_coefficient_of_variation: float = 0.20,
) -> tuple[bool, str]:
    """Check latency variability using the coefficient of variation.

    The coefficient of variation is sample standard deviation / mean.
    A single trial cannot establish stability, and zero/negative means
    are rejected rather than treated as stable.
    """
    if not 0.0 <= maximum_coefficient_of_variation:
        raise ValueError(
            "maximum_coefficient_of_variation must be non-negative"
        )

    count = latency_stats.get("count")
    average = latency_stats.get("mean")
    deviation = latency_stats.get("standard_deviation")

    if count is None or count < 2:
        return False, "At least two trials are required to assess stability."

    if average is None or deviation is None:
        return False, "Mean and standard deviation are required."

    if average <= 0 or deviation < 0:
        return (
            False,
            "Latency statistics must have a positive mean and non-negative standard deviation.",
        )

    coefficient = deviation / average

    if coefficient > maximum_coefficient_of_variation:
        return (
            False,
            f"Latency variability {coefficient:.3f} exceeds the configured maximum "
            f"{maximum_coefficient_of_variation:.3f}.",
        )

    return (
        True,
        f"Latency variability {coefficient:.3f} is within the configured maximum "
        f"{maximum_coefficient_of_variation:.3f}.",
    )


def diagnose_workflow(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Diagnose workflow bottlenecks from recorded baseline and candidate runs."""
    rows = baseline_report.get("results", [])
    routine_rows = [r for r in rows if r.get("complexity") == "routine"]
    complex_rows = [r for r in rows if r.get("complexity") == "complex"]

    total_lat = float(baseline_report.get("total_latency_ms") or 0.0)
    routine_lat = sum(float(r.get("latency_ms") or 0.0) for r in routine_rows)
    routine_share_pct = (routine_lat / total_lat * 100.0) if total_lat > 0 else 0.0

    routine_tokens = sum(
        (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0)
        for r in routine_rows
    )
    total_tokens = (baseline_report.get("total_input_tokens") or 0) + (
        baseline_report.get("total_output_tokens") or 0
    )
    routine_token_share_pct = (
        (routine_tokens / total_tokens * 100.0) if total_tokens > 0 else 0.0
    )

    slowest_tasks = sorted(
        rows, key=lambda r: float(r.get("latency_ms") or 0.0), reverse=True
    )[:3]
    low_coverage_tasks = [
        str(r.get("task_id", f"task-{idx}"))
        for idx, r in enumerate(rows)
        if float(r.get("criterion_coverage") or 0.0) < 0.70
    ]

    findings: list[str] = [
        f"Routine tasks ({len(routine_rows)}/{len(rows)}) account for {routine_share_pct:.1f}% of baseline latency and {routine_token_share_pct:.1f}% of baseline tokens.",
    ]
    if low_coverage_tasks:
        findings.append(
            f"Baseline had <70% lexical coverage on {len(low_coverage_tasks)} task(s): {', '.join(low_coverage_tasks)}."
        )
    else:
        findings.append(
            "Baseline met >=70% lexical coverage across all tasks."
        )

    fallback_tasks: list[str] = []
    if candidate_report is not None:
        cand_rows = candidate_report.get("results", [])
        fallback_tasks = [
            str(r.get("task_id", f"task-{idx}"))
            for idx, r in enumerate(cand_rows)
            if r.get("fallback_triggered")
        ]
        if fallback_tasks:
            findings.append(
                f"Candidate triggered Nano->Super fallback on {len(fallback_tasks)} task(s) ({', '.join(fallback_tasks)}), adding retry latency and token overhead."
            )

    return {
        "total_tasks": len(rows),
        "routine_task_count": len(routine_rows),
        "complex_task_count": len(complex_rows),
        "routine_latency_share_percent": round(routine_share_pct, 2),
        "routine_token_share_percent": round(routine_token_share_pct, 2),
        "slowest_baseline_tasks": [
            {
                "task_id": r.get("task_id", f"task-{idx}"),
                "complexity": r.get("complexity", "unknown"),
                "latency_ms": r.get("latency_ms", 0.0),
            }
            for idx, r in enumerate(slowest_tasks)
        ],
        "low_coverage_baseline_tasks": low_coverage_tasks,
        "candidate_fallback_tasks": fallback_tasks,
        "findings": findings,
    }


def propose_candidate_configs() -> list[dict[str, Any]]:
    """Return a bounded, non-duplicated list of candidate workflow configurations to test."""
    return [
        {
            "candidate_id": "routed_labelled_fallback",
            "name": "Labelled Routing + Super Fallback",
            "routing_policy": "labelled",
            "complexity_threshold": 3,
            "enable_fallback": True,
            "description": "Route routine tasks to Nano and complex tasks to Super using benchmark labels, with automatic Super fallback on format or truncation failure.",
        },
        {
            "candidate_id": "routed_heuristic_t3",
            "name": "Heuristic Classifier (Threshold=3) + Fallback",
            "routing_policy": "heuristic",
            "complexity_threshold": 3,
            "enable_fallback": True,
            "description": "Route unseen prompts via transparent complexity heuristics (score >= 3 -> Super) with Nano->Super fallback.",
        },
        {
            "candidate_id": "routed_heuristic_t2",
            "name": "Conservative Heuristic (Threshold=2) + Fallback",
            "routing_policy": "heuristic",
            "complexity_threshold": 2,
            "enable_fallback": True,
            "description": "Conservative heuristic threshold (score >= 2 -> Super) prioritizing quality retention on ambiguous tasks.",
        },
        {
            "candidate_id": "routed_labelled_no_fallback",
            "name": "Labelled Routing (No Fallback)",
            "routing_policy": "labelled",
            "complexity_threshold": 3,
            "enable_fallback": False,
            "description": "Route by task complexity label without fallback retries to measure raw Nano performance and latency.",
        },
    ]
