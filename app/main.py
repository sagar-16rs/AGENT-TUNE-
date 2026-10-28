"""FastAPI application and HTTP endpoints for AgentTune."""

from __future__ import annotations

import inspect
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import redact_secrets, settings
from app.evaluator import EVALUATOR_VERSION, run_strategy
from app.optimizer import (
    ExperimentMetrics,
    GatePolicy,
    diagnose_workflow,
    evaluate_candidate,
    evaluate_latency_stability,
    propose_candidate_configs,
)
from app.provider import ProviderError
from app.router_evaluation import evaluate_router
from app.statistics import analyze_cold_start, compare_paired_tasks, summarize
from app.storage import (
    append_experiment,
    get_experiment_by_id,
    list_annotations,
    read_experiments,
    save_annotation,
)
from app.tasks import BENCHMARK_VERSION, TASKS

logger = logging.getLogger("agenttune.api")

BASE = Path(__file__).parent
PROJECT_ROOT = BASE.parent
DATA_DIR = PROJECT_ROOT / "data"
HISTORY_FILE = DATA_DIR / "experiments.jsonl"
DB_FILE = DATA_DIR / "agenttune.db"

app = FastAPI(
    title="AgentTune",
    version="1.0.0",
    description="Autonomous Evidence-Driven AI Workflow Optimizer",
)

app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


class PricingOverride(BaseModel):
    nano_input_price: float = Field(default=0.0, ge=0.0)
    nano_output_price: float = Field(default=0.0, ge=0.0)
    super_input_price: float = Field(default=0.0, ge=0.0)
    super_output_price: float = Field(default=0.0, ge=0.0)


class BenchmarkRequest(BaseModel):
    include_outputs: bool = True
    mode: str = "mock"
    routing_policy: str = "labelled"
    complexity_threshold: int = Field(default=3, ge=1, le=10)
    enable_fallback: bool = True
    enable_llm_judge: bool = False
    minimum_quality: float = Field(default=0.70, ge=0, le=1)
    maximum_quality_drop: float = Field(default=0.02, ge=0, le=1)
    trials: int = Field(default=1, ge=1, le=10)
    maximum_latency_cv: float = Field(default=0.20, ge=0, le=10)
    maximum_failure_rate: float = Field(default=1.0, ge=0, le=1)
    minimum_format_compliance: float = Field(default=0.80, ge=0, le=1)
    maximum_truncation_rate: float = Field(default=0.0, ge=0, le=1)
    require_safety_compliance: bool = True
    require_cost_improvement: bool = False
    require_latency_improvement: bool = False
    pricing: Optional[PricingOverride] = None


class OptimizeRequest(BaseModel):
    mode: str = "mock"
    trials: int = Field(default=2, ge=1, le=5)
    max_candidates: int = Field(default=4, ge=1, le=4)
    minimum_quality: float = Field(default=0.70, ge=0, le=1)
    maximum_quality_drop: float = Field(default=0.02, ge=0, le=1)
    maximum_latency_cv: float = Field(default=0.20, ge=0, le=10)
    maximum_failure_rate: float = Field(default=0.25, ge=0, le=1)
    minimum_format_compliance: float = Field(default=0.80, ge=0, le=1)
    maximum_truncation_rate: float = Field(default=0.0, ge=0, le=1)
    require_safety_compliance: bool = True
    pricing: Optional[PricingOverride] = None


class AnnotationRequest(BaseModel):
    experiment_id: str = Field(..., min_length=1)
    task_id: str = Field(..., min_length=1)
    strategy: str = Field(default="routed", min_length=1)
    verdict: str = Field(default="pass")
    human_score: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: str = Field(default="", max_length=1000)
    reviewer: str = Field(default="human-reviewer", max_length=120)


def _compact(report: dict[str, Any], include_outputs: bool) -> dict[str, Any]:
    if include_outputs:
        return report

    return {
        **report,
        "results": [
            {key: value for key, value in row.items() if key != "output"}
            for row in report.get("results", [])
        ],
    }


def _metrics(report: dict[str, Any]) -> ExperimentMetrics:
    rows = report.get("results", [])
    threshold = getattr(settings, "quality_threshold", 0.70)

    successful = sum(
        float(row.get("criterion_coverage", 0.0)) >= threshold for row in rows
    )

    cost = report.get("total_cost_usd")
    n = len(rows) or 1
    degraded_count = report.get(
        "degraded_count",
        sum(1 for row in rows if row.get("degraded", False)),
    )
    format_compliant_count = report.get(
        "format_compliant_count",
        sum(1 for row in rows if row.get("format_compliant", True)),
    )
    output_limit_count = report.get(
        "output_limit_count",
        sum(1 for row in rows if row.get("output_limit_reached", False)),
    )
    safety_pass_count = report.get(
        "safety_pass_count",
        sum(1 for row in rows if row.get("safety_passed", True)),
    )

    return ExperimentMetrics(
        quality=float(report.get("average_criterion_coverage", 0.0)),
        latency_ms=float(report.get("total_latency_ms", 0.0)),
        estimated_cost_usd=float(cost) if cost is not None else None,
        successful_tasks=successful,
        total_tasks=len(rows),
        failure_rate=round(degraded_count / n, 4),
        format_compliance_rate=round(format_compliant_count / n, 4),
        truncation_rate=round(output_limit_count / n, 4),
        safety_compliance_rate=round(safety_pass_count / n, 4),
    )


def _append_history(record: dict[str, Any]) -> None:
    append_experiment(record, HISTORY_FILE, DB_FILE)


def _read_history(limit: int = 50, mode: str | None = None) -> list[dict[str, Any]]:
    return read_experiments(HISTORY_FILE, DB_FILE, limit=limit, mode=mode)


def _reduction_percent(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or before == 0:
        return None
    return round((before - after) / before * 100, 2)


def _mean_metrics(
    reports: list[dict[str, Any]],
    latency_stats: dict[str, Any],
    quality_stats: dict[str, Any],
    cost_stats: dict[str, Any] | None = None,
) -> ExperimentMetrics:
    """Build gate metrics using mean latency, mean quality, and mean reliability across trials."""
    per_trial = [_metrics(r) for r in reports]
    first_metrics = per_trial[0]
    n_trials = len(per_trial)

    avg_failure_rate = sum(m.failure_rate for m in per_trial) / n_trials
    avg_format_rate = sum(m.format_compliance_rate for m in per_trial) / n_trials
    avg_truncation_rate = sum(m.truncation_rate for m in per_trial) / n_trials
    avg_safety_rate = sum(m.safety_compliance_rate for m in per_trial) / n_trials

    mean_cost = (
        float(cost_stats["mean"])
        if cost_stats and cost_stats.get("mean") is not None
        else None
    )

    return ExperimentMetrics(
        quality=float(quality_stats["mean"]),
        latency_ms=float(latency_stats["mean"]),
        estimated_cost_usd=mean_cost,
        successful_tasks=first_metrics.successful_tasks,
        total_tasks=first_metrics.total_tasks,
        failure_rate=round(avg_failure_rate, 4),
        format_compliance_rate=round(avg_format_rate, 4),
        truncation_rate=round(avg_truncation_rate, 4),
        safety_compliance_rate=round(avg_safety_rate, 4),
    )


def _invoke_strategy(
    strategy: str,
    mode: str,
    *,
    routing_policy: str = "labelled",
    complexity_threshold: int = 3,
    enable_fallback: bool = True,
    enable_llm_judge: bool = False,
    pricing_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Call run_strategy while remaining compatible with 2-arg monkeypatched test doubles."""
    sig = inspect.signature(run_strategy)
    has_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if "routing_policy" in sig.parameters or has_kwargs:
        return run_strategy(
            strategy,
            mode,
            routing_policy=routing_policy,
            complexity_threshold=complexity_threshold,
            enable_fallback=enable_fallback,
            enable_llm_judge=enable_llm_judge,
            pricing_override=pricing_override,
        )
    return run_strategy(strategy, mode)


@app.get("/", response_class=HTMLResponse)
def index():
    return (BASE / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    nano_ok = bool(
        getattr(settings, "nano_model", "")
        and not settings.nano_model.startswith("replace-with")
    )
    super_ok = bool(
        getattr(settings, "super_model", "")
        and not settings.super_model.startswith("replace-with")
    )
    pricing_ok = bool(
        getattr(settings, "nano_input_price", 0) > 0
        and getattr(settings, "nano_output_price", 0) > 0
        and getattr(settings, "super_input_price", 0) > 0
        and getattr(settings, "super_output_price", 0) > 0
    )
    return {
        "status": "ok",
        "api_key_configured": bool(getattr(settings, "api_key", "")),
        "nano_model_configured": nano_ok,
        "super_model_configured": super_ok,
        "pricing_configured": pricing_ok,
        "nano_model": settings.nano_model if nano_ok else None,
        "super_model": settings.super_model if super_ok else None,
        "task_count": len(TASKS),
        "benchmark_version": BENCHMARK_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "default_benchmark_mode": "mock",
        "history_file": str(HISTORY_FILE),
        "sqlite_db": str(DB_FILE),
    }


@app.get("/api/tasks")
def tasks():
    return [
        {
            "id": task["id"],
            "complexity": task["complexity"],
            "domain": task.get("domain", "general"),
            "prompt": task["prompt"],
            "criteria": task["criteria"],
            "rubric": task.get("rubric", {}),
            "reference_notes": task.get("reference_notes", ""),
        }
        for task in TASKS
    ]


@app.get("/api/router/evaluate")
def router_evaluation_endpoint(
    threshold: int = Query(default=3, ge=1, le=10),
):
    return evaluate_router(threshold=threshold)


@app.get("/api/experiments")
def experiments(
    limit: int = 50,
    mode: Optional[str] = Query(default=None),
):
    if not 1 <= limit <= 500:
        raise HTTPException(
            status_code=400,
            detail="limit must be between 1 and 500",
        )
    if mode is not None and mode not in {"mock", "live"}:
        raise HTTPException(
            status_code=400,
            detail="mode filter must be 'mock' or 'live'",
        )

    records = _read_history(limit=limit, mode=mode)
    return {"experiments": records, "count": len(records)}


@app.get("/api/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    rec = get_experiment_by_id(experiment_id, HISTORY_FILE, DB_FILE)
    if rec is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return rec


@app.post("/api/annotations")
def create_annotation(req: AnnotationRequest):
    if req.verdict.lower() not in {"pass", "borderline", "fail"}:
        raise HTTPException(
            status_code=400,
            detail="verdict must be 'pass', 'borderline', or 'fail'",
        )
    saved = save_annotation(
        db_path=DB_FILE,
        experiment_id=req.experiment_id,
        task_id=req.task_id,
        strategy=req.strategy,
        verdict=req.verdict,
        human_score=req.human_score,
        notes=req.notes,
        reviewer=req.reviewer,
    )
    return {"annotation": saved}


@app.get("/api/annotations")
def get_annotations(
    experiment_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
):
    items = list_annotations(DB_FILE, experiment_id=experiment_id, limit=limit)
    return {"annotations": items, "count": len(items)}


@app.post("/api/benchmark")
def benchmark(request: BenchmarkRequest):
    if request.mode not in {"mock", "live"}:
        raise HTTPException(
            status_code=400,
            detail="mode must be mock or live",
        )

    if request.routing_policy not in {
        "labelled",
        "heuristic",
        "all_nano",
        "all_super",
    }:
        raise HTTPException(
            status_code=400,
            detail="routing_policy must be 'labelled', 'heuristic', 'all_nano', or 'all_super'",
        )

    if request.mode == "live" and not (
        getattr(settings, "api_key", "")
        and getattr(settings, "nano_model", "")
        and not str(getattr(settings, "nano_model", "")).startswith("replace-with")
        and getattr(settings, "super_model", "")
        and not str(getattr(settings, "super_model", "")).startswith("replace-with")
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Live mode requires NEBIUS_API_KEY and both exact model IDs "
                "in .env. Use Mock mode until access is ready."
            ),
        )

    pricing_dict = (
        request.pricing.model_dump()
        if request.pricing is not None and hasattr(request.pricing, "model_dump")
        else (request.pricing.dict() if request.pricing is not None else None)
    )

    try:
        baseline_trials = [
            _invoke_strategy(
                "baseline",
                request.mode,
                routing_policy="all_super",
                complexity_threshold=request.complexity_threshold,
                enable_fallback=False,
                enable_llm_judge=request.enable_llm_judge,
                pricing_override=pricing_dict,
            )
            for _ in range(request.trials)
        ]
        candidate_trials = [
            _invoke_strategy(
                "routed",
                request.mode,
                routing_policy=request.routing_policy,
                complexity_threshold=request.complexity_threshold,
                enable_fallback=request.enable_fallback,
                enable_llm_judge=request.enable_llm_judge,
                pricing_override=pricing_dict,
            )
            for _ in range(request.trials)
        ]

        baseline = baseline_trials[0]
        candidate = candidate_trials[0]

        baseline_latency_stats = summarize(
            report["total_latency_ms"] for report in baseline_trials
        )
        candidate_latency_stats = summarize(
            report["total_latency_ms"] for report in candidate_trials
        )

        baseline_quality_stats = summarize(
            report["average_criterion_coverage"]
            for report in baseline_trials
        )
        candidate_quality_stats = summarize(
            report["average_criterion_coverage"]
            for report in candidate_trials
        )

        baseline_cold_start = analyze_cold_start(
            report["total_latency_ms"] for report in baseline_trials
        )
        candidate_cold_start = analyze_cold_start(
            report["total_latency_ms"] for report in candidate_trials
        )
        paired_analysis = compare_paired_tasks(baseline_trials, candidate_trials)
        diagnostics = diagnose_workflow(baseline, candidate)

        cost_is_known = (
            all(
                report.get("total_cost_usd") is not None
                for report in baseline_trials
            )
            and all(
                report.get("total_cost_usd") is not None
                for report in candidate_trials
            )
        )

        baseline_cost_stats = (
            summarize(
                report["total_cost_usd"] for report in baseline_trials
            )
            if cost_is_known
            else None
        )
        candidate_cost_stats = (
            summarize(
                report["total_cost_usd"] for report in candidate_trials
            )
            if cost_is_known
            else None
        )

        baseline_metrics = _mean_metrics(
            baseline_trials,
            baseline_latency_stats,
            baseline_quality_stats,
            baseline_cost_stats,
        )
        candidate_metrics = _mean_metrics(
            candidate_trials,
            candidate_latency_stats,
            candidate_quality_stats,
            candidate_cost_stats,
        )

        candidate_stability_passed, candidate_stability_reason = (
            evaluate_latency_stability(
                candidate_latency_stats,
                maximum_coefficient_of_variation=request.maximum_latency_cv,
            )
        )

        policy = GatePolicy(
            minimum_quality=request.minimum_quality,
            maximum_quality_drop=request.maximum_quality_drop,
            require_cost_improvement=request.require_cost_improvement and cost_is_known,
            require_latency_improvement=request.require_latency_improvement,
            maximum_failure_rate=request.maximum_failure_rate,
            minimum_format_compliance=request.minimum_format_compliance,
            maximum_truncation_rate=request.maximum_truncation_rate,
            require_safety_compliance=request.require_safety_compliance,
        )

        quality_decision = evaluate_candidate(
            baseline=baseline_metrics,
            candidate=candidate_metrics,
            policy=policy,
            baseline_name="baseline",
            candidate_name="routed",
        )

        quality_gate_passed = quality_decision.accepted
        accepted = quality_gate_passed and candidate_stability_passed

        decision_reasons = list(quality_decision.reasons)
        if request.require_cost_improvement and not cost_is_known:
            decision_reasons.append(
                "Cost-improvement gate could not be verified because model pricing is unconfigured."
            )
            accepted = False

        if not candidate_stability_passed:
            decision_reasons.append(
                "Latency-stability gate failed: "
                f"{candidate_stability_reason}"
            )

        if accepted:
            decision_reasons.append(
                "Latency-stability gate passed: "
                f"{candidate_stability_reason}"
            )

        active_configuration = "routed" if accepted else "baseline"

    except ProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Benchmark failed: {type(exc).__name__}: {exc}",
        ) from exc

    quality_delta_pp = round(
        (
            candidate_quality_stats["mean"]
            - baseline_quality_stats["mean"]
        )
        * 100,
        2,
    )

    baseline_latency_mean = baseline_latency_stats["mean"]
    candidate_latency_mean = candidate_latency_stats["mean"]

    baseline_cost_mean = (
        baseline_cost_stats["mean"] if baseline_cost_stats else None
    )
    candidate_cost_mean = (
        candidate_cost_stats["mean"] if candidate_cost_stats else None
    )

    total_fallbacks = sum(int(r.get("fallback_count", 0)) for r in candidate_trials)
    total_retries = sum(
        int(r.get("provider_retries", 0))
        for r in [*baseline_trials, *candidate_trials]
    )

    gate_breakdown = {
        "minimum_quality_passed": candidate_metrics.quality >= request.minimum_quality,
        "quality_drop_passed": (
            candidate_metrics.quality - baseline_metrics.quality
            >= -request.maximum_quality_drop - 1e-12
        ),
        "latency_stability_passed": candidate_stability_passed,
        "failure_rate_passed": (
            candidate_metrics.failure_rate <= request.maximum_failure_rate + 1e-12
        ),
        "format_compliance_passed": (
            candidate_metrics.format_compliance_rate
            >= request.minimum_format_compliance - 1e-12
        ),
    }

    warning = (
        "SIMULATED RUN: outputs, latency, and token counts are synthetic. "
        if request.mode == "mock"
        else ""
    )
    warning += (
        "Quality uses literal phrase coverage, not semantic correctness. "
        "Acceptance requires both the configured quality gates and the "
        "latency-stability gate to pass. At least two trials are required "
        "to establish latency stability. Acceptance applies to this "
        "benchmark run only; it does not deploy or change production."
    )

    record = redact_secrets(
        {
            "experiment_id": str(uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark_version": BENCHMARK_VERSION,
            "evaluator_version": EVALUATOR_VERSION,
            "mode": request.mode,
            "simulated": request.mode == "mock",
            "trials": request.trials,
            "baseline_strategy": "baseline",
            "candidate_strategy": "routed",
            "routing_policy": request.routing_policy,
            "complexity_threshold": request.complexity_threshold,
            "enable_fallback": request.enable_fallback,
            "models": {
                "nano": getattr(settings, "nano_model", "") or "SIMULATED-NANO",
                "super": getattr(settings, "super_model", "") or "SIMULATED-SUPER",
            },
            "policy": {
                "minimum_quality": request.minimum_quality,
                "maximum_quality_drop": request.maximum_quality_drop,
                "maximum_latency_cv": request.maximum_latency_cv,
                "maximum_failure_rate": request.maximum_failure_rate,
                "minimum_format_compliance": request.minimum_format_compliance,
            },
            "baseline_quality": baseline_quality_stats["mean"],
            "candidate_quality": candidate_quality_stats["mean"],
            "quality_delta_percentage_points": quality_delta_pp,
            "baseline_quality_stats": baseline_quality_stats,
            "candidate_quality_stats": candidate_quality_stats,
            "baseline_latency_ms": baseline_latency_mean,
            "candidate_latency_ms": candidate_latency_mean,
            "latency_reduction_percent": _reduction_percent(
                baseline_latency_mean,
                candidate_latency_mean,
            ),
            "baseline_latency_stats": baseline_latency_stats,
            "candidate_latency_stats": candidate_latency_stats,
            "baseline_cold_start": baseline_cold_start,
            "candidate_cold_start": candidate_cold_start,
            "maximum_latency_cv": request.maximum_latency_cv,
            "candidate_latency_stability_passed": candidate_stability_passed,
            "candidate_latency_stability_reason": candidate_stability_reason,
            "cost_is_known": cost_is_known,
            "baseline_cost_usd": baseline_cost_mean,
            "candidate_cost_usd": candidate_cost_mean,
            "baseline_cost_stats": baseline_cost_stats,
            "candidate_cost_stats": candidate_cost_stats,
            "cost_reduction_percent": _reduction_percent(
                baseline_cost_mean,
                candidate_cost_mean,
            ),
            "candidate_fallback_count": total_fallbacks,
            "provider_retries": total_retries,
            "gate_breakdown": gate_breakdown,
            "quality_gate_passed": quality_gate_passed,
            "accepted": accepted,
            "active_configuration": active_configuration,
            "decision_reasons": decision_reasons,
        }
    )

    try:
        _append_history(record)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not persist experiment history: {exc}",
        ) from exc

    return redact_secrets(
        {
            "experiment": record,
            "baseline": _compact(baseline, request.include_outputs),
            "routed": _compact(candidate, request.include_outputs),
            "paired_analysis": paired_analysis,
            "diagnostics": diagnostics,
            "comparison": {
                "coverage_delta_percentage_points": quality_delta_pp,
                "latency_reduction_percent": record["latency_reduction_percent"],
                "cost_reduction_percent": record["cost_reduction_percent"],
                "cost_is_known": cost_is_known,
                "mode": request.mode,
                "simulated": request.mode == "mock",
                "trials": request.trials,
                "routing_policy": request.routing_policy,
                "enable_fallback": request.enable_fallback,
                "baseline_latency_stats": baseline_latency_stats,
                "candidate_latency_stats": candidate_latency_stats,
                "baseline_quality_stats": baseline_quality_stats,
                "candidate_quality_stats": candidate_quality_stats,
                "baseline_cold_start": baseline_cold_start,
                "candidate_cold_start": candidate_cold_start,
                "quality_threshold": request.minimum_quality,
                "maximum_quality_drop": request.maximum_quality_drop,
                "gate_breakdown": gate_breakdown,
                "quality_gate_passed": quality_gate_passed,
                "accepted": accepted,
                "decision": (
                    "CANDIDATE ACCEPTED"
                    if accepted
                    else "CANDIDATE REJECTED — KEEP BASELINE"
                ),
                "active_configuration": active_configuration,
                "decision_reasons": decision_reasons,
                "warning": warning,
                "maximum_latency_cv": request.maximum_latency_cv,
                "candidate_latency_stability_passed": candidate_stability_passed,
                "candidate_latency_stability_reason": candidate_stability_reason,
            },
        }
    )


@app.post("/api/optimize")
def optimize_workflow(request: OptimizeRequest):
    """Execute the bounded Measure -> Diagnose -> Propose -> Evaluate -> Gate -> Retain loop."""
    if request.mode not in {"mock", "live"}:
        raise HTTPException(status_code=400, detail="mode must be mock or live")

    if request.mode == "live" and not (
        getattr(settings, "api_key", "")
        and getattr(settings, "nano_model", "")
        and not str(getattr(settings, "nano_model", "")).startswith("replace-with")
        and getattr(settings, "super_model", "")
        and not str(getattr(settings, "super_model", "")).startswith("replace-with")
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Live mode requires NEBIUS_API_KEY and both exact model IDs in .env."
            ),
        )

    pricing_dict = (
        request.pricing.model_dump()
        if request.pricing is not None and hasattr(request.pricing, "model_dump")
        else (request.pricing.dict() if request.pricing is not None else None)
    )

    try:
        # 1. Measure baseline once across the requested trial count
        baseline_trials = [
            _invoke_strategy(
                "baseline",
                request.mode,
                routing_policy="all_super",
                enable_fallback=False,
                pricing_override=pricing_dict,
            )
            for _ in range(request.trials)
        ]
        baseline_latency_stats = summarize(
            r["total_latency_ms"] for r in baseline_trials
        )
        baseline_quality_stats = summarize(
            r["average_criterion_coverage"] for r in baseline_trials
        )
        base_cost_known = all(
            r.get("total_cost_usd") is not None for r in baseline_trials
        )
        baseline_cost_stats = (
            summarize(r["total_cost_usd"] for r in baseline_trials)
            if base_cost_known
            else None
        )
        baseline_metrics = _mean_metrics(
            baseline_trials,
            baseline_latency_stats,
            baseline_quality_stats,
            baseline_cost_stats,
        )

        # 2. Diagnose baseline workflow bottlenecks
        diagnosis = diagnose_workflow(baseline_trials[0])

        # 3. Propose bounded candidate configurations
        proposals = propose_candidate_configs()[: request.max_candidates]
        evaluated_candidates: list[dict[str, Any]] = []

        policy = GatePolicy(
            minimum_quality=request.minimum_quality,
            maximum_quality_drop=request.maximum_quality_drop,
            maximum_failure_rate=request.maximum_failure_rate,
            minimum_format_compliance=request.minimum_format_compliance,
            maximum_truncation_rate=request.maximum_truncation_rate,
            require_safety_compliance=request.require_safety_compliance,
        )

        # 4. Evaluate each proposed candidate and apply acceptance gates
        for prop in proposals:
            cand_trials = [
                _invoke_strategy(
                    "routed",
                    request.mode,
                    routing_policy=prop["routing_policy"],
                    complexity_threshold=prop["complexity_threshold"],
                    enable_fallback=prop["enable_fallback"],
                    pricing_override=pricing_dict,
                )
                for _ in range(request.trials)
            ]
            c_lat_stats = summarize(r["total_latency_ms"] for r in cand_trials)
            c_qual_stats = summarize(
                r["average_criterion_coverage"] for r in cand_trials
            )
            c_cost_known = base_cost_known and all(
                r.get("total_cost_usd") is not None for r in cand_trials
            )
            c_cost_stats = (
                summarize(r["total_cost_usd"] for r in cand_trials)
                if c_cost_known
                else None
            )
            c_metrics = _mean_metrics(
                cand_trials, c_lat_stats, c_qual_stats, c_cost_stats
            )

            stab_passed, stab_reason = evaluate_latency_stability(
                c_lat_stats,
                maximum_coefficient_of_variation=request.maximum_latency_cv,
            )
            q_decision = evaluate_candidate(
                baseline=baseline_metrics,
                candidate=c_metrics,
                policy=policy,
                baseline_name="baseline",
                candidate_name=prop["candidate_id"],
            )
            cand_accepted = q_decision.accepted and stab_passed
            reasons = list(q_decision.reasons)
            if not stab_passed:
                reasons.append(f"Latency-stability gate failed: {stab_reason}")
            else:
                reasons.append(f"Latency-stability gate passed: {stab_reason}")

            lat_red = _reduction_percent(
                baseline_latency_stats["mean"], c_lat_stats["mean"]
            )
            cost_red = _reduction_percent(
                baseline_cost_stats["mean"] if baseline_cost_stats else None,
                c_cost_stats["mean"] if c_cost_stats else None,
            )
            fallbacks = sum(int(r.get("fallback_count", 0)) for r in cand_trials)

            evaluated_candidates.append(
                {
                    **prop,
                    "quality_mean": round(c_qual_stats["mean"], 4),
                    "quality_delta_pp": round(
                        (c_qual_stats["mean"] - baseline_quality_stats["mean"])
                        * 100,
                        2,
                    ),
                    "latency_mean_ms": round(c_lat_stats["mean"], 2),
                    "latency_cv": c_lat_stats["coefficient_of_variation"],
                    "latency_reduction_percent": lat_red,
                    "cost_mean_usd": (
                        round(c_cost_stats["mean"], 8) if c_cost_stats else None
                    ),
                    "cost_reduction_percent": cost_red,
                    "fallback_count": fallbacks,
                    "format_compliance_rate": c_metrics.format_compliance_rate,
                    "failure_rate": c_metrics.failure_rate,
                    "quality_gate_passed": q_decision.accepted,
                    "stability_gate_passed": stab_passed,
                    "accepted": cand_accepted,
                    "reasons": reasons,
                }
            )

        # 5. Select the best accepted candidate (preferring highest quality, then lowest latency)
        passing = [c for c in evaluated_candidates if c["accepted"]]
        passing.sort(
            key=lambda c: (-c["quality_mean"], c["latency_mean_ms"])
        )
        recommended = passing[0] if passing else None
        retained_config = (
            recommended["candidate_id"] if recommended else "baseline"
        )

        return redact_secrets(
            {
                "optimization_id": str(uuid4()),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "mode": request.mode,
                "simulated": request.mode == "mock",
                "trials": request.trials,
                "baseline_summary": {
                    "quality_mean": round(baseline_quality_stats["mean"], 4),
                    "latency_mean_ms": round(baseline_latency_stats["mean"], 2),
                    "cost_mean_usd": (
                        round(baseline_cost_stats["mean"], 8)
                        if baseline_cost_stats
                        else None
                    ),
                },
                "diagnosis": diagnosis,
                "candidates_evaluated": len(evaluated_candidates),
                "candidates": evaluated_candidates,
                "recommended_candidate": recommended,
                "retained_configuration": retained_config,
                "decision": (
                    f"RETAIN CANDIDATE: {recommended['name']}"
                    if recommended
                    else "ALL CANDIDATES REJECTED — RETAIN BASELINE"
                ),
                "note": (
                    "Bounded optimization loop evaluated candidate routing policies against "
                    "the baseline. Recommendation applies to this benchmark evaluation only; "
                    "production changes require human approval."
                ),
            }
        )
    except ProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Optimization loop failed: {type(exc).__name__}: {exc}",
        ) from exc
