"""Statistical helpers, percentiles, confidence intervals, cold-start separation, and paired task analysis."""

from __future__ import annotations

import math
from statistics import mean, median, stdev
from typing import Any, Iterable

# Two-sided 95% Student's t critical values for df = 1..15 (fallback to 1.96 for larger df)
_T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
}


def percentile(sorted_samples: list[float], q: float) -> float:
    """Compute linear-interpolated percentile for sorted_samples with q in [0, 1]."""
    if not sorted_samples:
        raise ValueError("Cannot compute percentile of empty sequence.")
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    pos = q * (len(sorted_samples) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_samples[lo]
    weight = pos - lo
    return sorted_samples[lo] * (1.0 - weight) + sorted_samples[hi] * weight


def summarize(values: Iterable[float]) -> dict[str, Any]:
    """Summarize a non-empty collection of numeric trial measurements."""
    samples = [float(value) for value in values]

    if not samples:
        raise ValueError("At least one trial measurement is required.")

    if not all(math.isfinite(value) for value in samples):
        raise ValueError("Trial measurements must be finite numbers.")

    n = len(samples)
    sorted_vals = sorted(samples)
    m = mean(samples)
    med = median(samples)
    sd = stdev(samples) if n >= 2 else None

    cv = (sd / m) if (sd is not None and m > 0) else None
    p50 = percentile(sorted_vals, 0.50)
    p95 = percentile(sorted_vals, 0.95)

    ci95_low = None
    ci95_high = None
    margin_of_error = None
    if sd is not None and n >= 2:
        t_val = _T_CRIT_95.get(n - 1, 1.96)
        margin_of_error = t_val * (sd / math.sqrt(n))
        ci95_low = m - margin_of_error
        ci95_high = m + margin_of_error

    if n == 1:
        sample_note = (
            "Single trial (n=1): variance, latency CV, and confidence intervals cannot be estimated."
        )
    elif n < 5:
        sample_note = (
            f"Small sample (n={n} trials): wide 95% confidence interval; interpret differences cautiously."
        )
    else:
        sample_note = f"Multi-trial sample (n={n} trials) suitable for stability and interval estimation."

    return {
        "count": n,
        "mean": m,
        "median": med,
        "standard_deviation": sd,
        "coefficient_of_variation": round(cv, 4) if cv is not None else None,
        "minimum": min(samples),
        "maximum": max(samples),
        "p50": round(p50, 4),
        "p95": round(p95, 4),
        "ci95_low": round(ci95_low, 4) if ci95_low is not None else None,
        "ci95_high": round(ci95_high, 4) if ci95_high is not None else None,
        "margin_of_error": (
            round(margin_of_error, 4) if margin_of_error is not None else None
        ),
        "sample_size_sufficient": n >= 5,
        "sample_size_note": sample_note,
    }


def analyze_cold_start(trial_latencies: Iterable[float]) -> dict[str, Any]:
    """Separate first-trial (cold-start) latency from steady-state trials (trials 2..N)."""
    samples = [float(v) for v in trial_latencies]
    if not samples:
        return {
            "cold_start_ms": None,
            "steady_state_mean_ms": None,
            "cold_start_delta_percent": None,
            "note": "No trial observations available.",
        }
    cold = samples[0]
    if len(samples) < 2:
        return {
            "cold_start_ms": round(cold, 2),
            "steady_state_mean_ms": None,
            "cold_start_delta_percent": None,
            "note": "At least 2 trials are needed to separate cold-start from steady-state latency.",
        }
    steady = mean(samples[1:])
    delta_pct = ((cold - steady) / steady * 100.0) if steady > 0 else 0.0
    return {
        "cold_start_ms": round(cold, 2),
        "steady_state_mean_ms": round(steady, 2),
        "cold_start_delta_percent": round(delta_pct, 2),
        "note": (
            "Trial 1 is reported as cold-start; Trials 2..N represent steady-state mean."
        ),
    }


def compare_paired_tasks(
    baseline_trials: list[dict[str, Any]],
    candidate_trials: list[dict[str, Any]],
) -> dict[str, Any]:
    """Perform paired per-task comparison between baseline and candidate across trials."""
    if not baseline_trials or not candidate_trials:
        return {
            "paired_task_count": 0,
            "paired_tasks": [],
            "note": "Missing trial data for paired comparison.",
        }

    base_by_task: dict[str, list[dict[str, Any]]] = {}
    cand_by_task: dict[str, list[dict[str, Any]]] = {}

    for report in baseline_trials:
        for row in report.get("results", []):
            tid = row.get("task_id")
            if tid:
                base_by_task.setdefault(tid, []).append(row)

    for report in candidate_trials:
        for row in report.get("results", []):
            tid = row.get("task_id")
            if tid:
                cand_by_task.setdefault(tid, []).append(row)

    common_ids = [tid for tid in base_by_task if tid in cand_by_task]
    if not common_ids:
        return {
            "paired_task_count": 0,
            "paired_tasks": [],
            "note": "No matching task_ids found across strategies.",
        }

    paired_rows: list[dict[str, Any]] = []
    q_deltas: list[float] = []
    lat_deltas: list[float] = []
    q_wins = 0
    q_ties = 0
    q_losses = 0
    lat_wins = 0

    for tid in common_ids:
        b_rows = base_by_task[tid]
        c_rows = cand_by_task[tid]
        b_q = mean(float(r.get("criterion_coverage", 0.0)) for r in b_rows)
        c_q = mean(float(r.get("criterion_coverage", 0.0)) for r in c_rows)
        b_lat = mean(float(r.get("latency_ms", 0.0)) for r in b_rows)
        c_lat = mean(float(r.get("latency_ms", 0.0)) for r in c_rows)

        q_diff = c_q - b_q
        lat_diff = c_lat - b_lat
        lat_red_pct = ((b_lat - c_lat) / b_lat * 100.0) if b_lat > 0 else None

        q_deltas.append(q_diff)
        lat_deltas.append(lat_diff)

        if q_diff > 1e-6:
            q_wins += 1
        elif q_diff < -1e-6:
            q_losses += 1
        else:
            q_ties += 1

        if lat_diff < -1e-6:
            lat_wins += 1

        fallbacks = sum(1 for r in c_rows if r.get("fallback_triggered"))
        paired_rows.append(
            {
                "task_id": tid,
                "complexity": c_rows[0].get("complexity", "unknown"),
                "candidate_model_kind": c_rows[0].get("model_kind", "unknown"),
                "baseline_quality_mean": round(b_q, 3),
                "candidate_quality_mean": round(c_q, 3),
                "quality_delta": round(q_diff, 3),
                "baseline_latency_mean_ms": round(b_lat, 2),
                "candidate_latency_mean_ms": round(c_lat, 2),
                "latency_delta_ms": round(lat_diff, 2),
                "latency_reduction_percent": (
                    round(lat_red_pct, 2) if lat_red_pct is not None else None
                ),
                "candidate_fallbacks": fallbacks,
            }
        )

    q_summary = summarize(q_deltas) if q_deltas else None
    lat_summary = summarize(lat_deltas) if lat_deltas else None

    return {
        "paired_task_count": len(common_ids),
        "quality_wins": q_wins,
        "quality_ties": q_ties,
        "quality_losses": q_losses,
        "latency_wins": lat_wins,
        "mean_paired_quality_delta": (
            round(q_summary["mean"], 4) if q_summary else 0.0
        ),
        "paired_quality_ci95": (
            [q_summary["ci95_low"], q_summary["ci95_high"]]
            if q_summary and q_summary["ci95_low"] is not None
            else None
        ),
        "mean_paired_latency_delta_ms": (
            round(lat_summary["mean"], 2) if lat_summary else 0.0
        ),
        "paired_tasks": paired_rows,
        "note": (
            "Paired task analysis matches each task_id across baseline and candidate "
            "to isolate per-task regressions and speedups."
        ),
    }
