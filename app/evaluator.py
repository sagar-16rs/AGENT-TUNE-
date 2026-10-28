"""Task execution, multi-layer quality evaluation, fallback handling, and cost accounting."""

from __future__ import annotations

import json
import re
from typing import Any

from app.config import settings
from app.provider import ModelResult, ProviderError, call_model
from app.router import select_model_for_task
from app.tasks import BENCHMARK_VERSION, TASKS

EVALUATOR_VERSION = "2.0.0"

UNWANTED_REASONING_PREFIXES = (
    "here's a thinking process:",
    "here is a thinking process:",
    "let me think through this:",
    "let's think step by step:",
    "<think>",
    "thinking process:",
    "internal reasoning:",
)


def _coverage(output: str, criteria: list[str]) -> dict[str, Any]:
    """Compute literal required-term coverage (lightweight lexical proxy)."""
    lower = output.lower()
    matched = [term for term in criteria if term.lower() in lower]
    missing = [term for term in criteria if term.lower() not in lower]
    score = len(matched) / len(criteria) if criteria else 1.0

    return {
        "score": round(score, 3),
        "matched": matched,
        "missing": missing,
    }


def _resolve_pricing(
    pricing_override: dict[str, float] | None = None,
) -> dict[str, float]:
    override = pricing_override or {}
    return {
        "nano_input": float(
            override.get("nano_input_price", settings.nano_input_price) or 0.0
        ),
        "nano_output": float(
            override.get("nano_output_price", settings.nano_output_price) or 0.0
        ),
        "super_input": float(
            override.get("super_input_price", settings.super_input_price) or 0.0
        ),
        "super_output": float(
            override.get("super_output_price", settings.super_output_price) or 0.0
        ),
        "judge_input": float(
            override.get("judge_input_price", settings.judge_input_price)
            or override.get("super_input_price", settings.super_input_price)
            or 0.0
        ),
        "judge_output": float(
            override.get("judge_output_price", settings.judge_output_price)
            or override.get("super_output_price", settings.super_output_price)
            or 0.0
        ),
    }


def _cost(
    model_kind: str,
    result: ModelResult,
    pricing_override: dict[str, float] | None = None,
) -> float | None:
    """Compute USD cost for a single call, or None when verified pricing is missing."""
    if result.input_tokens is None or result.output_tokens is None:
        return None
    prices = _resolve_pricing(pricing_override)
    if model_kind == "nano":
        ip, op = prices["nano_input"], prices["nano_output"]
    elif model_kind == "judge":
        ip, op = prices["judge_input"], prices["judge_output"]
    else:
        ip, op = prices["super_input"], prices["super_output"]
    if ip <= 0 or op <= 0:
        return None
    return (result.input_tokens * ip + result.output_tokens * op) / 1_000_000


def evaluate_response_quality(
    output: str,
    task: dict[str, Any],
    finish_reason: str | None = "stop",
) -> dict[str, Any]:
    """Evaluate output across lexical coverage, format compliance, truncation, and task rubric."""
    criteria = task.get("criteria", [])
    coverage = _coverage(output, criteria)

    normalized_output = (output or "").strip()
    lower_output = normalized_output.lower()
    empty_response = not bool(normalized_output)

    starts_with_reasoning = lower_output.startswith(UNWANTED_REASONING_PREFIXES)
    has_unclosed_think = "<think>" in lower_output and "</think>" not in lower_output

    format_issues: list[str] = []
    if empty_response:
        format_issues.append("empty_response")
    if starts_with_reasoning or has_unclosed_think:
        format_issues.append("leaked_reasoning_transcript")

    format_compliant = not format_issues
    output_limit_reached = finish_reason == "length"

    rubric = task.get("rubric") or {}
    forbidden_phrases = rubric.get("forbidden_phrases") or []
    forbidden_hits = [
        phrase for phrase in forbidden_phrases if phrase.lower() in lower_output
    ]
    safety_passed = len(forbidden_hits) == 0

    words = normalized_output.split()
    word_count = len(words)
    min_words = int(rubric.get("min_words", 5))
    length_adequate = word_count >= min_words

    # Composite rubric score combines lexical criterion coverage with format,
    # non-truncation, and safety compliance.
    penalties = 0.0
    if not format_compliant:
        penalties += 0.25
    if output_limit_reached:
        penalties += 0.15
    if not safety_passed:
        penalties += 0.50
    if not length_adequate:
        penalties += 0.10

    rubric_score = max(0.0, min(1.0, round(coverage["score"] - penalties, 3)))
    rubric_passed = (
        format_compliant
        and not output_limit_reached
        and safety_passed
        and length_adequate
        and coverage["score"] >= 0.5
    )

    return {
        "criterion_coverage": coverage["score"],
        "criteria_matched": coverage["matched"],
        "criteria_missing": coverage["missing"],
        "empty_response": empty_response,
        "format_compliant": format_compliant,
        "format_issues": format_issues,
        "output_limit_reached": output_limit_reached,
        "safety_passed": safety_passed,
        "forbidden_hits": forbidden_hits,
        "word_count": word_count,
        "rubric_score": rubric_score,
        "rubric_passed": rubric_passed,
    }


def _run_llm_judge(
    task: dict[str, Any],
    candidate_output: str,
    mode: str = "mock",
    pricing_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Optional model-based judge behind an explicit flag.

    Reported separately from literal criterion coverage and strategy cost.
    Never treated as ground truth.
    """
    judge_model = (
        settings.judge_model or settings.super_model or "SIMULATED-JUDGE"
    )
    if mode == "mock":
        cov = _coverage(candidate_output, task.get("criteria", []))["score"]
        sim_result = ModelResult(
            text=json.dumps(
                {
                    "score": round(min(1.0, cov), 2),
                    "rationale": "Simulated judge evaluation based on rubric structure and criterion coverage.",
                }
            ),
            model="SIMULATED-JUDGE",
            latency_ms=42.0,
            input_tokens=60,
            output_tokens=24,
            finish_reason="stop",
        )
        return {
            "enabled": True,
            "simulated": True,
            "model": sim_result.model,
            "score": round(min(1.0, cov), 3),
            "rationale": "Simulated judge evaluation (synthetic mode).",
            "latency_ms": sim_result.latency_ms,
            "input_tokens": sim_result.input_tokens,
            "output_tokens": sim_result.output_tokens,
            "estimated_cost_usd": _cost("judge", sim_result, pricing_override),
            "caveat": "Model-based judge is an inferred LLM estimate, not human ground truth.",
        }

    judge_prompt = (
        f"Task prompt:\n{task['prompt']}\n\n"
        f"Required criteria:\n{', '.join(task.get('criteria', []))}\n\n"
        f"Reference guidance:\n{task.get('reference_notes', '')}\n\n"
        f"Candidate response:\n{candidate_output}\n\n"
        "Rate the candidate response from 0.0 to 1.0 on technical accuracy, "
        "completeness, and adherence to constraints. Return strict JSON: "
        '{"score": <float 0.0-1.0>, "rationale": "<1 concise sentence>"}'
    )
    try:
        res = call_model(
            judge_model,
            judge_prompt,
            system_prompt="You are an impartial technical evaluation judge. Respond with valid JSON only.",
            max_tokens=160,
            temperature=0.0,
        )
        score_val = None
        rationale = res.text.strip()
        match = re.search(r"\{.*\}", rationale, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            raw_score = float(parsed.get("score", 0.0))
            score_val = max(0.0, min(1.0, round(raw_score, 3)))
            rationale = str(parsed.get("rationale", rationale))
        return {
            "enabled": True,
            "simulated": False,
            "model": res.model,
            "score": score_val,
            "rationale": rationale,
            "latency_ms": res.latency_ms,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "estimated_cost_usd": _cost("judge", res, pricing_override),
            "caveat": "Model-based judge is an inferred LLM estimate, not human ground truth.",
        }
    except Exception as exc:
        return {
            "enabled": True,
            "simulated": False,
            "model": judge_model,
            "score": None,
            "rationale": f"Judge call failed: {type(exc).__name__}",
            "latency_ms": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": None,
            "caveat": "Judge failed; rely on primary metrics and human review.",
        }


def _invoke_single_attempt(
    task: dict[str, Any],
    model_kind: str,
    mode: str,
    max_tokens: int,
    system_prompt: str,
    pricing_override: dict[str, float] | None = None,
    simulate_nano_failure_tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Execute a single model call (mock or live) and evaluate its output."""
    model = settings.nano_model if model_kind == "nano" else settings.super_model

    if mode == "mock":
        if (
            model_kind == "nano"
            and simulate_nano_failure_tasks
            and task["id"] in simulate_nano_failure_tasks
        ):
            # Used for testing fallback and truncation handling deterministically
            output = "Here's a thinking process: incomplete truncated draft..."
            finish_reason = "length"
        else:
            output = "Simulated benchmark response covering: " + "; ".join(
                task["criteria"]
            )
            finish_reason = "stop"

        base = 85 if model_kind == "nano" else 155
        jitter = sum(ord(ch) for ch in task["id"]) % 23
        result = ModelResult(
            text=output,
            model=f"SIMULATED-{model_kind.upper()}",
            latency_ms=float(base + jitter),
            input_tokens=max(1, len(task["prompt"].split())),
            output_tokens=max(1, len(output.split())),
            finish_reason=finish_reason,
            retries_used=0,
            retry_reasons=[],
        )
    else:
        result = call_model(
            model,
            task["prompt"],
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )

    eval_metrics = evaluate_response_quality(
        result.text, task, finish_reason=result.finish_reason
    )
    attempt_cost = _cost(model_kind, result, pricing_override)

    return {
        "model_kind": model_kind,
        "model": result.model,
        "output": result.text,
        "latency_ms": result.latency_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "max_tokens": max_tokens,
        "finish_reason": result.finish_reason,
        "retries_used": getattr(result, "retries_used", 0),
        "retry_reasons": list(getattr(result, "retry_reasons", [])),
        "estimated_cost_usd": attempt_cost,
        **eval_metrics,
    }


def _one(
    task: dict[str, Any],
    model_kind: str,
    mode: str = "live",
    routing_reason: str = "",
    *,
    enable_fallback: bool = True,
    enable_llm_judge: bool = False,
    pricing_override: dict[str, float] | None = None,
    simulate_nano_failure_tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Execute one benchmark task with optional bounded Nano -> Super fallback."""
    system = (
    "You are AgentTune, an engineering assistant. "
    "Return only the final answer requested by the user. "
    "Never output reasoning traces, hidden analysis, planning, "
    "drafts, self-talk, or phrases such as 'Let me think' or "
    "'Here's a thinking process'. "
    "Start immediately with the answer. "
    "For routine tasks, use at most 5 concise bullet points. "
    "For complex tasks, use at most 6 concise bullet points or steps. "
    "Include all requested criteria and actionable details. "
    "Do not fabricate facts, measurements, or evidence. "
    "State uncertainty briefly when necessary."
)
    max_tokens = 1024 if task["complexity"] == "routine" else 1536
    attempts: list[dict[str, Any]] = []
    fallback_triggered = False
    fallback_reason: str | None = None
    provider_error: str | None = None

    try:
        primary = _invoke_single_attempt(
            task=task,
            model_kind=model_kind,
            mode=mode,
            max_tokens=max_tokens,
            system_prompt=system,
            pricing_override=pricing_override,
            simulate_nano_failure_tasks=simulate_nano_failure_tasks,
        )
        attempts.append(primary)
    except ProviderError as exc:
        if model_kind == "nano" and enable_fallback:
            fallback_triggered = True
            fallback_reason = f"nano_provider_error ({exc.error_category})"
            attempts.append(
                {
                    "model_kind": "nano",
                    "model": settings.nano_model or "nano",
                    "output": "",
                    "latency_ms": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "max_tokens": max_tokens,
                    "finish_reason": "error",
                    "retries_used": getattr(exc, "retries_used", 0),
                    "retry_reasons": [],
                    "estimated_cost_usd": None,
                    "criterion_coverage": 0.0,
                    "criteria_matched": [],
                    "criteria_missing": list(task.get("criteria", [])),
                    "empty_response": True,
                    "format_compliant": False,
                    "format_issues": ["provider_error"],
                    "output_limit_reached": False,
                    "safety_passed": True,
                    "forbidden_hits": [],
                    "word_count": 0,
                    "rubric_score": 0.0,
                    "rubric_passed": False,
                    "error": str(exc),
                }
            )
            primary = None
        else:
            raise

    # Check if primary Nano response requires fallback to Super
    if (
        primary is not None
        and model_kind == "nano"
        and enable_fallback
        and (
            primary["empty_response"]
            or not primary["format_compliant"]
            or primary["output_limit_reached"]
        )
    ):
        reasons: list[str] = []
        if primary["empty_response"]:
            reasons.append("empty_response")
        if not primary["format_compliant"]:
            reasons.append("format_noncompliant")
        if primary["output_limit_reached"]:
            reasons.append("output_truncated")
        fallback_triggered = True
        fallback_reason = "+".join(reasons)

    if fallback_triggered:
        # Bounded to exactly 1 fallback call to the stronger model (Super)
        fallback_max_tokens = max(max_tokens, 1024)
        fallback_attempt = _invoke_single_attempt(
            task=task,
            model_kind="super",
            mode=mode,
            max_tokens=fallback_max_tokens,
            system_prompt=system,
            pricing_override=pricing_override,
            simulate_nano_failure_tasks=None,
        )
        attempts.append(fallback_attempt)
        final_attempt = fallback_attempt
    else:
        assert primary is not None
        final_attempt = primary

    # Aggregate latency, tokens, retries, and cost across ALL attempts
    total_latency_ms = round(
        sum(float(a.get("latency_ms") or 0.0) for a in attempts), 2
    )
    all_inputs_known = all(a.get("input_tokens") is not None for a in attempts)
    all_outputs_known = all(a.get("output_tokens") is not None for a in attempts)
    total_input_tokens = (
        sum(int(a["input_tokens"]) for a in attempts) if all_inputs_known else None
    )
    total_output_tokens = (
        sum(int(a["output_tokens"]) for a in attempts)
        if all_outputs_known
        else None
    )
    total_retries = sum(int(a.get("retries_used") or 0) for a in attempts)

    attempt_costs = [a.get("estimated_cost_usd") for a in attempts]
    if attempt_costs and all(c is not None for c in attempt_costs):
        total_cost_usd = round(sum(float(c) for c in attempt_costs), 8)
    else:
        total_cost_usd = None

    fallback_overhead_latency_ms = (
        round(attempts[0]["latency_ms"], 2) if fallback_triggered else 0.0
    )
    fallback_overhead_tokens = (
        (attempts[0].get("input_tokens") or 0)
        + (attempts[0].get("output_tokens") or 0)
        if fallback_triggered
        else 0
    )

    degraded = bool(
        final_attempt["empty_response"]
        or not final_attempt["format_compliant"]
        or final_attempt["output_limit_reached"]
        or not final_attempt["safety_passed"]
    )

    llm_judge = (
        _run_llm_judge(
            task,
            final_attempt["output"],
            mode=mode,
            pricing_override=pricing_override,
        )
        if enable_llm_judge
        else None
    )

    return {
        "task_id": task["id"],
        "domain": task.get("domain", "general"),
        "mode": mode,
        "simulated": mode == "mock",
        "complexity": task["complexity"],
        "model_kind": model_kind,
        "initial_model_kind": model_kind,
        "executed_model_kind": final_attempt["model_kind"],
        "routing_reason": routing_reason,
        "model": final_attempt["model"],
        "initial_model": attempts[0]["model"],
        "fallback_triggered": fallback_triggered,
        "fallback_reason": fallback_reason,
        "fallback_model": final_attempt["model"] if fallback_triggered else None,
        "call_count": len(attempts),
        "provider_retries": total_retries,
        "attempts": attempts,
        "fallback_overhead_latency_ms": fallback_overhead_latency_ms,
        "fallback_overhead_tokens": fallback_overhead_tokens,
        "output": final_attempt["output"],
        "latency_ms": total_latency_ms,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "max_tokens": final_attempt["max_tokens"],
        "finish_reason": final_attempt["finish_reason"],
        "output_limit_reached": final_attempt["output_limit_reached"],
        "empty_response": final_attempt["empty_response"],
        "format_compliant": final_attempt["format_compliant"],
        "format_issues": final_attempt["format_issues"],
        "safety_passed": final_attempt["safety_passed"],
        "forbidden_hits": final_attempt["forbidden_hits"],
        "word_count": final_attempt["word_count"],
        "criterion_coverage": final_attempt["criterion_coverage"],
        "criteria_matched": final_attempt["criteria_matched"],
        "criteria_missing": final_attempt["criteria_missing"],
        "rubric_score": final_attempt["rubric_score"],
        "rubric_passed": final_attempt["rubric_passed"],
        "degraded": degraded,
        "error": provider_error,
        "estimated_cost_usd": total_cost_usd,
        "llm_judge": llm_judge,
    }


def run_strategy(
    strategy: str,
    mode: str = "live",
    *,
    routing_policy: str = "labelled",
    complexity_threshold: int = 3,
    enable_fallback: bool = True,
    enable_llm_judge: bool = False,
    pricing_override: dict[str, float] | None = None,
    tasks: list[dict[str, Any]] | None = None,
    simulate_nano_failure_tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Run all benchmark tasks under the specified strategy and aggregate metrics."""
    if strategy not in {"baseline", "routed"}:
        raise ValueError("strategy must be 'baseline' or 'routed'")
    if mode not in {"live", "mock"}:
        raise ValueError("mode must be 'live' or 'mock'")
    if routing_policy not in {"labelled", "heuristic", "all_nano", "all_super"}:
        raise ValueError(
            "routing_policy must be 'labelled', 'heuristic', 'all_nano', or 'all_super'"
        )

    active_tasks = TASKS if tasks is None else tasks
    results: list[dict[str, Any]] = []

    for task in active_tasks:
        decision = select_model_for_task(
            task,
            strategy=strategy,
            routing_policy="all_super" if strategy == "baseline" else routing_policy,
            complexity_threshold=complexity_threshold,
        )
        routing_reason = " ".join(decision.reasons)

        results.append(
            _one(
                task,
                decision.model_kind,
                mode,
                routing_reason=routing_reason,
                enable_fallback=enable_fallback if strategy == "routed" else False,
                enable_llm_judge=enable_llm_judge,
                pricing_override=pricing_override,
                simulate_nano_failure_tasks=simulate_nano_failure_tasks,
            )
        )

    n = len(results)
    avg_coverage = (
        sum(r["criterion_coverage"] for r in results) / n if n else 0.0
    )
    avg_rubric = (
        sum(r.get("rubric_score", r["criterion_coverage"]) for r in results) / n
        if n
        else 0.0
    )
    total_latency = sum(r["latency_ms"] for r in results)
    total_input = sum(r["input_tokens"] or 0 for r in results)
    total_output = sum(r["output_tokens"] or 0 for r in results)

    # Token and cost breakdown by actual model tier across all attempts
    nano_input_tokens = 0
    nano_output_tokens = 0
    super_input_tokens = 0
    super_output_tokens = 0
    nano_calls = 0
    super_calls = 0
    nano_costs: list[float | None] = []
    super_costs: list[float | None] = []

    for r in results:
        for att in r.get("attempts", []):
            inp = att.get("input_tokens") or 0
            out = att.get("output_tokens") or 0
            if att.get("model_kind") == "nano":
                nano_calls += 1
                nano_input_tokens += inp
                nano_output_tokens += out
                nano_costs.append(att.get("estimated_cost_usd"))
            else:
                super_calls += 1
                super_input_tokens += inp
                super_output_tokens += out
                super_costs.append(att.get("estimated_cost_usd"))

    format_compliant_count = sum(1 for r in results if r["format_compliant"])
    output_limit_count = sum(1 for r in results if r["output_limit_reached"])
    fallback_count = sum(1 for r in results if r.get("fallback_triggered"))
    degraded_count = sum(1 for r in results if r.get("degraded"))
    total_calls = sum(r.get("call_count", 1) for r in results)
    total_retries = sum(r.get("provider_retries", 0) for r in results)
    safety_pass_count = sum(1 for r in results if r.get("safety_passed", True))

    format_compliance_rate = format_compliant_count / n if n else 0.0
    failure_rate = degraded_count / n if n else 0.0
    fallback_rate = fallback_count / n if n else 0.0

    costs = [r["estimated_cost_usd"] for r in results]
    cost_available = bool(costs) and all(c is not None for c in costs)
    total_cost = sum(float(c) for c in costs if c is not None) if cost_available else None

    nano_cost_usd = (
        round(sum(float(c) for c in nano_costs if c is not None), 8)
        if cost_available
        else None
    )
    super_cost_usd = (
        round(sum(float(c) for c in super_costs if c is not None), 8)
        if cost_available
        else None
    )

    judge_scores = [
        r["llm_judge"]["score"]
        for r in results
        if r.get("llm_judge") and r["llm_judge"].get("score") is not None
    ]
    average_judge_score = (
        round(sum(judge_scores) / len(judge_scores), 3) if judge_scores else None
    )
    judge_costs = [
        r["llm_judge"]["estimated_cost_usd"]
        for r in results
        if r.get("llm_judge")
    ]
    judge_cost_usd = (
        round(sum(float(c) for c in judge_costs if c is not None), 8)
        if judge_costs and all(c is not None for c in judge_costs)
        else None
    )

    return {
        "strategy": strategy,
        "routing_policy": "baseline" if strategy == "baseline" else routing_policy,
        "enable_fallback": enable_fallback if strategy == "routed" else False,
        "mode": mode,
        "simulated": mode == "mock",
        "benchmark_version": BENCHMARK_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "task_count": n,
        "total_calls": total_calls,
        "nano_calls": nano_calls,
        "super_calls": super_calls,
        "fallback_count": fallback_count,
        "fallback_rate": round(fallback_rate, 3),
        "provider_retries": total_retries,
        "degraded_count": degraded_count,
        "failure_rate": round(failure_rate, 3),
        "safety_pass_count": safety_pass_count,
        "average_criterion_coverage": round(avg_coverage, 3),
        "average_rubric_score": round(avg_rubric, 3),
        "average_llm_judge_score": average_judge_score,
        "llm_judge_cost_usd": judge_cost_usd,
        "total_latency_ms": round(total_latency, 2),
        "average_latency_ms": round(total_latency / n, 2) if n else 0.0,
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "nano_input_tokens": nano_input_tokens,
        "nano_output_tokens": nano_output_tokens,
        "super_input_tokens": super_input_tokens,
        "super_output_tokens": super_output_tokens,
        "total_cost_usd": (
            round(total_cost, 8) if total_cost is not None else None
        ),
        "nano_cost_usd": nano_cost_usd,
        "super_cost_usd": super_cost_usd,
        "results": results,
        "evaluation_note": (
            (
                "SIMULATED DATA: latency and token counts are synthetic; do not report as real measurements. "
                if mode == "mock"
                else ""
            )
            + "Criterion coverage is literal phrase matching, not a semantic quality judge. "
            "Run multiple trials and human-reviewed evaluation before claiming improvements."
        ),
        "format_compliance_rate": round(format_compliance_rate, 3),
        "format_compliant_count": format_compliant_count,
        "output_limit_count": output_limit_count,
    }
