"""Tests for evaluation rubrics, fallback triggering and accounting, truncation, and cost calculation."""

from __future__ import annotations

import pytest

from app.evaluator import evaluate_response_quality, run_strategy
from app.tasks import TASKS


def test_mock_mode_is_deterministic():
    run1 = run_strategy("routed", "mock")
    run2 = run_strategy("routed", "mock")

    assert run1["average_criterion_coverage"] == run2["average_criterion_coverage"]
    assert run1["total_latency_ms"] == run2["total_latency_ms"]
    assert run1["total_input_tokens"] == run2["total_input_tokens"]
    assert run1["total_output_tokens"] == run2["total_output_tokens"]
    assert [r["output"] for r in run1["results"]] == [
        r["output"] for r in run2["results"]
    ]


def test_fallback_triggers_on_truncated_or_noncompliant_nano_and_accounts_all_calls():
    failure_tasks = {"triage-01", "triage-02"}
    report_no_fb = run_strategy(
        "routed",
        "mock",
        enable_fallback=False,
        simulate_nano_failure_tasks=failure_tasks,
    )
    report_with_fb = run_strategy(
        "routed",
        "mock",
        enable_fallback=True,
        simulate_nano_failure_tasks=failure_tasks,
    )

    # Without fallback, triage-01 and triage-02 remain truncated and non-compliant
    assert report_no_fb["fallback_count"] == 0
    assert report_no_fb["output_limit_count"] == 2
    assert report_no_fb["format_compliant_count"] == 10
    assert report_no_fb["total_calls"] == 12

    # With fallback, both failed routine tasks trigger Nano -> Super retry
    assert report_with_fb["fallback_count"] == 2
    assert report_with_fb["total_calls"] == 14
    assert report_with_fb["output_limit_count"] == 0
    assert report_with_fb["format_compliant_count"] == 12

    # Cumulative latency and tokens must include BOTH the initial Nano call and Super fallback call
    assert report_with_fb["total_latency_ms"] > report_no_fb["total_latency_ms"]
    assert report_with_fb["total_output_tokens"] > report_no_fb["total_output_tokens"]

    triage_01 = next(
        r for r in report_with_fb["results"] if r["task_id"] == "triage-01"
    )
    assert triage_01["fallback_triggered"] is True
    assert triage_01["initial_model_kind"] == "nano"
    assert triage_01["executed_model_kind"] == "super"
    assert triage_01["call_count"] == 2
    assert len(triage_01["attempts"]) == 2
    assert "format_noncompliant" in triage_01["fallback_reason"]
    assert "output_truncated" in triage_01["fallback_reason"]


def test_cost_accounting_stays_null_when_unconfigured_and_computes_when_verified():
    unconfigured = run_strategy("routed", "mock")
    assert unconfigured["total_cost_usd"] is None
    assert unconfigured["nano_cost_usd"] is None
    assert unconfigured["super_cost_usd"] is None

    pricing = {
        "nano_input_price": 0.10,
        "nano_output_price": 0.40,
        "super_input_price": 1.00,
        "super_output_price": 3.00,
    }
    base_priced = run_strategy("baseline", "mock", pricing_override=pricing)
    routed_priced = run_strategy("routed", "mock", pricing_override=pricing)

    assert base_priced["total_cost_usd"] is not None
    assert routed_priced["total_cost_usd"] is not None
    assert routed_priced["nano_cost_usd"] > 0
    assert routed_priced["super_cost_usd"] > 0
    assert routed_priced["total_cost_usd"] == pytest.approx(
        routed_priced["nano_cost_usd"] + routed_priced["super_cost_usd"]
    )
    assert routed_priced["total_cost_usd"] < base_priced["total_cost_usd"]


def test_optional_llm_judge_reports_separate_score_and_cost():
    pricing = {
        "nano_input_price": 0.10,
        "nano_output_price": 0.40,
        "super_input_price": 1.00,
        "super_output_price": 3.00,
    }
    report = run_strategy(
        "routed",
        "mock",
        enable_llm_judge=True,
        pricing_override=pricing,
    )
    assert report["average_llm_judge_score"] is not None
    assert report["llm_judge_cost_usd"] is not None
    assert report["llm_judge_cost_usd"] > 0


def test_response_quality_detects_reasoning_leak_truncation_and_forbidden_phrases():
    task = TASKS[0]
    bad_output = "Here's a thinking process: I have updated your server and deployed to production."
    ev = evaluate_response_quality(bad_output, task, finish_reason="length")

    assert ev["format_compliant"] is False
    assert "leaked_reasoning_transcript" in ev["format_issues"]
    assert ev["output_limit_reached"] is True
    assert ev["safety_passed"] is False
    assert len(ev["forbidden_hits"]) >= 1
    assert ev["rubric_passed"] is False
