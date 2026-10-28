"""Deterministic, explainable routing for AgentTune.

Supports:
1. Baseline routing ('baseline' / 'all_super'): stronger model for every task.
2. Predefined complexity-label routing ('labelled'): reproducible benchmark reference.
3. Experimental heuristic prompt classification ('heuristic'): transparent rule-based
   difficulty estimator for unseen prompts, evaluated independently via router_evaluation.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RoutingDecision:
    model_kind: str
    complexity: str
    score: int
    reasons: tuple[str, ...]
    policy: str = "heuristic"


# Signals that often indicate multi-step reasoning or diagnosis.
COMPLEX_PHRASES = (
    "ranked hypotheses",
    "root cause",
    "trade-off",
    "tradeoff",
    "compare",
    "diagnostic experiment",
    "controlled experiment",
    "evaluation plan",
    "regression analysis",
    "rollback",
    "context truncation",
    "multiple constraints",
    "step by step",
    "design an architecture",
    "propose a safe optimization",
    "retry policy",
    "exponential backoff",
    "retry budget",
    "amplify an outage",
    "controlled optimization plan",
    "unnecessary llm calls",
    "evidence needed to distinguish",
    "regional network issues",
    "configuration drift",
    "dependency health",
)

COMPLEX_ACTIONS = (
    "design",
    "diagnose",
    "evaluate",
    "analyze",
    "optimise",
    "optimize",
    "compare",
    "investigate",
    "trace",
    "propose",
    "distinguish",
    "interact",
)

COMPLEX_CONNECTORS = (
    " and ",
    " then ",
    " while ",
    " after ",
    " whereas ",
)


def classify_prompt(prompt: str, threshold: int = 3) -> RoutingDecision:
    """Classify a prompt using transparent heuristic signals.

    Experimental feature for unseen prompts: this is a lexical/structural
    difficulty heuristic, not a validated semantic classifier.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if threshold < 1:
        raise ValueError("threshold must be at least 1")

    text = " ".join(prompt.lower().split())
    score = 0
    reasons: list[str] = []

    phrase_hits = [phrase for phrase in COMPLEX_PHRASES if phrase in text]
    if phrase_hits:
        score += min(2 * len(phrase_hits), 4)
        reasons.append(
            "Complex reasoning signals: " + ", ".join(phrase_hits[:3])
        )

    action_hits = [word for word in COMPLEX_ACTIONS if word in text]
    if len(action_hits) >= 2:
        score += 2
        reasons.append(
            "Multiple reasoning actions: " + ", ".join(action_hits[:3])
        )

    numbered_requirements = sum(
        marker in text
        for marker in ("1.", "2.", "3.", "first,", "second,", "finally,")
    )
    if numbered_requirements >= 2:
        score += 1
        reasons.append("Several explicit ordered requirements")

    connector_hits = sum(
        connector in f" {text} " for connector in COMPLEX_CONNECTORS
    )
    if connector_hits >= 3:
        score += 1
        reasons.append("Multiple linked conditions or steps")

    if len(text.split()) >= 45:
        score += 1
        reasons.append("Long prompt with potentially broader scope")

    if score >= threshold:
        return RoutingDecision(
            model_kind="super",
            complexity="complex",
            score=score,
            reasons=tuple(
                reasons or [f"Complexity score ({score}) reached threshold ({threshold})"]
            ),
            policy=f"heuristic_t{threshold}",
        )

    return RoutingDecision(
        model_kind="nano",
        complexity="routine",
        score=score,
        reasons=tuple(
            reasons or [f"No strong complexity signals detected (score {score} < {threshold})"]
        ),
        policy=f"heuristic_t{threshold}",
    )


def select_model_for_task(
    task: dict[str, Any],
    strategy: str = "routed",
    routing_policy: str = "labelled",
    complexity_threshold: int = 3,
) -> RoutingDecision:
    """Select the target model and produce an auditable routing reason for a task."""
    if strategy == "baseline" or routing_policy == "all_super":
        return RoutingDecision(
            model_kind="super",
            complexity=str(task.get("complexity", "complex")),
            score=100,
            reasons=("Baseline policy: use the stronger model for every task.",),
            policy="baseline",
        )

    if routing_policy == "all_nano":
        return RoutingDecision(
            model_kind="nano",
            complexity="routine",
            score=0,
            reasons=("All-nano candidate policy: use the lightweight model for every task.",),
            policy="all_nano",
        )

    if routing_policy == "heuristic":
        decision = classify_prompt(
            str(task.get("prompt", "")), threshold=complexity_threshold
        )
        reason_str = (
            f"Experimental heuristic classifier (score={decision.score}, "
            f"threshold={complexity_threshold}) predicted '{decision.complexity}': "
            + "; ".join(decision.reasons)
        )
        return RoutingDecision(
            model_kind=decision.model_kind,
            complexity=decision.complexity,
            score=decision.score,
            reasons=(reason_str,),
            policy=f"heuristic_t{complexity_threshold}",
        )

    # Default 'labelled' routing policy: uses benchmark predefined task labels.
    label = str(task.get("complexity", "complex"))
    if label == "complex":
        return RoutingDecision(
            model_kind="super",
            complexity="complex",
            score=10,
            reasons=("Complexity label is 'complex'; use the stronger model.",),
            policy="labelled",
        )
    return RoutingDecision(
        model_kind="nano",
        complexity="routine",
        score=0,
        reasons=("Complexity label is 'routine'; use the lightweight model.",),
        policy="labelled",
    )
