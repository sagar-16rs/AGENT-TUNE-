"""Evaluate the experimental heuristic router against the labelled benchmark."""

from __future__ import annotations

from app.router import classify_prompt
from app.tasks import TASKS


def evaluate_router(
    tasks: list[dict] | None = None,
    threshold: int = 3,
) -> dict:
    """Measure heuristic routing accuracy, confusion matrix, and precision/recall against task labels."""
    tasks = TASKS if tasks is None else tasks

    if not tasks:
        raise ValueError("tasks must not be empty")

    correct = 0
    confusion = {
        "routine": {"routine": 0, "complex": 0},
        "complex": {"routine": 0, "complex": 0},
    }
    predictions = []

    for task in tasks:
        expected = task["complexity"]
        if expected not in {"routine", "complex"}:
            raise ValueError(f"Invalid complexity label: {expected}")

        decision = classify_prompt(task["prompt"], threshold=threshold)
        predicted = decision.complexity
        is_correct = predicted == expected
        correct += int(is_correct)
        confusion[expected][predicted] += 1

        predictions.append(
            {
                "task_id": task["id"],
                "expected": expected,
                "predicted": predicted,
                "correct": is_correct,
                "model_kind": decision.model_kind,
                "score": decision.score,
                "reasons": list(decision.reasons),
            }
        )

    tp_complex = confusion["complex"]["complex"]
    fp_complex = confusion["routine"]["complex"]
    fn_complex = confusion["complex"]["routine"]

    precision_complex = (
        tp_complex / (tp_complex + fp_complex)
        if (tp_complex + fp_complex) > 0
        else 0.0
    )
    recall_complex = (
        tp_complex / (tp_complex + fn_complex)
        if (tp_complex + fn_complex) > 0
        else 0.0
    )
    f1_complex = (
        2 * precision_complex * recall_complex / (precision_complex + recall_complex)
        if (precision_complex + recall_complex) > 0
        else 0.0
    )
    routine_routed = confusion["routine"]["routine"] + confusion["complex"]["routine"]

    return {
        "task_count": len(tasks),
        "threshold": threshold,
        "correct_count": correct,
        "accuracy": round(correct / len(tasks), 4),
        "precision_complex": round(precision_complex, 4),
        "recall_complex": round(recall_complex, 4),
        "f1_complex": round(f1_complex, 4),
        "routine_routing_rate": round(routine_routed / len(tasks), 4),
        "confusion_matrix": confusion,
        "predictions": predictions,
        "experimental": True,
        "note": (
            "Accuracy is measured against the supplied 12-task benchmark labels. "
            "It does not establish generalization to unseen production prompts. "
            "False negatives on complex tasks (routing complex prompts to Nano) "
            "risk quality regressions unless caught by fallback or acceptance gates."
        ),
    }
