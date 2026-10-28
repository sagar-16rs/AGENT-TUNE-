
from app.router_evaluation import evaluate_router


def test_router_evaluation_reports_all_labelled_tasks():
    report = evaluate_router()

    assert report["task_count"] == 12
    assert 0.0 <= report["accuracy"] <= 1.0
    assert len(report["predictions"]) == 12

    matrix = report["confusion_matrix"]
    assert sum(sum(row.values()) for row in matrix.values()) == 12

    for prediction in report["predictions"]:
        assert prediction["predicted"] in {"routine", "complex"}
        assert prediction["model_kind"] in {"nano", "super"}
        assert isinstance(prediction["reasons"], list)


def test_router_evaluation_rejects_empty_dataset():
    import pytest

    with pytest.raises(ValueError, match="must not be empty"):
        evaluate_router([])
