import pytest

from app.statistics import analyze_cold_start, compare_paired_tasks, summarize


def test_summarize_multiple_trials():
    result = summarize([100, 200, 300])

    assert result["count"] == 3
    assert result["mean"] == pytest.approx(200)
    assert result["median"] == pytest.approx(200)
    assert result["minimum"] == 100
    assert result["maximum"] == 300
    assert result["standard_deviation"] == pytest.approx(100)
    assert result["coefficient_of_variation"] == pytest.approx(0.5)
    assert result["p50"] == pytest.approx(200)
    assert result["p95"] == pytest.approx(290)
    assert result["ci95_low"] is not None
    assert result["ci95_high"] is not None
    assert result["ci95_low"] < 200 < result["ci95_high"]
    assert result["sample_size_sufficient"] is False


def test_summarize_single_trial():
    result = summarize([125])

    assert result["count"] == 1
    assert result["mean"] == 125
    assert result["median"] == 125
    assert result["standard_deviation"] is None
    assert result["coefficient_of_variation"] is None
    assert result["ci95_low"] is None


def test_summarize_rejects_empty_trials():
    with pytest.raises(ValueError, match="At least one"):
        summarize([])


@pytest.mark.parametrize(
    "values", [[float("nan")], [float("inf")], [-float("inf")]]
)
def test_summarize_rejects_non_finite_values(values):
    with pytest.raises(ValueError, match="finite"):
        summarize(values)


def test_analyze_cold_start_separates_first_trial():
    cs = analyze_cold_start([1200.0, 1000.0, 1000.0])
    assert cs["cold_start_ms"] == 1200.0
    assert cs["steady_state_mean_ms"] == 1000.0
    assert cs["cold_start_delta_percent"] == pytest.approx(20.0)


def test_compare_paired_tasks_computes_wins_and_deltas():
    base = [
        {
            "results": [
                {"task_id": "t1", "complexity": "routine", "model_kind": "super", "criterion_coverage": 0.8, "latency_ms": 200},
                {"task_id": "t2", "complexity": "complex", "model_kind": "super", "criterion_coverage": 1.0, "latency_ms": 300},
            ]
        }
    ]
    cand = [
        {
            "results": [
                {"task_id": "t1", "complexity": "routine", "model_kind": "nano", "criterion_coverage": 0.9, "latency_ms": 100, "fallback_triggered": False},
                {"task_id": "t2", "complexity": "complex", "model_kind": "super", "criterion_coverage": 1.0, "latency_ms": 300, "fallback_triggered": False},
            ]
        }
    ]
    paired = compare_paired_tasks(base, cand)
    assert paired["paired_task_count"] == 2
    assert paired["quality_wins"] == 1
    assert paired["quality_ties"] == 1
    assert paired["quality_losses"] == 0
    assert paired["latency_wins"] == 1
