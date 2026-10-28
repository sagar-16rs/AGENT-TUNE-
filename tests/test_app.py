from fastapi.testclient import TestClient
import pytest
from app import main
from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolate_storage(tmp_path, monkeypatch):
    """Redirect experiment history and SQLite DB to temporary files during tests."""
    monkeypatch.setattr(main, "HISTORY_FILE", tmp_path / "test_experiments.jsonl")
    monkeypatch.setattr(main, "DB_FILE", tmp_path / "test_agenttune.db")


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["task_count"] >= 10
    assert "benchmark_version" in data
    assert "evaluator_version" in data


def test_task_suite_is_transparent():
    response = client.get("/api/tasks")
    assert response.status_code == 200
    tasks = response.json()
    assert len(tasks) >= 10
    assert all(
        "criteria" in task and task["complexity"] in {"routine", "complex"}
        for task in tasks
    )
    assert all("rubric" in task for task in tasks)


def test_homepage_loads():
    response = client.get("/")
    assert response.status_code == 200
    assert "AgentTune" in response.text


def test_mock_benchmark_runs_without_credentials():
    response = client.post(
        "/api/benchmark", json={"mode": "mock", "include_outputs": True}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["comparison"]["simulated"] is True
    assert data["baseline"]["mode"] == "mock"
    assert data["routed"]["task_count"] == data["baseline"]["task_count"]
    assert all(item["simulated"] for item in data["routed"]["results"])
    assert "paired_analysis" in data
    assert "diagnostics" in data


def test_live_mode_requires_credentials(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        main,
        "settings",
        SimpleNamespace(
            api_key="",
            nano_model="",
            super_model="",
            quality_threshold=0.70,
        ),
    )

    response = client.post("/api/benchmark", json={"mode": "live"})

    assert response.status_code == 400
    assert "requires NEBIUS_API_KEY" in response.json()["detail"]


def test_invalid_benchmark_mode_rejected():
    response = client.post("/api/benchmark", json={"mode": "mystery"})
    assert response.status_code == 400


def test_benchmark_runs_multiple_trials():
    response = client.post(
        "/api/benchmark",
        json={
            "mode": "mock",
            "include_outputs": False,
            "trials": 3,
        },
    )

    assert response.status_code == 200
    data = response.json()
    experiment = data["experiment"]
    comparison = data["comparison"]

    assert experiment["trials"] == 3
    assert experiment["simulated"] is True

    for strategy in ("baseline", "candidate"):
        latency_stats = experiment[f"{strategy}_latency_stats"]
        quality_stats = experiment[f"{strategy}_quality_stats"]

        assert latency_stats["count"] == 3
        assert quality_stats["count"] == 3
        assert latency_stats["standard_deviation"] is not None
        assert quality_stats["standard_deviation"] is not None

    assert comparison["trials"] == 3
    assert comparison["simulated"] is True
    assert all("output" not in r for r in data["routed"]["results"])


def test_benchmark_rejects_zero_trials():
    response = client.post(
        "/api/benchmark",
        json={"mode": "mock", "trials": 0},
    )

    assert response.status_code == 422


def test_benchmark_rejects_more_than_ten_trials():
    response = client.post(
        "/api/benchmark",
        json={"mode": "mock", "trials": 11},
    )

    assert response.status_code == 422


def test_unstable_candidate_is_rejected_and_baseline_retained(monkeypatch):
    latencies = {
        "baseline": iter([500, 500, 500]),
        "routed": iter([100, 1000, 100]),
    }

    def fake_run_strategy(strategy, mode):
        latency = next(latencies[strategy])
        return {
            "mode": mode,
            "simulated": True,
            "task_count": 10,
            "total_latency_ms": latency,
            "total_cost_usd": None,
            "average_criterion_coverage": 1.0,
            "results": [
                {
                    "criterion_coverage": 1.0,
                    "simulated": True,
                    "output": "test output",
                }
                for _ in range(10)
            ],
        }

    monkeypatch.setattr(main, "run_strategy", fake_run_strategy)
    monkeypatch.setattr(main, "_append_history", lambda record: None)

    response = client.post(
        "/api/benchmark",
        json={
            "mode": "mock",
            "include_outputs": False,
            "trials": 3,
            "minimum_quality": 0.70,
            "maximum_quality_drop": 0.02,
            "maximum_latency_cv": 0.20,
        },
    )

    assert response.status_code == 200
    data = response.json()
    experiment = data["experiment"]
    comparison = data["comparison"]

    assert experiment["quality_gate_passed"] is True
    assert experiment["candidate_latency_stability_passed"] is False
    assert experiment["accepted"] is False

    assert experiment["active_configuration"] == "baseline"
    assert comparison["active_configuration"] == "baseline"
    assert comparison["decision"] == "CANDIDATE REJECTED — KEEP BASELINE"

    assert any(
        "Latency-stability gate failed" in reason
        for reason in experiment["decision_reasons"]
    )


def test_routed_benchmark_explains_model_selection():
    response = client.post(
        "/api/benchmark",
        json={"mode": "mock", "include_outputs": True},
    )

    assert response.status_code == 200
    data = response.json()

    for result in data["baseline"]["results"]:
        assert result["model_kind"] == "super"
        assert "Baseline policy" in result["routing_reason"]

    for result in data["routed"]["results"]:
        assert result["routing_reason"]
        if result["complexity"] == "complex":
            assert result["model_kind"] == "super"
            assert "complex" in result["routing_reason"]
        else:
            assert result["model_kind"] == "nano"
            assert "lightweight" in result["routing_reason"]


def test_bounded_optimizer_loop_evaluates_candidates_and_retains_best():
    response = client.post(
        "/api/optimize",
        json={
            "mode": "mock",
            "trials": 2,
            "max_candidates": 4,
            "minimum_quality": 0.70,
            "maximum_quality_drop": 0.02,
            "maximum_latency_cv": 0.20,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["candidates_evaluated"] == 4
    assert len(data["candidates"]) == 4
    assert data["recommended_candidate"] is not None
    assert data["retained_configuration"] != "baseline"


def test_router_evaluation_endpoint():
    response = client.get("/api/router/evaluate?threshold=3")
    assert response.status_code == 200
    data = response.json()
    assert data["task_count"] == 12
    assert "precision_complex" in data
    assert "recall_complex" in data
    assert "f1_complex" in data


def test_experiment_history_persistence_and_annotations():
    bench = client.post(
        "/api/benchmark",
        json={"mode": "mock", "trials": 2, "include_outputs": False},
    )
    assert bench.status_code == 200
    exp_id = bench.json()["experiment"]["experiment_id"]

    hist = client.get("/api/experiments?limit=10&mode=mock")
    assert hist.status_code == 200
    assert hist.json()["count"] >= 1

    single = client.get(f"/api/experiments/{exp_id}")
    assert single.status_code == 200
    assert single.json()["experiment_id"] == exp_id

    ann = client.post(
        "/api/annotations",
        json={
            "experiment_id": exp_id,
            "task_id": "triage-01",
            "strategy": "routed",
            "verdict": "pass",
            "human_score": 0.95,
            "notes": "Verified concise answer.",
        },
    )
    assert ann.status_code == 200
    assert ann.json()["annotation"]["verdict"] == "pass"

    ann_list = client.get(f"/api/annotations?experiment_id={exp_id}")
    assert ann_list.status_code == 200
    assert ann_list.json()["count"] == 1
