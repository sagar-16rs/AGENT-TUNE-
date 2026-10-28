# AgentTune System Architecture

## Overview

AgentTune is an evaluation-driven optimization platform for AI agent workflows. Rather than assuming that routing prompts to a smaller model is always beneficial, AgentTune enforces a closed-loop engineering discipline:

1. **Measure (`app/evaluator.py`)**: Execute a versioned 12-task engineering benchmark against an all-strong-model **Baseline** (`Super` for all tasks) and a complexity-routed **Candidate** (`Nano` for routine tasks, `Super` for complex tasks).
2. **Diagnose (`app/optimizer.py:diagnose_workflow`)**: Quantify the share of baseline latency and tokens consumed by routine tasks, identify low-coverage tasks, and flag candidate fallback hotspots.
3. **Propose (`app/optimizer.py:propose_candidate_configs`)**: Generate a bounded set of candidate workflow configurations (varying routing policy, heuristic complexity thresholds, and fallback settings).
4. **Evaluate & Account (`app/evaluator.py`, `app/statistics.py`)**: Measure literal criterion coverage, task-specific structural and safety rubrics, format compliance, truncation, token usage, and latency across repeated trials. When a routine task on `Nano` produces an empty, format-noncompliant, or truncated response, bounded fallback retries once on `Super` and sums latency, tokens, and cost across both calls.
5. **Apply Acceptance Gates (`app/optimizer.py:evaluate_candidate`, `evaluate_latency_stability`)**: Enforce minimum quality floor, maximum allowed quality drop relative to baseline, latency coefficient of variation (CV) across trials, format compliance, and failure-rate limits.
6. **Retain or Rollback (`app/main.py`, `app/storage.py`)**: Retain the best candidate only when every configured gate passes; otherwise automatically retain the baseline configuration and record the audit trail to `data/experiments.jsonl` and `data/agenttune.db` (SQLite).

## Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `app/config.py` | Loads environment configuration (`.env`), validates live API readiness and pricing state, and provides recursive `redact_secrets()` sanitization. |
| `app/provider.py` | Isolates Nebius Token Factory OpenAI-compatible inference, concurrency limiting (`BoundedSemaphore`), error classification (retryable 429/5xx/timeout vs. non-retryable 400/401/403/404), and bounded exponential backoff with jitter and `Retry-After` support. |
| `app/router.py` | Implements `select_model_for_task()` supporting `baseline`, predefined `labelled` complexity routing, `all_nano` stress testing, and the experimental `classify_prompt()` heuristic difficulty estimator. |
| `app/router_evaluation.py` | Audits the heuristic prompt classifier against the labelled benchmark, reporting accuracy, confusion matrix, complex-task precision/recall/F1, and false-negative risk. |
| `app/tasks.py` | Defines the versioned 12-task benchmark suite (`BENCHMARK_VERSION = "1.2.0"`), required criteria, task-specific safety/structural rubrics, and reference guidance. |
| `app/evaluator.py` | Runs tasks (`EVALUATOR_VERSION = "2.0.0"`), computes lexical coverage and rubric scores, executes bounded `Nano -> Super` fallback, tracks per-tier token/cost breakdowns, and supports an optional LLM judge behind `enable_llm_judge`. |
| `app/statistics.py` | Computes multi-trial `mean`, `median`, `standard_deviation`, `coefficient_of_variation`, `p50`, `p95`, Student-t 95% confidence intervals, cold-start vs. steady-state separation, and paired per-task comparisons. |
| `app/optimizer.py` | Evaluates quality, regression, reliability, format, and latency-stability acceptance gates, diagnoses workflow bottlenecks, and defines bounded candidate proposals. |
| `app/storage.py` | Persists sanitized experiment records and human-review annotations to SQLite (`data/agenttune.db`) and newline-delimited JSON (`data/experiments.jsonl`). |
| `app/main.py` | Exposes typed FastAPI endpoints (`/api/health`, `/api/tasks`, `/api/benchmark`, `/api/optimize`, `/api/router/evaluate`, `/api/experiments`, `/api/annotations`) and serves the single-page dashboard UI (`app/static/index.html`). |
