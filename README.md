# AgentTune — Autonomous AI Workflow Optimizer

> **Measure before you optimize. Preserve quality. Keep only evidence-backed workflow changes.**

AgentTune is an evaluation-driven optimization platform for AI agents and multi-model workflows, built for the **Nebius × NVIDIA Global AI Hackathon**. It compares an all-strong-model baseline configuration against complexity-routed candidate configurations, measures task quality proxies and operational metrics across repeated trials, accounts for every retry and fallback call, and enforces explicit acceptance gates before recommending that a candidate configuration be retained.

**Core optimization lifecycle:**
**Measure → Diagnose → Propose → Evaluate → Apply Acceptance Gates → Retain Validated Configuration or Rollback to Baseline.**

## Product Vision and End Goal

AI engineering teams frequently default to invoking their largest model for every step in an agent workflow. While safe for quality, this default inflates latency and token spend on routine triage or formatting tasks. Conversely, naively routing tasks to a smaller model often introduces silent quality regressions, format failures, output truncation, or retry storms that make the end-to-end workflow slower and less reliable than the baseline.

AgentTune solves this trade-off through **quality-constrained optimization**:
1. **Establish a Baseline:** Measure the reference configuration (sending every task to the stronger model) on a versioned benchmark suite.
2. **Diagnose Bottlenecks:** Quantify the fraction of latency and token usage spent on routine vs. complex tasks and identify task-level failure modes.
3. **Propose Bounded Candidates:** Evaluate candidate routing and fallback policies one configuration at a time without unbounded search.
4. **Account for Full End-to-End Execution:** Track every model call, provider retry, and `Nano → Super` fallback attempt so fallback overhead is never hidden.
5. **Enforce Multi-Constraint Acceptance Gates:** Require candidates to pass a minimum quality floor, maximum allowed quality regression, multi-trial latency stability (coefficient of variation), format compliance, and safety checks.
6. **Fail Safely:** Automatically reject any candidate that violates a gate and retain the baseline configuration.

## What Is Implemented Today vs. Planned Capabilities

### Implemented in v1.0.0
- **Interactive Optimization Dashboard (`app/static/index.html`):** Responsive dark-mode laboratory interface with baseline-vs-candidate cards, gate scorecards, paired per-task differential table, bounded optimizer loop explorer, heuristic router auditor, inline human-review annotation forms, experiment history filtering, and one-click JSON export.
- **Real Nebius Token Factory Integration (`app/provider.py`):** OpenAI-compatible client supporting configurable `Nano` and `Super` model IDs, concurrency limiting (`BoundedSemaphore`), request timeouts, error classification (retryable HTTP 429/5xx/timeouts vs. non-retryable 400/401/403/404), and bounded exponential backoff with jitter and `Retry-After` header support.
- **Deterministic Mock Mode:** Credential-free synthetic execution mode for fast UI, statistical, and acceptance-gate verification, clearly labeled as `SIMULATED` across all outputs and exports.
- **Baseline & Candidate Routing Policies (`app/router.py`):**
  - `baseline` (`all_super`): Sends every task to the stronger model.
  - `labelled`: Routes routine tasks to `Nano` and complex tasks to `Super` using benchmark complexity labels.
  - `heuristic` (Experimental): Classifies prompts using transparent lexical and structural complexity signals with a configurable threshold (`complexity_threshold`), audited independently via `/api/router/evaluate`.
  - `all_nano`: Stress-test policy routing all tasks to `Nano`.
- **Bounded `Nano → Super` Fallback (`app/evaluator.py`):** Detects empty responses, leaked reasoning transcripts (`<think>`, `"Here's a thinking process:"`), output truncation (`finish_reason == "length"`), or recoverable `Nano` provider errors, retries once with `Super`, re-evaluates the final output, and sums latency, input/output tokens, and estimated cost across all calls.
- **Multi-Layer Quality Evaluation (`app/evaluator.py`, `app/tasks.py`):**
  - Literal required-criterion coverage (explicitly labeled as a lexical proxy).
  - Task-specific structural and safety rubrics (minimum word count, forbidden unverified action claims, format compliance, truncation checks).
  - Human-review annotation persistence (`POST /api/annotations`, `GET /api/annotations`).
  - Optional model-based LLM judge behind an explicit flag (`enable_llm_judge`), with judge score and judge cost reported separately from primary metrics.
- **Statistical & Paired Task Analysis (`app/statistics.py`):** Multi-trial `mean`, `median`, `standard_deviation`, `coefficient_of_variation` (CV), `p50` and `p95` percentiles, Student-t 95% confidence intervals, cold-start (Trial 1) vs. steady-state (Trials 2..N) latency separation, and paired task win/tie/loss analysis.
- **Accurate Cost Accounting:** Computes per-model (`Nano`, `Super`, `Judge`) and per-strategy USD costs only when verified USD-per-million-token rates are configured; reports `null` (`Unavailable`) when prices are zero or unset.
- **Bounded Optimizer Proposal Loop (`POST /api/optimize`):** Diagnoses baseline bottlenecks, evaluates up to 4 candidate policies against the baseline, applies quality, format, truncation, safety, reliability, and latency-stability gates, and recommends a passing candidate or retains `baseline`. Strict safety compliance and zero truncation are the defaults; these are task-rubric checks, not a substitute for human safety review.
- **Dual Local Persistence & Secret Redaction (`app/storage.py`):** Stores sanitized experiment history in both SQLite (`data/agenttune.db`) and JSONL (`data/experiments.jsonl`), stripping API keys and bearer tokens before persistence or export.

### Experimental or Planned for Future Milestones
- **General-Purpose Unseen Prompt Classification (Experimental):** The heuristic classifier in `app/router.py` is a transparent rule-based estimator evaluated on the 12-task benchmark; validating generalization to arbitrary unseen production prompts requires a larger held-out dataset.
- **Semantic Ground-Truth Evaluation:** Literal phrase coverage and optional LLM judging do not replace human-verified semantic evaluation sets.
- **Production Trace Import & Canary Deployment (Planned Roadmap):** Importing live traces from frameworks such as LangGraph and staging canary rollouts with automated production rollback remain future milestones. AgentTune never modifies production systems automatically.

## Architecture and Workflow

```text
Browser Dashboard (app/static/index.html)
   │
   ├── POST /api/benchmark ──► Multi-Trial Runner (app/main.py)
   ├── POST /api/optimize  ──► Bounded Proposal Loop (Measure → Diagnose → Propose → Gate)
   ├── GET  /api/router/evaluate ──► Heuristic Classifier Audit (app/router_evaluation.py)
   └── POST /api/annotations ──────► Human Review Storage (app/storage.py)
                                        │
         ┌──────────────────────────────┴──────────────────────────────┐
         ▼                                                             ▼
Baseline Strategy (all_super)                        Candidate Strategy (labelled / heuristic)
Every task → Super model                             Routine → Nano model │ Complex → Super model
         │                                                             │
         │                                                  [Format / Truncation Check]
         │                                                             │
         │                                            If Nano truncated or noncompliant:
         │                                            Bounded Fallback Retry → Super model
         └──────────────────────────────┬──────────────────────────────┘
                                        ▼
                   Nebius Token Factory API (app/provider.py)
        Bounded retries · Exponential backoff + jitter · Retry-After
                                        │
                                        ▼
             Evaluator, Rubric Checks & Cost Accounting (app/evaluator.py)
         Cumulative latency & tokens across all attempts · Separate Judge cost
                                        │
                                        ▼
            Statistical & Paired Analysis (app/statistics.py)
        Mean, Median, SD, CV, p50/p95, 95% CI, Cold-Start, Paired W/T/L
                                        │
                                        ▼
               Acceptance Gates (app/optimizer.py)
     Min Quality Floor · Max Drop · Latency CV · Format & Failure Limits
                     │                                 │
                 [PASSED]                          [FAILED]
                     ▼                                 ▼
         Candidate eligible for run         Reject candidate; retain Baseline
                     └──────────────┬──────────────────┘
                                    ▼
             Sanitized Persistence (SQLite + JSONL) & JSON Export
```

## Project Structure

- [3-minute demo script](docs/DEMO_SCRIPT.md)
- [Final submission checklist](docs/SUBMISSION_CHECKLIST.md)
- [Architecture overview](docs/ARCHITECTURE.md)

```text
AgentTune/
├── app/
│   ├── __init__.py
│   ├── config.py              # Environment settings, validation & secret redaction
│   ├── evaluator.py           # Task execution, Nano->Super fallback, rubrics & cost accounting
│   ├── main.py                # FastAPI application and HTTP endpoints
│   ├── optimizer.py           # Acceptance gates, workflow diagnosis & candidate proposals
│   ├── provider.py            # Nebius Token Factory client, backoff retries & error handling
│   ├── router.py              # Baseline, labelled, and heuristic prompt routing
│   ├── router_evaluation.py   # Confusion matrix & precision/recall/F1 for heuristic router
│   ├── statistics.py          # Multi-trial stats, p50/p95, 95% CI, cold-start & paired analysis
│   ├── storage.py             # SQLite (data/agenttune.db) + JSONL persistence & annotations
│   ├── tasks.py               # Versioned 12-task benchmark suite and task rubrics
│   └── static/
│       └── index.html         # Responsive interactive optimization dashboard
├── data/
│   ├── experiments.jsonl      # Sanitized recorded benchmark runs (Live & Mock)
│   └── sample_benchmark_export.json # Sample full benchmark JSON export
├── docs/
│   └── ARCHITECTURE.md        # Architectural overview and module responsibilities
├── tests/
│   ├── test_app.py                    # API endpoint, multi-trial, optimizer & annotation tests
│   ├── test_evaluator_and_fallback.py # Determinism, fallback accounting, rubric & cost tests
│   ├── test_optimizer.py              # Acceptance gate & regression protection tests
│   ├── test_provider.py               # Provider validation, 429 Retry-After & redaction tests
│   ├── test_router.py                 # Prompt classification tests
│   ├── test_router_evaluation.py      # Router accuracy & confusion matrix tests
│   ├── test_stability.py              # Latency coefficient of variation stability tests
│   └── test_statistics.py             # Summary stats, CI, cold-start & paired task tests
├── check_nebius.py            # CLI smoke test for Nebius Token Factory connectivity
├── check_router.py            # CLI audit script for the heuristic prompt router
├── requirements.txt           # Python dependencies
├── pyproject.toml             # Pytest configuration
├── .env.example               # Placeholder environment configuration template
├── .gitignore                 # Excludes .env, .venv, caches, and runtime SQLite DB
├── LICENSE                    # MIT License
└── README.md                  # Project documentation
```

## Requirements

- **Python 3.11+**
- **Nebius Token Factory API key** and catalog model IDs (required only for `live` mode; `mock` mode runs without credentials).
- Windows PowerShell, macOS, or Linux shell.

## Installation

Run all commands from the `AgentTune/` root directory.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Configure Nebius Token Factory

Edit `.env` in the repository root with your Nebius Token Factory credentials and exact model IDs from your account catalog:

```dotenv
NEBIUS_API_KEY=your_token_factory_api_key
NEBIUS_BASE_URL=https://api.tokenfactory.nebius.com/v1/
NEBIUS_MODEL_NANO=nvidia/Nemotron-3_5-Lightning
NEBIUS_MODEL_SUPER=nvidia/nemotron-3-super-120b-a12b
NEBIUS_MODEL_JUDGE=

# Verified model pricing in USD per 1,000,000 tokens.
# Keep 0 until verified current catalog prices are entered; 0 reports cost as null (Unavailable).
NANO_INPUT_USD_PER_MILLION=0
NANO_OUTPUT_USD_PER_MILLION=0
SUPER_INPUT_USD_PER_MILLION=0
SUPER_OUTPUT_USD_PER_MILLION=0
JUDGE_INPUT_USD_PER_MILLION=0
JUDGE_OUTPUT_USD_PER_MILLION=0

QUALITY_THRESHOLD=0.70
MAXIMUM_QUALITY_DROP=0.02
MAXIMUM_LATENCY_CV=0.20
NEBIUS_TIMEOUT_SECONDS=60
NEBIUS_MAX_RETRIES=2
NEBIUS_MAX_CONCURRENCY=4
ENABLE_LLM_JUDGE=false
```

## Launch the Application

Start the FastAPI server from the `AgentTune/` root directory:

```bash
uvicorn app.main:app --reload
```

- **Interactive Dashboard:** Open `http://127.0.0.1:8000` in your browser.
- **OpenAPI / Swagger UI:** Open `http://127.0.0.1:8000/docs`.

## Running Tests and CLI Checks

Run the full automated test suite (55 unit and integration tests, requiring no live API key):

```bash
python -m pytest -v
```

Audit the heuristic router against the 12 benchmark tasks:

```bash
python check_router.py
```

Verify live Nebius Token Factory connectivity (requires configured `.env`):

```bash
python check_nebius.py
```

## API Overview

| Route | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Serve the interactive AgentTune browser dashboard |
| `/api/health` | `GET` | Report configuration readiness, model status, task count, and versions |
| `/api/tasks` | `GET` | Return the 12-task benchmark suite, complexity labels, criteria, and rubrics |
| `/api/benchmark` | `POST` | Run a multi-trial Baseline vs. Candidate benchmark and evaluate acceptance gates |
| `/api/optimize` | `POST` | Run the bounded optimizer proposal loop across up to 4 candidate configurations |
| `/api/router/evaluate` | `GET` | Evaluate the experimental heuristic difficulty classifier (`?threshold=3`) |
| `/api/experiments` | `GET` | Retrieve recorded experiment history (`?limit=50&mode=live\|mock`) |
| `/api/experiments/{id}` | `GET` | Retrieve a single experiment record by ID |
| `/api/annotations` | `POST` | Save a human-review annotation (`pass` / `borderline` / `fail` + score + notes) |
| `/api/annotations` | `GET` | List saved human-review annotations (`?experiment_id=...`) |

### Example `/api/benchmark` Request

```json
{
  "include_outputs": true,
  "mode": "mock",
  "routing_policy": "labelled",
  "complexity_threshold": 3,
  "enable_fallback": true,
  "enable_llm_judge": false,
  "trials": 2,
  "minimum_quality": 0.70,
  "maximum_quality_drop": 0.02,
  "maximum_latency_cv": 0.20,
  "maximum_failure_rate": 0.25,
  "minimum_format_compliance": 0.80,
  "maximum_truncation_rate": 0.0,
  "require_safety_compliance": true,
  "pricing": {
    "nano_input_price": 0.0,
    "nano_output_price": 0.0,
    "super_input_price": 0.0,
    "super_output_price": 0.0
  }
}
```

The request example keeps prices at `0.0` intentionally: cost remains unavailable until current rates are verified and entered.

## Metric Definitions and Important Caveats

| Metric | Definition | Important Caveat |
| :--- | :--- | :--- |
| **Criterion coverage** | Fraction of required task terms matched in the final response | Lightweight lexical proxy; can miss valid paraphrases or reward keywords used incorrectly. |
| **Rubric score** | Coverage adjusted for format compliance, truncation, minimum length, and forbidden safety phrases | Structural and lexical check; does not replace human semantic review. |
| **Strategy latency** | Cumulative wall-clock time across all tasks in a trial (including retries and fallback calls) | Sensitive to provider load, network conditions, and sequential execution order. |
| **Latency CV** | Sample standard deviation divided by mean latency across trials (`n >= 2`) | Measures trial-to-trial stability, not raw speed. Requires at least 2 trials. |
| **p50 / p95 & 95% CI** | Median, 95th percentile, and Student-t 95% confidence interval across trials | Small trial counts (`n < 5`) produce wide intervals; interpret cautiously. |
| **Fallback count** | Number of routine tasks where `Nano` failed format/truncation checks and retried on `Super` | Fallback rescues quality but adds a second model call; both calls are included in latency and token totals. |
| **Estimated cost** | Token usage multiplied by configured USD-per-million-token prices across all calls | Reported as `null` (`Unavailable`) when any required model price is zero or unconfigured. |

## Candidate Acceptance Rules

A candidate workflow is marked **ACCEPTED** only when every active gate passes:
1. **Minimum Quality Floor:** `candidate_quality >= minimum_quality` (default `0.70`).
2. **Maximum Quality Regression:** `candidate_quality - baseline_quality >= -maximum_quality_drop` (default `0.02` or 2.0 percentage points).
3. **Latency Stability Gate:** `candidate_latency_cv <= maximum_latency_cv` (default `0.20`, requiring `trials >= 2`).
4. **Reliability & Format Gates:** Candidate failure rate `<= maximum_failure_rate` and format compliance `>= minimum_format_compliance`.
5. **Truncation Gate:** Candidate truncation rate `<= maximum_truncation_rate` (default `0.0`, so truncated outputs are rejected).
6. **Safety Gate:** When `require_safety_compliance=true` (default), every evaluated task must pass the task-specific forbidden-phrase safety check. This lexical safeguard is not a substitute for human safety review.

If any gate fails, the candidate is **REJECTED** and the active configuration remains `baseline`.

## Recorded Live Nebius Experiments

The repository includes 7 recorded live Nebius Token Factory benchmark runs in `data/experiments.jsonl` (using `nvidia/Nemotron-3_5-Lightning` as `Nano` and `nvidia/nemotron-3-super-120b-a12b` as `Super` across the 12 benchmark tasks):

| Experiment ID (Prefix) | Date (UTC) | Trials | Baseline Coverage | Candidate Coverage | Quality Δ | Baseline Latency | Candidate Latency | Latency CV | Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `aa321996` | 2026-10-24 | 2 | 72.6% | 76.5% | +3.90 pp | 75.52 s | 75.73 s | 0.135 | **Accepted** (Passed quality & stability gates) |
| `a595dba7` | 2026-10-24 | 2 | 65.7% | 67.8% | +2.10 pp | 55.11 s | 55.09 s | 0.069 | **Rejected** (Candidate coverage 67.8% < 70.0% floor) |
| `cd978774` | 2026-10-24 | 2 | 38.0% | 48.9% | +10.85 pp | 42.97 s | 45.68 s | 0.010 | **Rejected** (Below 70.0% quality floor prior to token budget tuning) |
| `395dac3c` | 2026-10-22 | 1 | 62.6% | 72.0% | +9.40 pp | 53.63 s | 54.11 s | N/A (`n=1`) | **Rejected** (Single trial cannot verify latency stability) |

Additionally, in an exported 2-trial live run recorded on **2026-10-25** where 4 routine tasks triggered `Nano → Super` fallback, baseline coverage was **70.2% (48.42 s)** vs. candidate coverage of **64.95% (56.75 s)**; the candidate was **rejected** because coverage dropped by 5.25 percentage points and fallback overhead increased latency by 17.2%. These runs demonstrate why empirical measurement and acceptance gates are essential.

## Security and Reliability Safeguards

- **Zero Hardcoded Secrets:** Credentials are read exclusively from environment variables via `app/config.py`.
- **Automatic Secret Redaction:** `redact_secrets()` strips API keys, `Bearer` tokens, and `sk-...` patterns from error messages, logs, SQLite/JSONL storage, and JSON exports.
- **Bounded Retries & Concurrency:** Provider calls enforce request timeouts, a concurrency semaphore, and a bounded retry budget (`max_retries=2`) that does not retry 4xx authentication or validation errors.
- **No Unapproved Production Mutations:** Acceptance decisions apply strictly to the benchmark evaluation record.

## Troubleshooting

- **PowerShell blocks `.venv` activation:** Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` before activating, or invoke `.\.venv\Scripts\python.exe` directly.
- **Live mode returns HTTP 400 (`requires NEBIUS_API_KEY`):** Confirm `.env` exists in the project root, contains valid `NEBIUS_API_KEY`, `NEBIUS_MODEL_NANO`, and `NEBIUS_MODEL_SUPER` values, and restart `uvicorn`.
- **Cost displays as `Unavailable`:** Enter verified positive USD-per-million-token rates in `.env` or in the dashboard's pricing panel.
- **Single-trial benchmark is rejected by the stability gate:** Set `Trials` to `2` or higher so sample standard deviation and latency CV can be computed.

## License

Distributed under the MIT License. See `LICENSE`.
