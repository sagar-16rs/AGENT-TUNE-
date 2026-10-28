# AgentTune — Autonomous AI Workflow Optimizer

**Nebius × NVIDIA Global AI Hackathon**

AgentTune is an AI workflow optimization system that evaluates model-routing strategies, compares their quality and latency against a baseline, and selects configurations only when they satisfy predefined acceptance criteria.

The system explores whether lightweight models can handle routine tasks while more capable models are reserved for complex or unsuccessful requests. It combines benchmark-driven evaluation, bounded fallback, safety checks, experiment tracking, and a dashboard for inspecting optimization results.

> **Core principle:** Optimize model usage without silently sacrificing response quality, formatting, safety, or reliability.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Our Solution](#our-solution)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Model Routing Strategies](#model-routing-strategies)
- [Benchmark and Evaluation](#benchmark-and-evaluation)
- [Acceptance Gates](#acceptance-gates)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running AgentTune](#running-agenttune)
- [Running Tests](#running-tests)
- [API Endpoints](#api-endpoints)
- [Experiment Persistence](#experiment-persistence)
- [Live Benchmark Results](#live-benchmark-results)
- [Limitations and Future Work](#limitations-and-future-work)
- [Security Considerations](#security-considerations)
- [Hackathon Demonstration](#hackathon-demonstration)

---

## Overview

AgentTune is an autonomous workflow optimization prototype designed to make model routing measurable rather than relying on intuition.

Instead of sending every request to the same model, AgentTune evaluates alternative execution policies using a benchmark suite. It measures response quality, latency, format compliance, failure rates, token usage, and fallback behavior.

The optimizer compares a candidate policy with an all-Super baseline. A candidate is accepted only when it satisfies configured acceptance criteria; otherwise, the baseline remains active.

AgentTune supports both mock and live execution modes.

- **Mock mode:** Enables fast, repeatable demonstrations and testing without live model inference.
- **Live mode:** Executes real requests through the Nebius Token Factory API.

Mock results are synthetic and must not be interpreted as measured model performance.

---

## Problem Statement

AI applications increasingly use multiple language models with different capabilities, response times, and computational costs.

Using a more capable model for every task may introduce unnecessary latency and resource consumption. However, routing every request to a lightweight model can lead to incomplete answers, formatting errors, and reduced task quality.

A practical model-routing system must answer several questions:

1. Which model should handle a particular task?
2. Does routing actually improve performance compared with a reliable baseline?
3. When should a lightweight model's response be rejected?
4. How can the system recover from an unsuccessful response?
5. How can improvements be measured reproducibly?
6. How can the system prevent a candidate configuration from replacing a better-performing baseline?

AgentTune addresses these questions through benchmark-driven routing, explicit acceptance gates, bounded fallback, and experiment tracking.

---

## Our Solution

AgentTune implements an evaluation and optimization loop.

1. **Establish a baseline:** Execute benchmark tasks using the stronger model.
2. **Evaluate a candidate:** Execute the same benchmark tasks using an alternative routing policy.
3. **Measure performance:** Calculate quality-related metrics, latency, reliability, format compliance, token usage, and fallback frequency.
4. **Validate the candidate:** Check its performance against configurable acceptance criteria.
5. **Accept or reject:** Activate a candidate only if it satisfies the required gates; otherwise, retain the baseline.
6. **Record the experiment:** Store benchmark results for inspection, comparison, and future optimization.

The workflow is designed to make optimization decisions explainable and measurable.

---

## Key Features

### 1. Intelligent Model Routing

AgentTune supports complexity-labelled routing that directs routine tasks to a lightweight model and complex tasks to a stronger model.

The benchmark also supports a baseline strategy for comparison.

### 2. Bounded Fallback

When a Nano response is empty, fails format validation, or is truncated, AgentTune can retry the task using the stronger Super model.

Fallback is bounded to one fallback call per task, preventing an unbounded retry loop.

### 3. Quality-Aware Evaluation

The evaluator tracks criterion coverage, rubric scores, format compliance, safety checks, and truncation.

It distinguishes a syntactically acceptable response from a response that meets the task's evaluation criteria.

### 4. Acceptance Gates

Candidate configurations are evaluated against configured quality, latency stability, failure-rate, and format-compliance thresholds.

Rejected candidates do not replace the active baseline.

### 5. Benchmarking and Experiment Comparison

AgentTune compares baseline and candidate execution using paired benchmark tasks, latency measurements, quality-related metrics, and routing diagnostics.

### 6. Experiment Persistence

Experiment results are persisted using SQLite and JSONL, allowing previous runs to be inspected.

### 7. Interactive Dashboard

The web dashboard provides controls for benchmark execution, optimizer runs, configuration inspection, and experiment export.

### 8. Provider Error Handling

The provider integration includes bounded retries, backoff behavior, request timeouts, response validation, and credential redaction in error handling.

### 9. Mock and Live Modes

Mock mode supports repeatable development and demonstration. Live mode connects to the configured Nebius models and records actual execution results.

### 10. Automated Tests

The project includes tests covering API behavior, evaluation, routing, fallback, provider handling, persistence-related behavior, and optimizer acceptance gates.

---

## System Architecture

```text
                 +---------------------------+
                 |      AgentTune UI         |
                 |   Dashboard and Controls  |
                 +-------------+-------------+
                               |
                               v
                 +---------------------------+
                 |       FastAPI Backend     |
                 +-------------+-------------+
                               |
                               v
                 +---------------------------+
                 | Benchmark Orchestrator    |
                 | 12-task evaluation suite  |
                 +-------------+-------------+
                               |
                               v
                 +---------------------------+
                 |      Routing Policy       |
                 | Baseline / Labelled       |
                 +-------------+-------------+
                               |
                    +----------+----------+
                    |                     |
                    v                     v
          +------------------+  +------------------+
          | Nano Model       |  | Super Model      |
          | Lightweight      |  | Stronger Model   |
          +--------+---------+  +--------+---------+
                   |                     ^
                   |                     |
                   +---- Fallback -------+
                         when required
                               |
                               v
                 +---------------------------+
                 | Response Evaluator        |
                 | Quality / Format / Safety |
                 | Truncation / Reliability  |
                 +-------------+-------------+
                               |
                               v
                 +---------------------------+
                 | Baseline Comparison       |
                 | Acceptance Gates          |
                 +-------------+-------------+
                               |
                     +---------+---------+
                     |                   |
                     v                   v
                 Accepted             Rejected
                     |                   |
                     v                   v
              Candidate Active      Keep Baseline
                               |
                               v
                 +---------------------------+
                 | Experiment Persistence    |
                 | SQLite + JSONL            |
                 +---------------------------+
```

### Execution Flow

For each benchmark task:

1. The benchmark orchestrator selects a task.
2. The routing policy chooses the initial model.
3. The provider sends the request to the configured model endpoint.
4. The evaluator checks the returned response.
5. If the Nano response fails a configured fallback condition, the task is retried once using Super.
6. The evaluator aggregates task-level and experiment-level metrics.
7. The optimizer compares the candidate against the baseline.
8. The experiment is recorded, and the active configuration is determined by the acceptance gates.

---

## Model Routing Strategies

AgentTune currently uses the following model configurations.

| Model role | Model identifier | Purpose |
|---|---|---|
| Nano | `nvidia/Nemotron-3_5-Lightning` | Lightweight execution for routine tasks |
| Super | `nvidia/nemotron-3-super-120b-a12b` | Stronger execution for complex tasks and fallback |

### Baseline Strategy

The baseline routes all benchmark tasks to Super.

This establishes a reference point for evaluating candidate routing policies.

### Labelled Complexity Strategy

The labelled policy uses task complexity metadata:

- Routine tasks initially use Nano.
- Complex tasks use Super.
- Nano responses that fail configured fallback checks are retried using Super.

### Fallback Conditions

The current fallback logic checks for:

- Empty responses.
- Format noncompliance.
- Output truncation.

A task can therefore require more than one model call even when the initial request reaches the provider successfully.

**Important:** A fallback is a reliability mechanism, not evidence that routing has reduced latency or cost. Its overhead must be included in the benchmark results.

---

## Benchmark and Evaluation

AgentTune uses a benchmark suite containing 12 tasks:

- 6 routine tasks.
- 6 complex tasks.

The benchmark compares the baseline and candidate policies using the same task suite.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Criterion coverage | Fraction of required criteria matched by the response |
| Rubric score | Task-specific evaluation score |
| Average latency | Average measured execution latency per task |
| Total latency | Aggregated latency across task executions |
| Failure rate | Fraction of tasks recorded as failures |
| Format compliance | Fraction of responses passing format checks |
| Safety passes | Number of responses passing configured safety checks |
| Fallback count | Number of fallback executions |
| Fallback rate | Fraction of tasks triggering fallback |
| Token usage | Recorded input and output tokens |
| Output-limit count | Number of responses reaching the output-token limit |
| Provider retries | Number of recorded provider retry attempts |
| Estimated cost | Cost estimate when verified pricing is configured |

### Criterion Coverage

Criterion coverage is based on literal phrase matching.

It is useful as a lightweight diagnostic but does not establish semantic correctness. A response can contain required phrases while still being incomplete or incorrect.

For this reason, the evaluation notes explicitly recommend multiple trials and human-reviewed evaluation before claiming quality improvements.

### LLM-as-Judge Evaluation

The project includes an optional LLM-judge score field. In the reported live run, this score was unavailable (`null`).

Criterion coverage and rubric scores should therefore not be presented as independent semantic validation by an LLM judge.

### Paired Analysis

AgentTune compares corresponding tasks across the baseline and candidate runs.

Paired analysis can report quality wins, ties, and losses, as well as latency comparisons.

This provides more useful information than comparing only aggregate averages, although additional trials are necessary to assess consistency.

---

## Acceptance Gates

AgentTune uses acceptance criteria to prevent an unverified candidate from replacing the baseline.

Depending on the configured experiment, the gates can include:

- Minimum candidate quality.
- Maximum permitted quality degradation.
- Latency stability.
- Maximum failure rate.
- Minimum format compliance.
- Other response validation conditions implemented by the evaluator.

A candidate that fails the required gates should be rejected, and the baseline should remain active.

### Why Acceptance Gates Matter

Optimization is not simply a matter of selecting the fastest model.

A candidate that is faster but produces incomplete responses may be unsuitable. Similarly, a candidate with better criterion coverage may still be rejected if it has excessive latency or unreliable output formatting.

AgentTune treats optimization as a constrained decision rather than maximizing one metric in isolation.

---

## Technology Stack

| Component | Technology |
|---|---|
| Backend | Python, FastAPI |
| ASGI server | Uvicorn |
| Model inference | Nebius Token Factory |
| Model API interface | OpenAI-compatible chat completions |
| Frontend | HTML, CSS, JavaScript |
| Persistence | SQLite, JSONL |
| Testing | pytest |
| Environment configuration | Environment variables / `.env` |
| Benchmarking | Custom 12-task evaluation suite |

---

## Project Structure

The main project layout is organized around the application, benchmark logic, tests, data, and documentation.

```text
AgentTune/
├── app/
│   ├── main.py
│   ├── provider.py
│   ├── evaluator.py
│   └── static/
│       └── index.html
├── data/
│   ├── experiments.jsonl
│   └── agenttune.db
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── check_nebius.py
```

The exact set of files may vary by project revision. Keep the benchmark task definitions, routing implementation, and any required configuration templates included in the final submission.

Generated databases and experiment history may be recreated during setup, depending on the project's initialization behavior.

---

## Installation

### Prerequisites

- Python 3.11 or compatible Python version supported by the project.
- Git, if cloning the repository.
- Internet access for live model inference.
- A Nebius Token Factory API key for live mode.

### 1. Obtain the Project

Clone the repository if it is hosted on GitHub, or extract the submitted project archive.

Open PowerShell and navigate to the project root:

```powershell
cd path\to\AgentTune
```

Replace the path with the actual location of the project.

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, use an appropriate permitted activation method for your environment.

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local `.env` file using the supplied `.env.example` as a reference, if included.

Add the required Nebius configuration using the variable names expected by the application.

Do not commit `.env` or expose the API key in source code, screenshots, logs, or submission archives.

### 5. Verify the Installation

Run the automated tests:

```powershell
python -m pytest -q
```

The final development verification completed with:

```text
55 passed in 3.68s
```

This confirms the automated test suite passed in that environment. It does not, by itself, prove that every live model request will succeed.

---

## Configuration

AgentTune uses application settings for model identifiers, API credentials, request behavior, execution mode, and evaluation thresholds.

### Model Configuration

The default model identifiers used during development were:

```text
Nano:
nvidia/Nemotron-3_5-Lightning

Super:
nvidia/nemotron-3-super-120b-a12b
```

The actual environment variable names should follow the supplied `.env.example` and the application's settings implementation.

### API Configuration

The Nebius Token Factory endpoint used during development was:

```text
https://api.tokenfactory.nebius.com/v1/
```

The application should construct the appropriate chat-completions endpoint from the configured base URL.

### Pricing Configuration

Cost calculations require verified model pricing.

In the reported configuration, pricing was not configured, so cost fields were unavailable.

Do not interpret `null` cost values as zero cost or claim cost savings without configuring and validating the appropriate pricing information.

### Evaluation Configuration

The dashboard exposes configurable benchmark and optimization parameters, including quality thresholds, latency stability, failure-rate limits, and format-compliance requirements.

Actual values should be documented alongside the exported experiment configuration used for any reported result.

---

## Running AgentTune

### Start the Backend

From the project root with the virtual environment activated:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --log-level info
```

Keep the terminal running while using the application.

### Open the Dashboard

Navigate to:

```text
http://127.0.0.1:8000
```

The local dashboard should load in your browser.

### Check Application Health

The health endpoint is:

```text
http://127.0.0.1:8000/api/health
```

You can check it from PowerShell:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

The response reports information such as API-key configuration, model configuration, benchmark task count, version information, and persistence paths.

A configured API key does not guarantee that a live request will succeed. Network access, provider availability, quotas, and model behavior can still affect execution.

### Run a Benchmark

1. Open the dashboard.
2. Select the intended execution mode.
3. Review the baseline and candidate strategies.
4. Set the benchmark and acceptance parameters.
5. Run the benchmark.
6. Inspect quality, latency, failures, fallback counts, and acceptance status.
7. Export the experiment results for further analysis.

For a quick demonstration, use mock mode when appropriate. For claims about real model behavior, use live mode and identify the measured configuration clearly.

### Inspect Previous Experiments

The experiment-history endpoint is:

```text
http://127.0.0.1:8000/api/experiments?limit=25
```

It returns recent recorded experiments, subject to the application's configured history behavior.

---

## Running Tests

Run the full test suite:

```powershell
python -m pytest -v
```

Or use the concise output:

```powershell
python -m pytest -q
```

The verified development result was:

```text
55 passed in 3.68s
```

The suite covers application behavior, provider handling, routing, fallback, evaluation, optimizer acceptance logic, and related functionality.

Automated tests verify implemented behavior under their test conditions. They should not be interpreted as proof of semantic model quality, provider uptime, or performance across every possible workload.

---

## API Endpoints

The following endpoints were observed during development.

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Serves the dashboard |
| `/api/health` | GET | Reports application and configuration health |
| `/api/experiments?limit=25` | GET | Retrieves recent experiment history |
| `/api/benchmark` | POST | Executes a benchmark request |

### Benchmark Endpoint

The dashboard submits benchmark requests to `/api/benchmark`.

The endpoint returns a structured result containing baseline and candidate metrics, experiment information, diagnostics, and paired analysis.

Use the application's current request schema when integrating with the endpoint; request fields and response details should be verified against the implementation.

---

## Experiment Persistence

AgentTune records experiment history using SQLite and JSONL.

The development configuration reported these locations:

```text
data/experiments.jsonl
data/agenttune.db
```

The paths are relative to the project data directory unless overridden by the application configuration.

### Why Persist Experiments?

Persistence supports:

- Reviewing earlier benchmark runs.
- Comparing candidate strategies.
- Inspecting experiment diagnostics.
- Exporting results for analysis.
- Maintaining a record of accepted and rejected configurations.

Keep experiment exports associated with their execution mode, model identifiers, task suite version, evaluator version, and configuration.

Do not combine mock and live results without explicitly identifying the difference.

---

## Live Benchmark Results

This section documents an observed live experiment from the development process. It is a single measured run, not a general performance guarantee.

### Experiment Configuration

- Execution mode: Live.
- Simulated: No.
- Benchmark tasks: 12.
- Baseline strategy: All-Super.
- Candidate strategy: Labelled complexity routing.
- Candidate fallback: Enabled.
- Nano model: `nvidia/Nemotron-3_5-Lightning`.
- Super model: `nvidia/nemotron-3-super-120b-a12b`.

### Observed Results

| Metric | All-Super baseline | Labelled routing |
|---|---:|---:|
| Average criterion coverage | 0.712 | 0.754 |
| Average rubric score | 0.688 | 0.754 |
| Average latency per task | 3.60 s | 5.70 s |
| Total measured latency | 43.26 s | 68.35 s |
| Failure rate | 16.7% | 0% |
| Format compliance | 100% | 100% |
| Output-limit count | 2 | 0 |
| Fallback count | 0 | 6 |
| Nano calls | 0 | 6 |
| Super calls | 12 | 12 |
| Total model calls | 12 | 18 |
| Safety passes | 12/12 | 12/12 |
| Provider retries | 0 | 0 |
| Cost | Unavailable | Unavailable |

### Interpretation

The candidate achieved higher recorded criterion coverage and rubric score in this run. It also recorded fewer failures and no output-limit events in the final task results.

However, the candidate was slower:

- Average task latency increased from approximately 3.60 seconds to 5.70 seconds.
- Total measured latency increased from approximately 43.26 seconds to 68.35 seconds.
- Six Nano attempts triggered fallback to Super.

The candidate therefore did not demonstrate a latency improvement in this experiment. The fallback behavior caused additional model calls rather than replacing all Super executions.

The measured quality improvement should also be interpreted cautiously because criterion coverage relies on literal phrase matching and the LLM-judge score was unavailable.

### Acceptance Status

The candidate must be judged using the configured acceptance gates, not by a single favorable metric.

In an earlier recorded run, the candidate failed the minimum quality threshold and the all-Super baseline remained active. The current activation status must be read from the specific exported experiment rather than inferred from the table above.

### Cost Limitations

Pricing was not configured during this experiment. Both cost fields were therefore unavailable.

No claim of cost reduction is made from these results.

### Lessons Learned

The live benchmark highlights several engineering priorities:

1. Reduce unnecessary Nano-to-Super fallbacks.
2. Prevent truncated responses before they reach the fallback stage.
3. Improve routine-task response formatting.
4. Validate the quality evaluator with human-reviewed examples.
5. Run repeated trials to measure variability.
6. Configure verified model pricing before reporting cost comparisons.
7. Preserve baseline behavior whenever candidate acceptance criteria are not met.

---

## Limitations and Future Work

### Current Limitations

**1. Literal criterion matching**

Criterion coverage is not a semantic quality metric. It can reward the presence of phrases without guaranteeing that the answer is correct or complete.

**2. Variable live latency**

Live inference time depends on provider performance, model behavior, network conditions, and fallback execution.

**3. Fallback overhead**

A rejected Nano response requires another Super request, which can increase total latency and token usage.

**4. Incomplete cost evaluation**

Verified pricing has not been configured in the reported experiment, so cost comparisons are unavailable.

**5. Limited benchmark size**

The benchmark contains 12 tasks. A larger and more diverse task set is needed before generalizing to broader workloads.

**6. Limited repeated-trial evidence**

A single experiment cannot establish stable performance improvements. Repeated trials and uncertainty estimates are needed.

**7. LLM-judge evaluation unavailable in the reported run**

The judge score was `null`, so the reported quality metrics should not be presented as semantic validation.

### Future Work

- Introduce stronger semantic evaluation and human-reviewed quality checks.
- Expand the benchmark with more task types, domains, and difficulty levels.
- Add repeated-trial statistical comparisons and confidence intervals.
- Reduce reasoning leakage and output truncation in lightweight-model responses.
- Investigate model-specific inference controls supported by the provider.
- Optimize fallback policies using measured outcomes rather than assumptions.
- Configure verified pricing for cost-aware routing.
- Improve task-complexity classification using benchmark evidence.
- Add better observability for provider latency, fallback reasons, and request failures.
- Explore online optimization while retaining strict safety and baseline-protection mechanisms.

---

## Security Considerations

- Store API credentials in local environment variables or an untracked `.env` file.
- Never commit API keys, tokens, or other secrets.
- Do not include `.env` files in the submission archive.
- Avoid logging authorization headers or full credential-bearing requests.
- Redact sensitive information before sharing experiment logs.
- Keep fallback and acceptance safeguards enabled during normal execution.
- Validate model outputs before treating them as successful task results.

---

## Hackathon Demonstration

A recommended demonstration flow is:

### 1. Introduce the Problem

Explain why routing every task to a large model can be inefficient, while always using a lightweight model can compromise response quality.

### 2. Show the Baseline

Run or display the all-Super benchmark and explain its measured quality, latency, reliability, and token usage.

### 3. Demonstrate Candidate Routing

Show how labelled complexity routing sends routine tasks to Nano and complex tasks to Super.

### 4. Explain Fallback

Demonstrate how an incomplete, truncated, or format-noncompliant Nano response can trigger a bounded Super fallback.

### 5. Compare the Metrics

Use the dashboard to compare criterion coverage, rubric score, latency, failure rate, format compliance, and fallback count.

### 6. Explain Acceptance Gates

Show that a candidate is not automatically accepted merely because it improves one metric. The configured gates determine whether it can replace the baseline.

### 7. Discuss the Measured Trade-off

Use the observed live results to explain that the candidate improved recorded quality-related metrics in that run but increased latency because all six Nano calls fell back to Super.

### 8. Conclude with Future Work

Explain how improved response generation, semantic evaluation, repeated trials, and cost-aware optimization can make the routing policy more effective.

---

## Conclusion

AgentTune demonstrates a benchmark-driven approach to AI workflow optimization. It combines model routing, bounded fallback, response evaluation, acceptance gates, and experiment persistence to make optimization decisions observable and testable.

Its central design principle is that an optimization should not replace a reliable baseline unless the candidate satisfies explicit acceptance criteria.

The current live experiment demonstrates both the promise and the challenge of this approach: routing improved the recorded quality-related metrics, but fallback overhead increased latency. Addressing that trade-off through better response generation, stronger evaluation, and repeated experiments is the next step toward more efficient and reliable AI workflows.

**AgentTune — Measure first. Optimize carefully. Preserve reliability.**
