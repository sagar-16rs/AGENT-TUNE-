# AgentTune — 3-minute competition demo

## Goal

Demonstrate evidence-gated optimization: AgentTune measures a baseline, compares a routing candidate, explains gate results, and keeps the baseline whenever the candidate fails. Do not present mock results as real provider measurements.

## Before recording

1. Create and activate the project virtual environment; install `requirements.txt`.
2. Run `python -m pytest -q` and confirm all tests pass.
3. Start the app with `uvicorn app.main:app --reload` and open `http://127.0.0.1:8000`.
4. Confirm the dashboard labels the run mode clearly. Use Mock mode only to demonstrate the flow before the live run.
5. For a live demonstration, configure the Nebius Token Factory key and exact model IDs locally in `.env`. Never show the terminal line containing the key, expose `.env`, or include credentials in the recording.
6. Keep verified prices unset unless you have confirmed current rates. If prices are unknown, say cost is unavailable rather than claiming savings.

## Suggested narration and sequence

### 0:00–0:25 — The problem

“Teams often route every task to a large model, or route by a simple heuristic. Either can waste latency or cost, and a cheaper route can silently reduce output quality. AgentTune tests routing policies against a baseline and refuses candidates that violate configured gates.”

### 0:25–0:55 — The system

Show the dashboard and explain the two model tiers, baseline strategy, candidate routing, bounded Nano-to-Super fallback, and the evaluation checks. State that the heuristic router is experimental and trained/checked against a small labelled benchmark—not proven to generalize to arbitrary production prompts.

### 0:55–1:45 — Run and compare

Run a baseline and a candidate with the same task suite. Show the mode, trial count, quality coverage, latency, reliability, truncation, format, safety, and any available cost fields. Explain that literal criterion coverage is a lexical proxy, not a complete semantic-quality metric.

### 1:45–2:25 — The decision

Show the acceptance/rejection reason. A rejection is a successful safeguard demonstration: the baseline remains active instead of accepting a regression. If a candidate passes, describe only the improvements directly supported by the displayed run and its uncertainty.

### 2:25–3:00 — What is next

Summarize the current scope: benchmarked workflow optimization and local evidence persistence. Be explicit that production trace ingestion, canary rollout, and automatic production deployment are not implemented.

## Recording checklist

- [ ] Show at least one genuine live Nebius run if live access works; otherwise label the recording as a mock-mode product walkthrough.
- [ ] Keep model names, run mode, and trial count visible.
- [ ] Do not claim cost savings when prices are unavailable.
- [ ] Do not hide rejected candidates or failed gates.
- [ ] Keep the video under the required time limit and ensure dashboard text is readable.
- [ ] End with repository/setup information and the actual implemented capabilities.
