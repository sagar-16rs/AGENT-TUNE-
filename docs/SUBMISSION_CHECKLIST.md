# AgentTune — submission readiness checklist

Use this as a final gate before submitting. Do not mark a task complete without verifying it.

## Code and reproducibility

- [ ] Extract the final ZIP into a clean directory.
- [ ] Create a fresh Python 3.11+ virtual environment and install `requirements.txt`.
- [ ] Run `python -m pytest -v`; record the actual result.
- [ ] Start the FastAPI app and open the dashboard in a browser.
- [ ] Test the benchmark and bounded optimizer endpoints in mock mode.
- [ ] If credentials are available, run a live Nebius smoke test and at least one live benchmark.
- [ ] Verify that `.env`, API keys, tokens, virtual environments, caches, and local databases are not included in the submission archive.
- [ ] Confirm that unknown pricing remains unavailable and is not reported as zero.

## Evidence and claims

- [ ] Save the raw JSON for the final baseline/candidate comparison.
- [ ] Report trial count, benchmark version, evaluator version, mode, model IDs, quality metric definition, latency statistics, failures/fallbacks, and pricing assumptions.
- [ ] Separate mock and live results everywhere, including slides, screenshots, and the video.
- [ ] Describe criterion coverage as a lexical proxy; do not call it semantic correctness.
- [ ] Report rejected candidates and explain the gates that rejected them.
- [ ] Do not claim production rollout, unseen-prompt generalization, or cost savings without supporting evidence.

## Repository and presentation

- [ ] Push the final code to a public repository if required by the event.
- [ ] Include an open-source license and complete setup instructions.
- [ ] Check the official hackathon submission portal for the current deliverables, eligibility, and deadline.
- [ ] Record and publish the required short demo; verify that the URL is public and works in a private/incognito browser.
- [ ] Ensure the demo reflects the actual submitted code version.
- [ ] Submit the repository, video, and any required written feedback through the official portal.

## Final integrity check

- [ ] No secrets in Git history, screenshots, terminal recordings, exports, or logs.
- [ ] No synthetic data described as production evidence.
- [ ] No unverified pricing or performance claims.
- [ ] The app keeps the baseline when a candidate fails its gates.
