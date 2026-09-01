# AutoRole agent guide

This is the only mandatory startup file for coding agents in this repository.

## Startup

1. Read this file.
2. Inspect `git status --short` before editing.
3. For broad orientation, read `README.md`; otherwise inspect only task-relevant files and docs.

Do not preload historical plans or the full experiment ledger. Locate evidence with `rg` and read
only the matching rows or artifacts.

## Current boundary

The owner has reopened autonomous iteration after rejecting the previous exhaustion conclusion.
Read `ACTIVE_RESEARCH_STATE.yaml` for the one active hypothesis, bounded experiment, evidence
boundary, and exact next action. Continue through negative results by researching and testing
materially different successors; do not reopen a failed mechanism through threshold-only tuning.
Physical board/PPK2 actions, remote publication/push, purchases, and other irreversible actions
still require direct owner authority.

## Repository rules

- The active target is homogeneous nRF52840 nodes sharing one local int8 model. Do not restore
  retired ESP32, fleet-update, unattended-lab, or one-shot experiment code from Git history.
- Keep changes narrow. Preserve unrelated or uncertain human work and ask before deleting it.
- Keep hand-written files near 500 lines; 600 lines is the review limit.
- Do not add heavy dependencies without owner approval.
- Use `rg`/`rg --files` for searches and `apply_patch` for tracked edits.
- Keep generated files, caches, build trees, checkpoints, and raw datasets out of Git.

## Current sources of truth

- `README.md` explains the active tree and commands.
- `docs/architecture.md` describes the implementation boundary.
- `docs/datasets.md` records dataset sources and licenses.
- `docs/evidence.md` explains evidence retention and the single index.
- `tests/SUITES.md` defines test layers.
- `ACTIVE_RESEARCH_STATE.yaml` is the single compact current research handoff.
- `cleanup_review/CLEANUP_SUMMARY.md` remains the cleanup baseline, not an active stop instruction.

Historical plans, contracts, receipts, runners, and reports remain recoverable from Git history;
they are not active instructions.

## Evidence and tests

`EXPERIMENT_INDEX.jsonl` is the only experiment/evidence index. Its historical config path and
SHA identify retired contracts; current raw evidence lives in ignored local stores and is checked
with `scripts/evidence/validate_experiment_index.py --require-local`. Do not create a second
registry, approval ledger, or receipt chain.

Run the smallest relevant deterministic layer first. Hardware-host tests do not authorize a
physical action; confirmatory and long-run suites are explicit and never startup requirements.

## Git attribution

Before committing, inspect `user.name` and `user.email`. Never invent a bot identity or add an AI
co-author trailer. Do not push, release, or delete remote branches without direct owner approval.
