# Repository cleanup summary

Date: 2026-09-01

Branch: `cleanup/repository-convergence-20260831`

Base: `main@de546e9acfe66f170534535575f4e9522129ac40`

## Scope and safety

This branch contains repository cleanup only. It did not run training, a scientific experiment,
fresh evaluation, a simulator scenario, firmware, hardware, BLE, PPK2, or paper work. Nothing was
pushed or released, and no remote branch was changed.

The base worktree was clean. The repository has one worktree and only `main` plus this cleanup
branch, so there was no merged worktree or temporary branch to remove. No uncertain uncommitted
human work was deleted.

## Size change

| Metric | Before cleanup | After cleanup | Change |
|---|---:|---:|---:|
| Tracked files | 959 | 394 | -565 (-58.9%) |
| Tracked text lines | 313,285 | 75,757 | -237,528 (-75.8%) |
| Tracked bytes | 14,966,865 | 4,035,994 | -10,930,871 (-73.0%) |
| Experiment-index rows | 207 | 206 | -1 governance-only row |
| Indexed raw files | not unified | 514 | all present and verified |

After caches and the temporary validation environment were removed, the working directory excluding
`.git` was 209,378,519 bytes with 908 files. This includes 205,342,525 declared bytes of indexed
raw evidence.

The second deletion pass specifically reduced:

| Area | Before second pass | After second pass | What changed |
|---|---:|---:|---|
| Python source modules | 168 | 147 | 21 closed-route/test-only modules removed |
| Script files | 51 | 48 | 3 one-shot drivers removed |
| `test_*.py` files | 114 | 97 | 17 obsolete/smoke files removed |
| Local `data/` | about 196 MB | about 1.1 MB | three unindexed duplicate raw trees removed |

Current tracked areas:

| Area | Files | Bytes | Purpose |
|---|---:|---:|---|
| `src/` | 147 | 1,374,883 | Reusable data/model/simulator/export/hardware primitives |
| `scripts/` | 48 | 308,233 | Reusable CLIs grouped by responsibility |
| `tests/` | 100 | 695,363 | 97 tests plus two shared helpers and suite documentation |
| `configs/` | 19 | 34,643 | Referenced runtime, dataset, and hardware configs |
| `docs/` | 5 | 59,542 | Current architecture, evidence, source/license, integer, and PPK2 guidance |
| `firmware/` | 59 | 418,291 | Active nRF52840 source and bound generated assets |

## KEEP

- Kept current shared-model nRF52840 firmware, generated assets, reusable host code, and tests that
  protect current interfaces.
- Kept all 19 configs because every file is referenced by an active entry, document, or test.
- Kept source URLs, hashes, licenses, and consumption boundaries, including WESAD's
  research/non-commercial restriction.
- Kept all hardware source, board inventory, OTA/build contracts, PPK2 capture context, and
  provisional measured-energy profiles.
- Kept all indexed positive and negative evidence. The single index has 206 rows and binds 514
  unique files totaling 205,342,525 bytes.
- Verified that `artifacts/` is 21/21 indexed, `outputs/` 50/50, `runs/` 118/118,
  `data/` 5/5, and `.researchops/` 320/320. None contains an unindexed file.
- Kept and trimmed `test_persistent_physical_tasks.py` because its deterministic task/fault and
  numerical-boundary coverage is not duplicated by the episode tests.

## MERGE

- Replaced the old six-file startup chain with one 56-line `AGENTS.md`.
- Consolidated current orientation into `README.md` and five focused documents.
- Reduced evidence governance to `EXPERIMENT_INDEX.jsonl` and one validator; no parallel registry
  or receipt system remains.
- Moved the only reusable function from the deleted toy RMAPPO smoke into the formal replay-credit
  module.
- Removed historical experiment metric tables from `docs/datasets.md`; detailed outcomes remain
  discoverable through the index.
- Assigned every retained `test_*.py` file to exactly one explicit unit, integration,
  hardware-host, confirmatory, or long-run suite. Repository hygiene now rejects unclassified or
  multiply classified tests.

## DELETE

Across both cleanup passes:

- Deleted old planning logs, paper scaffolding, weekly/review bundles, copied contracts, anchors,
  receipts, terminal registries, and redundant evidence summaries. Git history preserves them.
- Deleted 71 superseded configs, 135 closed-route or unreachable source modules, 60 one-shot or
  unsafe scripts, and 101 obsolete/one-shot tests.
- The second pass removed retired MHEALTH, DSADS, PAMAP2, WESAD, dataset-catalog, event-probe,
  multi-dataset-pretraining, old admission/scoring, soft-role, validation, reconstruction-policy,
  toy energy, and toy RMAPPO code.
- Deleted one-shot quantization comparison, replay-report compaction, and toy RMAPPO drivers.
- Moved three unindexed route-specific raw data copies (about 195 MB) to desktop trash. Only the
  five indexed files remain under `data/`.
- Removed the temporary `.venv`, pytest/Python caches, temporary files, and empty obsolete trees.

## Corrections found during validation

- Restored `tests/deployable_profile_fixtures.py`, which an earlier pass had incorrectly removed
  while retaining two formal deployable-evidence tests.
- Restored the bound generated weight-header bytes exactly; changing only its generator-path
  comment had invalidated the trajectory manifest SHA.
- Corrected a hardware-test fixture whose two-channel sensor quantization record disagreed with
  the three-channel model config. No production model, config, or firmware behavior changed.

## Evidence and synchronization boundary

`EXPERIMENT_INDEX.jsonl` is the only active index. Raw evidence is ignored by Git, so ordinary
repository synchronization does not transfer `artifacts/`, `outputs/`, `runs/`, `data/`,
or `.researchops/`. Back up these 514 files separately before any future local deletion.

Historical configs and one-shot runners now live only in Git history. The validator accepts absent
historical config paths but verifies stored hashes and every locally present raw artifact.

## Validation

All numerical checks used one-thread settings.

| Check | Result |
|---|---|
| Python compile of `src/` and `scripts/` | PASS |
| Evidence-index local validation | PASS, 206 rows and 514/514 artifacts |
| Unit layer | PASS, 205 tests |
| Integration layer | PASS, 204 tests |
| Hardware-host layer | PASS, 167 tests; 1 environment-dependent skip |
| Confirmatory/index/hygiene layer | PASS, 8 tests |
| Long-run layer | 111 tests collected; not executed |
| Python CLI import/`--help` | PASS, 44/44 |
| Hand-written 600-line limit | PASS |
| `git diff --check` | PASS |

Not run: training, a scientific or confirmatory experiment, simulator execution outside bounded
tests, firmware build/flash, BLE, PPK2, hardware access, or the long-run test bodies.

## Human review

1. Review this branch before merge. No push was performed.
2. Choose an external backup location for the 514 ignored raw evidence files.
3. Recover any later-needed historical implementation by exact Git path/commit; do not restore the
   retired planning/contract trees wholesale.

## Final full-directory audit

The 2026-09-01 closing audit found no remaining cache, virtual environment, build/dist tree,
temporary log, stale archive, untracked file, or unindexed evidence file in the project root.
Accordingly it did not delete protected evidence merely to create another cleanup delta. It added
the small `HUMAN_REVIEW_QUEUE.csv`, refreshed this summary, and generated the external Review
Package requested by the owner.

The default startup surface is only `AGENTS.md` at 56 lines. It does not require planning logs,
contracts, receipts, namespace preflights, or approval chains. The queue contains two human items:
the 29 local commits on `main` that are not on `origin/main`, and external backup of the 514 ignored
indexed evidence files. There are no unidentified untracked human files.

Final audit verdict: **YES — the cleaned branch is a suitable engineering/research starting point
after human review and merge.** This is a repository-readiness judgment, not authorization to run
an experiment, access hardware, or reopen a closed evidence route.

Cleanup stops at this point and awaits human review.
