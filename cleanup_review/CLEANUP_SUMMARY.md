# Repository cleanup checkpoint

Updated: 2026-10-20. Branch: `research/p1-data-semantics-20260901`.
Scope: owner-requested whole-tree simplification before further research; starting HEAD `b64e87d`.
The full research Goal remains ACTIVE. No research run or route change is part of this cleanup.

## Coverage and actual changes

Enumerated every regular worktree file/directory outside `.git`, including environment metadata,
without following external Skill links. Inspected all current Python syntax/ASTs, tracked config
syntax, test-layer coverage, documentation/entrypoint references and all indexed evidence paths.
Two bounded agents checked code duplication and document/config/evidence retention independently.
This is whole-tree structural coverage plus targeted semantic inspection, not manual rereading of
every historical source line or every raw result value. No infrastructure or environment changed.

| Decision | Action in this checkpoint |
|---|---|
| MERGE / DELETE | Replace 126 identical tuple-status Git snapshot implementations with `autorole.utils.provenance.repository_state_lines`; retain thin `_repository_state()` wrappers for each script's current `ROOT` |
| Compatibility | Preserve command arguments/order, `check_output` exceptions/inherited stderr, HEAD stripping, tuple/splitlines status, launch checks and thread settings; move all 126 existing path bootstraps unchanged |
| KEEP after self-review | Exclude six otherwise matching MHEALTH/OPPORTUNITY runners: they lacked a module-level source bootstrap, so importing the shared helper would add a package-installation requirement to their early dry-run path; their files have zero diff |
| KEEP | The raw-string snapshot API and custom/double-HEAD race guards have different contracts and remain separate; no scientific algorithm/evaluator changed |
| DELETE | Remove our own unexecuted capacity YAML draft and undo its 67-line test draft, which referenced a nonexistent inspector; restore the last completed experiment in active state; no experiment result was generated or removed |
| KEEP | No cache/build files remained in this inventory; do not claim previous cache deletion again |
| MERGE | Replace this superseded checkpoint summary instead of appending another report; earlier cleanup remains in Git history |
| KEEP | All positive/negative/failed raw results, source/split/rights records, hardware artifacts, firmware inputs, licenses and unique regressions |
| KEEP / REVIEW | Preserve the existing three specific groups in `HUMAN_REVIEW_QUEUE.csv`; do not move them into an archive |

This checkpoint removes **439 production lines / 20,893 bytes across 127 files**, excluding tests
and documentation. Earlier hash-helper (`64e5f94`) and JSON-writer (`96c35c2`) consolidations are
not counted again. No new dependency, governance record, archive or parallel index was added.

## Size and retention

| Metric | Before | After |
|---|---:|---:|
| Regular files / directories outside `.git` | 31,730 / 2,884 | 31,729 / 2,884 |
| Files excluding `.venv` | 2,665 | 2,664 |
| Environment files / bytes | 29,065 / 5,182,727,269 | unchanged |
| Indexed records / references / unique artifacts | 499 / 870 / 866 | unchanged |
| Protected indexed artifact bytes | 2,908,224,813 | unchanged |
| Guide + active-state lines | 285 | under 300 |

Logical size remains about 8.27 GB with the environment, 3.09 GB without it (decimal units).
Before cleanup: 8,268,821,989 B. This is maintainability/context simplification, not major disk
recovery: the dominant environment and protected raw evidence remain necessary.

All 870 artifact references resolve to 866 safe, non-conflicting paths with matching sizes.
The five stores contain 956 files: 866 indexed plus 88 P1 historical support/recovery files
(968,937 B) and two ResearchOps runtime/log files (953 B). None was proved safely disposable.
All 21 measured/support files under `artifacts/` remain protected.

All seven current docs and tracked YAML configs were checked for reference/duplicate candidates;
no exact duplicate config was found. Two configs without current textual references retain unique
evaluation/source boundaries, so lack of references alone was not treated as proof of uselessness.

Original/repaired delivery ZIPs are retained: matching member metadata does not establish equal
outer ZIP identity or absence of external references. There is one worktree, no stash and no
proven disposable temporary branch. `main` is retained. Smoke-named loader tests and small model
configs still cover unique behavior or serve live entrypoints; their names are not deletion grounds.

## Fresh verification and boundaries

- Observed RED: the new tuple-snapshot regression failed on the missing shared helper; GREEN
  includes empty/dirty/rename/Unicode/CRLF status and both Git-command failure positions.
- 180 focused checks passed in 3.94 s: provenance, repository hygiene, P1R Task A, Beijing event,
  BattLeDIM task semantics, Daphnet active probe and compact index checks. Five full-store,
  large-result or native-coverage checks were deliberately deselected; no native data was opened.
- Across all 126 final consumers, whole-module ASTs differ only in the intended helper/import/
  bootstrap changes; 1,512 mocked historical/shared return/error/call comparisons agree.
- All 1,302 current Python files compile without bytecode; 292 tracked YAML/YML, two JSON and
  five TOML files parse. The inventory contains 435 test modules / 3,010 test function definitions,
  not expanded pytest case counts; two modules are the preserved untracked weekly-package tests.
- Two broader validation attempts could not load `libtorch_cpu.so` under the existing 1 GiB
  address-space cap: capacity-search collection, then a hardware shape runner after 138 other
  checks passed. These are not reported as passing. The cap was not raised; the environment and
  tests were not weakened. Compilation/differential coverage does not replace their execution.
- All-index path/size checks are fresh; this is **not** a fresh 2.91 GB raw-data rehash or an
  independent scientific reproduction. No experiment, preprocessing, training or hardware ran.
- Checks ran serially at nice19/idle I/O, one numerical thread, at most 25 s / 1 GiB per command.
- The four pre-existing weekly-package files and their two Makefile mappings remain untouched
  and outside the cleanup commit. No Agent/ResearchOps configuration or research route changed.

This is a smaller validated continuation point, not scientific completion or a claim that every
historical route is active. Retain the existing Goal and its frozen evidence boundaries.
