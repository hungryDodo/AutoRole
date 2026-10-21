# Repository cleanup checkpoint

2026-10-21; branch `research/p1-data-semantics-20260901`; pass starts at `6c558b7b`.
Whole-tree inventory/reference review and targeted semantic cleanup, not a claim that every
historical line was reread or every experiment reproduced. Earlier checkpoints remain in Git.

## Actual DELETE / MERGE

- Deleted the 12-line duplicate UK-AIR `_kalman_update`; import the existing Indoor implementation
  through an already-present dependency. Same `FieldModel`, NumPy operations and module API;
  no new module, library or scientific method. Production file shrank by 11 net lines.
- Removed the empty generated directory `outputs/dashboard/`; no file or evidence was inside.
  The dashboard builder can recreate it for its optional browser fixture.
- Replaced this stale cleanup handoff instead of adding another report. Corrected the active
  state's obsolete source frontier using the already-finished transfer reports; Goal, hypotheses,
  frozen TaskSpec and research route are unchanged. No download/research run launched by cleanup.
- Previous topology/Intel consolidations are not counted again. No safe whole-file deletion
  established; no cache/build tree or byte-identical tracked source/config/document found.

## Coverage and KEEP

| Measure | Before | After |
|---|---:|---:|
| Regular files | 3,900 | 3,900 |
| Directories, including root | 501 | 500 |
| Logical size | ~3.23 GB | ~3.23 GB |

Counts exclude `.git`, `.venv` and symlink targets, including the external dataset store.
Code, scripts, tests, configs, firmware, docs, root controls, dashboard and all five raw stores
were included in the structural inventory. Code scan covered 1,306 Python files; source-only
AST duplicate groups of at least eight lines fell from nine to eight. Remaining similar helpers
are not automatically interchangeable: e.g. Intel Pareto routines resolve different metric vectors.

- Single index unchanged: **536 records / 2,401 references / 2,082 unique artifacts /
  3,052,402,746 declared bytes**. All artifact paths, sizes and row references resolve without
  conflict; this is not a new 3GB content rehash. Original positives, negatives and failures kept.
- Firmware, 21 hardware artifacts, licenses, third-party provenance and research infrastructure
  unchanged. Large evidence stores and historical ZIP deliveries are not disposable build output.
- **436 test files / 3,079 test definitions** remain classified once: unit343, integration42,
  hardware-host39, integrity3, long-run9. Existing regression coverage was not deleted.
- Three existing review categories remain in `HUMAN_REVIEW_QUEUE.csv`: uncertain weekly-package
  work, unindexed P1 support/restoration material, and historical ZIP identities. No new archive.
  Pre-existing Makefile changes and four untracked weekly-package files remain untouched.
- One worktree, two meaningful local branches, no stash; `main` has unique commits, so no branch
  or worktree was removed. Research Goal remains ACTIVE and scientifically incomplete.

## Fresh validation

- New reuse guard first failed on the duplicate, then **279 relevant tests passed in4.18s**.
- Original and shared update ASTs match; **12 differential cases are bit-exact** across empty,
  single, complete and reversed observation subsets. Independent static review found no cycle,
  changed globals or API/monkeypatch regression. An initial one-node differential fixture was
  invalid under the existing `FieldModel` contract; corrected to valid2/3/7-node fixtures.
- **1,306 Python files compile without bytecode; 293 YAML, 2 JSON and 5 TOML files parse**.
- **41 evidence-retention tests passed in4.29s; four expensive replays deselected**.
  No training, preprocessing, hardware, long suite or Torch collection used for cleanup.
- Guide + active state: **228 lines**. Evidence index, five protected human files, active Goal,
  TaskSpec, source register, infrastructure and original evidence remain unchanged; diff check passes.

## Resumable handoff

The prior source transfer is terminal, not live: 15 accepted requests and a zero-byte TLS failure
on request015. Preserve all17reports and the external54,753,308-byte partial. No full audio CRC,
sample decode or model result exists. Next research action is to index that completed failure and
diagnose transport; any later resume starts at byte3284045973 with the recorded size/SHA guard,
not the obsolete pilot frontier. Cleanup does not reopen consumed evaluation boundaries.
