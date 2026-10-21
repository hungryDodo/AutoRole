# Repository cleanup checkpoint

2026-10-21; branch `research/p1-data-semantics-20260901`; this pass starts at `6d565115`.
This replaces the previous checkpoint's duplicated progress/handoff prose, not the experiment
index. Scope: every-directory inventory, code/reference/duplicate review and all indexed raw
bytes; not a claim to have reread every historical line or reproduced every experiment.

## Actual consolidation

- EPA AQS two-stage and qualifier-sensitivity adapters now reuse the existing opportunity
  model-fitting helper, including its mapping validation and numeric coercions.
- Two spatial-event configuration validators reuse the existing predictive configuration's
  effective-cell parser, preserving malformed-input behavior and frozen configuration checks.
- FlockLab adaptive-receiver and burst-feedback evaluators share their identical case-gain
  calculation in the already-imported cross-month module. Partitioning, zero-denominator
  rejection and floating-point operations are unchanged.
- Seven production files: **16 lines added / 74 deleted; net 58 removed**. Six duplicate
  function bodies are gone; no new utility file, dependency, CLI or experiment was introduced.
- Three existing test files gain three focused regressions. Independent AST comparison confirms
  all 18 pre-existing test functions/decorators in those files are unchanged. Shared helper
  bodies/defaults also match their removed copies. Repository searches found no consumers of
  the former local dependency imports; monkeypatches must now target the shared owner module.
- The earlier fixture/provenance consolidations remain in Git (`f1f85d09`, `86810b38`). Their
  chronological reports are no longer repeated here. The completed LOCATA-plan compaction is
  retained; this maintenance pass does not modify its current TaskSpec or active research state.

## Coverage and retention

| Measure | Before this pass | After this pass |
|---|---:|---:|
| Regular files | 4,250 | 4,250 |
| Directories, including root | 515 | 515 |
| Logical disk size | ~3.267 GB | ~3.267 GB |
| Tracked test files | 436 | 436 |
| Tracked test-function definitions | 3,143 | 3,146 |
| Mandatory guide + active state | 251 lines | 251 lines |

Counts exclude `.git`, virtual environments, node_modules and symlink targets. Source, scripts,
tests, configs, firmware, docs, dashboard, root controls, metadata and all five raw stores were
inventoried. AST duplicate review covered 1,312 tracked Python files; no byte-identical tracked
whole-file pair of at least 128 bytes was found. No disposable cache/build/temp tree was found,
so no whole file was deleted merely to reduce the count or because its experiment was negative.

- **553 index rows / 2,770 references / 2,439 unique artifacts / 3,087,703,338 unique bytes**.
  Fresh streaming verification of every raw path, size, SHA and result binding passed in
  **2.073s**, with zero missing files, conflicting identities or mismatches. Repeated references
  are not duplicate physical copies. The index and raw bytes are unchanged by this pass.
- Firmware's 67 files, all 21 hardware artifacts, licenses, third-party provenance, ResearchOps,
  hooks/Skills, external native-source cache and six historical delivery ZIPs remain intact.
- Of 88 unindexed raw-store files, 86 are historical P1 support/restoration material already in
  the review queue; two are ResearchOps behavior configuration/log files, not disposable output.
- Existing `HUMAN_REVIEW_QUEUE.csv` retains three concrete categories: four untracked weekly
  package files; the P1 support material; historical ZIP delivery identities. Keep these in place,
  not in a new archive. The pre-existing two-line Makefile edit and four untracked files are
  unchanged and excluded from this cleanup's commit.
- One worktree, two retained local branches and no stash; no expendable stage branch was found.

## Fresh checks and handoff

- **306 distinct related checks passed**: core/provenance/hygiene/FlockLab 263 in 3.04s; EPA 28
  in 10.08s; spatial-event 15 in 17.80s. They include offline CLI/default-no-write checks and
  synthetic tests, not new scientific runs. The three consolidation regressions failed before
  aliasing and passed afterward; no unique regression was removed.
- **1,316 Python files compile without bytecode; 303 YAML and five TOML files parse**.
  `git diff --check` passes. No full training, hardware or confirmatory suite was run. Raw-byte
  verification does not claim full historical-config replay or scientific reproduction.
- Checks used one numerical worker/thread, nice19/idle I/O and at most 25s/1GiB per stage.
  No research protocol, split, source data, metric, model or result was changed.

The repository is leaner and ready for the existing next action. Research Goal/state remain
unchanged; use `ACTIVE_RESEARCH_STATE.yaml` for that action, not another duplicated plan here.
