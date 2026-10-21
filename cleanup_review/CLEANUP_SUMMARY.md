# Repository cleanup checkpoint

2026-10-20; branch `research/p1-data-semantics-20260901`; starting HEAD `c3278094`.
Scope: whole-tree structural/reference review, followed by safe code consolidation.
This replaces the previous summary; earlier cleanup details remain in Git, not another archive.

## Actual changes

| Removed duplicate implementation | Consumers consolidated | Existing implementation reused |
|---|---:|---|
| Git HEAD/status collection and tracked/untracked partition | 5 runners | `utils.provenance.repository_state` plus a small shared partition helper |
| Frozen spatial-cell tuple parsing | 2 consumers | `spatial_event_censored_fit._cells` |
| Consecutive incorrect-decision age/reset calculation | 1 consumer | `room_climate_event_code_evaluation._incorrect_ages` |

- Eight duplicate function bodies actually removed/replaced, across nine production files.
  Those files: **2,893 → 2,802 lines; 119,982 → 116,966 bytes** (net −91 lines / −3,016 bytes).
- Three existing test files gain ten regression cases; no test is removed or weakened.
- Two EPA runners put their existing `src` path insertion before importing the shared helper.
  Git commands, failure propagation, raw tracked-status spacing and untracked sorting are retained.
- No algorithm, dataset/config value, split, metric, threshold, model, raw result or dependency changes.
- This summary is shortened in place. Previous helper extraction and historical duplicate CSV
  deletions are not counted again. No new report, ledger, archive, Skill or harness is introduced.

## Whole-tree coverage and retention

The no-symlink-following scan covers **3,824 regular files / 494 directories including root**,
about **3.21 GB**, excluding `.git` and `.venv`. File/directory counts remain unchanged.
This is a code/context reduction, **not a bulk disk-space reduction**.

Regular files reviewed structurally by area: src 587; scripts 284; tests 438; configs 291;
firmware 67; docs 7; outputs 1,649; runs 118; artifacts 21; data 5; legacy .researchops 322.
Other root/dashboard/control files are included. Source/test ASTs and entry/import references
were checked, with semantic review of consolidation candidates—not every historical source
line reread or every experiment independently reproduced.

- **522 index records / 2,336 references / 2,017 unique artifacts / 3,027,630,062 bytes** retained.
  All indexed paths exist and sizes match; IDs are unique. This is not a fresh full-store hash audit.
- Index, source register, active research state and AGENTS remain byte-identical to starting HEAD.
  Guide + active state: **245 lines**; no historical instruction preload or new governance.
- All runs, hardware artifacts, local source files and legacy indexed raw evidence are kept,
  including real negative, failed, closed and superseded results.
- 86 unindexed P1 support/restoration files (965,985 bytes) stay protected by the existing review queue.
  Ten unindexed current paid-prefix files (4,048,612 bytes) are in-progress evidence, not cache.
- Two legacy runtime config/log files outside the index are infrastructure, not disposable outputs.
  Historical delivery ZIPs remain; their external identity dependencies are not resolved.
- No nonempty byte-identical tracked file, external-environment cache, or safely disposable whole
  experiment/test file was established. Similar names, old dates and negative outcomes are not
  deletion criteria. The identical Room Climate gate bodies stay separate to preserve local
  dependency/monkeypatch behavior until there is a useful shared-interface change.
- Protected pre-existing Makefile edits and four weekly-package repair scripts/tests retain
  their recorded bytes and are excluded from the cleanup commit.
- One worktree, two meaningful local branches, no stash; no disposable branch/worktree identified.
  ResearchOps, hooks, firmware, rights/licenses and the research Goal remain untouched.

## Fresh verification

- **299 relevant tests passed in 10.86 s**, covering shared provenance, repository hygiene,
  five runner boundaries, spatial contracts and Room Climate error-age/reset behavior.
  New helper/alias regressions failed before consolidation and pass afterward.
- All five affected CLIs pass source-free, non-writing dry-runs without `--actual`.
- Five runner AST comparisons show only the shared status implementation and two import-path
  order changes; original subprocess calls and status partition ASTs agree.
- **1,303 Python files compile without bytecode; 292 YAML/YML, two JSON and five TOML parse**.
  Independent scoped review found no actionable risk. `git diff --check` passes.
- Single-thread, low-priority checks with 25-second / 1-GiB stage bounds.
  No training, preprocessing, experimental rerun, download, hardware operation or long suite.

Maintenance is complete. Goal remains ACTIVE and scientifically incomplete.
Current paid-prefix saved-result audit remains pending; this cleanup neither runs it nor
changes its frozen design or silently discards its negative result.
