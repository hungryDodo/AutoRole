# Repository cleanup checkpoint

2026-10-20; branch `research/p1-data-semantics-20260901`; starting HEAD `23616d5`.
Scope: code, test/config consumers, experiment/evidence stores, docs and startup state.
This refresh replaces the previous cleanup summary; no second report/index/archive is added.
Counts below describe this cleanup checkpoint, not subsequent research additions; current
evidence totals and decisions remain in `ACTIVE_RESEARCH_STATE.yaml` and the single index.

## Actual consolidation

| Repeated implementation | Copies replaced | Shared implementation |
|---|---:|---|
| Ignored, nonexisting output-path guard | 74 | `utils.provenance.safe_ignored_output` |
| Config mapping/list/scalar canonicalization | 19 | `utils.config.canonical_config_value` |
| Strict frozen-config comparison | 3 | `utils.config.exact_config_equal` |

- **98 production files; net −483 lines / −23,709 bytes.** Old duplicate bodies are actually
  removed. Output runners retain small wrappers using their current `ROOT` and `OUTPUT_ROOT`;
  config consumers retain their original private names through imports. No experiment math,
  config values, splits, baseline, metric, threshold, output format or dependency changes.
- Preserve output guard order, Git ignore/tracking checks, symlink/existence rejection, exception
  text and no-write behavior. Keep canonical key-collision/string fallback and exact bool/int/
  float/list/dict semantics, including legacy dict-key equality.
- Remove superseded historical summaries and 31 old evidence IDs from default startup state;
  all underlying records/raw files remain in the single index and previous prose in Git.
  **Guide + state: 315 → 242 lines.** Full mission, frozen recipe and held-data boundaries remain.
- Correct contradictory active instructions: the source expansion already ended at 218/288 clips;
  no 128/256 curve was run. Retain its recipe and failure, prohibit implicit retry/reselection or
  incomplete-cohort scoring. This is source access failure, not a scientific negative.
- Correct the dashboard's obsolete “semantic task pending” card and refresh its existing derived
  view to 513 records / 1,232 artifacts. No new UI framework, report or parallel evidence index.
- Earlier `aa407e5` six-parser extraction (−76 lines), Daphnet/writer cleanup and historical
  duplicate CSV removals are **not counted again**.

## Whole-tree coverage and retention

Enumerated every regular file/directory outside `.git`, without following 15 symlinks. The scan
covered **29,673 files / 2,465 directories**, including the installed `.venv`; outside `.venv`:
**3,395 files / 485 directories**, approximately **3.13 GB**. File/directory counts are unchanged:
this is code/context consolidation, not a claimed bulk disk-space reduction. Regenerated ignored
dashboard assets reflect newer evidence and can grow independently of source-code reduction.

Coverage by regular files: `src` 587, `scripts` 284, `tests` 438, `configs` 291, `firmware` 67,
`docs` 7, `outputs` 1,220, `runs` 118, `artifacts` 21, `data` 5, `.researchops` 322. Remaining
root/dashboard/control files were included. `.venv`: 26,278 files / 5,113,860,107 bytes, untouched.

This is structural/AST/reference coverage plus targeted semantic review, **not** line-by-line
rereading or independent reproduction of every historical experiment. No nonempty byte-identical
tracked file or non-environment cache was found. No additional safe whole-file deletion was
established; unique regressions and negative-result runners were not deleted for their names.

Evidence protection:

- **513 records / 1,237 artifact references / 1,232 unique artifacts / 2,938,577,993 bytes**.
  All indexed paths, sizes, identities, raw-result bindings and related-artifact references
  resolve; the index and source register remain byte-unchanged. No fresh full-store hash claim.
- All 118 `runs`, 21 hardware `artifacts`, five `data` and 322 legacy `.researchops` files remain.
  Hardware captures, firmware, rights, licenses, historical failures and delivery ZIPs are kept.
- `outputs`: 768 exact-indexed paths plus 452 accounted-for unindexed files. The latter are
  86 protected historical P1 support/recovery files (965,985 bytes) and 366 files from the
  interrupted source expansion (12,310,029 bytes). Both groups are KEEP/REVIEW, not trash.
- Existing human-review queue stays at three concrete groups: weekly repair work, P1 support,
  repaired ZIP pair. Modified `Makefile` plus four untracked weekly-package scripts/tests retain
  their original bytes and are excluded from this checkpoint's commit.
- One worktree, no stash, two meaningful local branches; no disposable branch/worktree identified.
  ResearchOps, hooks, Skills, permissions and Goal are unchanged; no new governance hierarchy.

## Fresh verification

- RED observed for the missing shared helpers; final **328 passed / four expensive integrity
  checks deselected, 4.90 s**. Suites: provenance; three BATADAL config/regression suites; six
  BattLeDIM parser/runner suites; repository hygiene, data types and bounded experiment-index.
- A disjoint focused selection across 19 affected data/config suites: **46 passed / 124
  deselected, 13.55 s**, selecting config/contract/dry-run/nonwriting/roster/startup checks.
  Combined: **374 distinct passing cases**; no full training, hardware or confirmatory run.
- AST differential: all 74 output runners retain other ASTs unchanged; shared guard equals the
  old body after root-variable renaming. Config consumers: 22 real imports pass and non-target
  ASTs match. Canonical JSON bytes match the old helper for **all 290 YAML configs**.
- Contracts include ignored/unignored paths, existing files, broken/live symlinks, Git failure,
  dynamic runner-root delegation, and a real temporary Git index rejecting a tracked file under
  an ignored directory without creating an output. Config cases cover nested values, key
  collisions, tuple conversion, scalar fallback, bool/int/float distinction and list order.
- **1,299 tracked + four protected untracked Python files compile** without bytecode;
  **292 YAML/YML + two JSON + five TOML** parse. `git diff --check` passes.
- Existing dashboard: 27 headline artifact hashes, 14 pages, three charts, navigation/filter,
  source-ID, escaping and standalone checks pass; zero missing indexed artifacts. It remains a
  derived review view, not the deferred live simulator or new scientific evidence.
- Low-priority, single-numeric-thread checks with 25-second / 1-GiB per-stage limits. No data
  download, preprocessing, model fit, experimental rerun or physical operation in this cleanup.

Maintenance completed at `48aa3286`. Research Goal remains ACTIVE and scientifically incomplete.
Subsequent recovery/diagnosis and frozen fresh-speaker results are in the current state/index,
not backfilled into the cleanup statistics. Follow-up found no disposable new raw artifacts;
obsolete pending/retry instructions were replaced in place, not copied into another summary.
