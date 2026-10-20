# Repository cleanup checkpoint

Updated: 2026-10-19. Branch: `research/p1-data-semantics-20260901`.
Scope: owner-requested whole-project cleanup before further research. The existing Goal remains
ACTIVE; this maintenance pass does not change research state, run experiments or claim completion.
Earlier detailed cleanup checks remain in Git `b0c1501` / `38271d8`, not another report tree.

## Coverage and decisions

Inventoried every regular worktree file outside `.git`, including ignored evidence and the
environment, without following external Skill links. Reviewed current source/test consumers,
documentation/config references, the complete experiment index and all five evidence stores.
This is structural coverage with targeted semantic review, not manual reading of every raw row.

| This pass | Actual action and boundary |
|---|---|
| MERGE | Five EPA entrypoints share fail-closed Git-state and exclusive JSON-writing primitives in existing `src/autorole/utils/provenance.py`; entrypoints, checks and scientific computation remain |
| DELETE | Removed the five copied helper implementations; affected production source is 844 → 783 lines, 31,769 → 28,927 B; regression tests were added, so total repository LOC is not claimed to decrease |
| DELETE | Local temporary branch `cleanup/repository-convergence-20260831`, tip `685678bf15570ebe2914fcfe48144e9dfba4221b`; fully reachable from HEAD, no unique commits, worktree, upstream or stash; recoverable with `git branch cleanup/repository-convergence-20260831 685678bf15570ebe2914fcfe48144e9dfba4221b` |
| MERGE | Replaced this handoff's stale counts and obsolete next-experiment statements; original reports remain in Git |
| KEEP | All indexed positives, negatives and failed runs, unique regression tests, source/rights records, firmware and measurements |
| REVIEW | Existing three specific groups in `HUMAN_REVIEW_QUEUE.csv`; no new archive or review queue |

No whole file was deleted in this pass: no additional cache/build garbage or proven disposable
evidence was found. Do not confuse that with earlier completed removal of 975 files: 971 UWA,
cache, extracted-pack and dashboard-QA files, then four closed ChirpBox rework files. Their raw
negative evidence was retained. An old CLI or an unindexed support file is not automatically waste.

## Inventory at this pass's start

| Metric | Count |
|---|---:|
| Regular files / directories including root, excluding `.git` | 31,696 / 2,885 |
| Logical worktree bytes, including environment | 7,976,326,275 |
| Environment files / bytes | 29,065 / 5,182,727,269 |
| Experiment records / unique artifact paths | 488 / 854 |
| Protected indexed artifact bytes | 2,616,834,263 |
| Test files / test function definitions after added checks | 430 / 2,884 |
| Guide + active-state startup lines | 246 |

The 854 indexed paths all exist and their declared sizes match. This pass did not rehash the
entire 2.62 GB evidence store or change any indexed raw result. The three largest non-environment
files are indexed indoor-training/validation results, not removable build products.

## Fresh validation

- 10 provenance/runner-boundary checks passed in 0.18 s; 53 affected EPA tests passed in 13.33 s;
  12 repository/index checks passed in 0.48 s. One full-store rehash test was explicitly deselected.
- Checks cover existing-file/dangling-symlink rejection, strict JSON and partial-file cleanup,
  private output permissions, fsync failure, dirty/untracked Git state and Git-command failure.
  All five actual preflights reach a mocked compute boundary; no experiment executes.
- Five existing CLI dry-run tests remain source/parent/output-free. Root review caught removed
  `os`/`subprocess` imports before final testing; restored imports and the actual-preflight tests
  prevent relying on dry-run success alone.
- All 1,291 Python files compile without execution or bytecode; 280 YAML, one JSON and five TOML
  configs parse. Every retained test belongs to exactly one suite: unit 337, integration 42,
  hardware-host 39, confirmatory 3, long-run 9. `git diff --check` passes.
- Checks run serially, one numerical thread, nice19/idle I/O, 25 s / 1 GiB limits. Memory PSI was
  zero and available RAM exceeded 10 GB. No training, native evaluation or hardware run.

## Preservation and handoff

Four pre-existing untracked weekly-package files and their two Makefile mappings remain untouched.
The 88 P1 support files have potentially unique provenance; repaired ZIP deliveries have external
archive-identity risk. All stay in place, with the existing specific review recommendations.
Pre-existing pending research/index/dashboard edits remain separate from this cleanup commit.
No infrastructure, environment, physical artifact, remote branch or history was deleted/replaced.
The repository is a leaner continuation point, not evidence of role benefit. Further research uses
the existing Goal/state and must reconcile already-completed pending results before any new run.
