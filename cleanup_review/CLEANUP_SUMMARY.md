# Repository cleanup checkpoint

Updated: 2026-10-19. Branch: `research/p1-data-semantics-20260901`.
Scope: owner-requested cleanup before further research, against starting HEAD `cde6a4b`.
The existing research Goal and active state are unchanged. No experiment was run.

## Coverage and actual changes

Inventoried all regular worktree files outside `.git`, without following external Skill links.
Parsed all tracked Python/config/shell files, read every experiment-index entry and checked all
five evidence stores against indexed paths. Two bounded checks inspected code consumers and
retention candidates. This is whole-tree structural coverage plus targeted semantic review,
not a claim to have manually read every source line or every raw result row.

| Decision | This follow-up's actual action |
|---|---|
| MERGE / DELETE | Removed eight copied implementations: Git-state readers and exclusive JSON writers in three EPA entrypoints, plus event-episode segmentation in two EPA evaluators |
| Reuse | Existing `autorole.utils.provenance` and `epa_aqs_pm25_event_profile._runs`; no new helper framework, dependency or entrypoint |
| Size | Five production files: 1,657 → 1,581 lines; 75,239 → 71,954 B. New regression coverage is counted separately, not presented as production-code savings |
| KEEP | All indexed positives, negatives, failed runs, frozen protocols, firmware/measurements, licenses, unique regressions and current research code |
| KEEP | Other superficially similar writers differ in serialization timing, fsync/close or permissions. No broad mechanical replacement |
| MERGE | Replaced stale checkpoint counts and the already-completed continuous-control handoff in this existing summary; no extra report/archive |
| REVIEW | Existing three specific groups in `HUMAN_REVIEW_QUEUE.csv`, unchanged; no new review tree |

No whole file was safely disposable in this follow-up; no new cache/build directory was found.
Earlier cleanup removed 975 files, consolidated eight entrypoints and removed one fully merged
local temporary branch. Those changes are already in Git; they are not counted as new deletions.
Historical details: `b0c1501`, `38271d8`, `b1689f8`, `c4ef656`.

## Current inventory and protection boundaries

| Metric | Count |
|---|---:|
| Regular files / directories including root, excluding `.git` | 31,712 / 2,885 |
| Logical worktree bytes at start, including environment | 8,024,803,249 |
| Environment files / bytes | 29,065 / 5,182,727,269 |
| Indexed experiment records / unique artifacts | 492 / 859 |
| Protected indexed artifact bytes | 2,664,981,342 |
| Retained test files / test-function definitions | 433 / 2,932 |
| Mandatory guide + active-state lines | 284 |

The five stores contain 949 regular files. All 859 indexed artifacts exist with matching declared
sizes and no conflicting indexed identities. Of 90 unindexed files, 88 are the protected P1
support inventory (968,937 B); the other two are small ResearchOps behavior/runtime files (953 B).
Neither unindexed provenance nor infrastructure is disposable cache. No raw result/config/index,
active-state, source register, dashboard or original/repaired review ZIP was changed or deleted.
This pass did not rehash the entire 2.66 GB evidence store or certify research efficacy.

## Fresh validation and pending work

- RED: three writer-delegation checks and one shared episode-helper check exposed duplication;
  the nine explicit episode-boundary cases already agreed before consolidation.
- Final focused unit/integrity checks: 140 passed in 20.52 s; one full-store rehash explicitly deselected.
  Command: `.venv/bin/python -B -m pytest -q -p no:cacheprovider` on provenance; EPA event-profile,
  sentinel-factorial, priority-access, opportunity, native-recovery, causal-acquisition; repository
  hygiene; experiment-index; and the pending task-reporting test, with
  `-k 'not single_compact_hash_bound_ledger'`. Preflight tests stop at mocked compute boundaries.
- Historical-helper differential: all 10,922 binary event/valid-mask cases of length 0–6 agree;
  all three replaced writers have identical function ASTs to the existing shared writer.
- 1,292 tracked Python files compile without bytecode; 286 YAML, two JSON and five TOML files
  parse; two shell files pass `bash -n`. Every test has exactly one suite: unit 340,
  integration 42, hardware-host 39, confirmatory/integrity 3, long-run 9.
- Added the missing unit mapping for the pending task-reporting test. Its source/test and mapping
  remain outside the cleanup commit, as do the four pre-existing weekly-package files and their
  two human Makefile mappings. No unrelated work is overwritten or bundled.
- Checks run serially with one numerical thread, nice19/idle I/O, 25 s and 1 GiB bounds. No
  training, native evaluation, data preprocessing, long confirmatory or hardware experiment ran.

The tree is a leaner continuation point, not a completed research contribution. Continue from the
existing active state after this maintenance checkpoint; no new Goal, protocol, ledger or ZIP.
