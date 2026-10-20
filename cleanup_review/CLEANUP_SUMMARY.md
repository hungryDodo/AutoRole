# Repository cleanup checkpoint

Updated: 2026-10-19. Branch: `research/p1-data-semantics-20260901`.
Scope: owner-requested whole-tree simplification before further research, starting at `a8ba9ef`.
The research Goal, active state, experiment index and raw results are unchanged. No experiment ran.

## Coverage and actual changes

Enumerated every regular worktree file and directory outside `.git`, without following external
Skill links. Inspected all tracked Python syntax/function ASTs, parsed tracked configs, checked
test-suite ownership, read all 493 index records, and compared all five evidence stores with
indexed paths/sizes. Independent bounded checks inspected code consumers and retention candidates.
This is whole-tree structural coverage plus targeted semantic review, not a claim to have manually
read every source line or every raw result value. The existing environment was counted, not changed.

| Decision | This checkpoint's actual action |
|---|---|
| MERGE / DELETE | Removed four indoor-runner copies of Git-state reading, six BATADAL/EPA copies of private exclusive/fsync JSON writing, and two EPA copies of event-episode segmentation |
| Reuse | Existing `autorole.utils.provenance` and `epa_aqs_pm25_event_profile._runs`; retained private wrappers/aliases and existing entrypoints; no new helper framework or dependency |
| Production size | 12 files: 2,703 → 2,595 lines; 105,605 → 101,093 B. Tests are counted separately, not presented as production savings |
| KEEP | All indexed positive, negative, failed and read-only evidence; current source/configs; unique regressions; firmware, measured hardware artifacts, licenses and source-rights records |
| KEEP | Other similar writers have different serialization timing, close/fsync, permissions or cleanup semantics; no blanket replacement |
| MERGE | Replaced this summary's superseded checkpoint counts and completed handoff; no extra report, archive, registry or ZIP |
| REVIEW | Existing three specific groups in `HUMAN_REVIEW_QUEUE.csv` remain in place and unchanged |

No whole file was proven safely disposable in this checkpoint. No project cache/build/scratch
output was found outside the protected environment; no arbitrary file-count deletion was made.
Earlier removal of 975 files and a merged temporary branch belongs to prior cleanup, not this
checkpoint. There is one worktree; `main` is not a disposable temporary branch; stash is empty.

## Inventory and protection

| Metric | Before | After |
|---|---:|---:|
| Regular files / directories, including environment, excluding `.git` | 31,718 / 2,884 | 31,718 / 2,884 |
| Logical worktree bytes, including environment | 8,036,481,497 | 8,036,480,577 |
| Regular files excluding environment | 2,653 | 2,653 |
| Environment files / bytes, unchanged | 29,065 / 5,182,727,269 | 29,065 / 5,182,727,269 |
| Indexed records / unique artifacts | 493 / 860 | 493 / 860 |
| Protected indexed artifact bytes | 2,670,744,405 | 2,670,744,405 |
| Retained test files / function definitions, including pre-existing untracked tests | 434 / 2,954 | 434 / 2,955 |
| Mandatory guide + active-state lines | 274 | 274 |

All 860 indexed artifacts exist with declared sizes and non-conflicting identities. The five
stores contain 951 regular files: 860 indexed; 88 historical P1 support files (968,937 B); two
ResearchOps behavior/runtime files (953 B); and the newly completed, not-yet-indexed
`outputs/p1r_epa_aqs/epa_aqs_pm25_reporting_refresh_control_v1.json` (5,817,535 B). The latter is
referenced by the current config/state and is protected work, not scratch. Retain it in the next
normal research checkpoint before attempting another run; this maintenance did not rerun it.

All original/repaired review ZIPs and uncertain human work remain intact. Similar ZIP member
metadata does not justify deleting separately delivered archives whose external identities may
matter. No raw evidence, config, index, source register, dashboard or Agent infrastructure changed.

## Fresh validation and handoff

- RED: four delegation failures, then six writer-delegation failures and one episode-helper
  identity failure exposed the copies. The explicit episode-boundary cases already agreed.
- Final disjoint focused batches: 93 passed in 1.06 s; 84 passed in 18.83 s; 40 passed in 5.28 s
  (217 total). Only the existing full-store rehash was deselected from the evidence-index tests.
  Suites: provenance; four BATADAL modules; two EPA conflict-slot runners; EPA event-profile,
  acquisition, task-loss metrics and predictive-utility; four indoor development/context modules;
  repository hygiene; experiment index. Preflight tests stop at mocked compute boundaries.
- All six historical writer function ASTs exactly match the shared writer after renaming;
  both historical episode implementations agree in all 10,922 binary event/valid-mask cases
  of length 0–6. Shared-writer checks retain non-overwrite, symlink, strict-JSON, private-mode
  and fsync-failure cleanup coverage.
- 1,296 tracked Python files compile without bytecode; 288 YAML, two JSON and five TOML files
  parse. Index checks here cover paths, declared sizes and identity consistency, not a fresh
  rehash of the complete 2.67 GB evidence store or scientific reproduction.
- Existing unrelated work stays out of this cleanup: four untracked weekly-package files and
  their two Makefile integration mappings. No history reset, worktree creation or remote deletion.
- Checks ran serially, one numerical thread, nice19/idle I/O, at most 25 s / 1 GiB per stage.
  No training, native evaluation, preprocessing, long confirmatory or hardware experiment ran.

This is a smaller, validated continuation point, not a completed research contribution. Resume
the existing Goal after maintenance; no new Goal, protocol, ledger or review package was created.
