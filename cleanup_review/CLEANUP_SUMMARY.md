# Repository cleanup checkpoint

Updated: 2026-10-20. Branch: `research/p1-data-semantics-20260901`.
Scope: owner-requested whole-tree simplification before further research; starting HEAD `bec75e0`.
No experiment ran. The research Goal/state, experiment index and original results are unchanged.

## Coverage and decisions

Enumerated every regular worktree file/directory outside `.git`, without following external
Skill links. Checked tracked Python syntax and function ASTs, parsed tracked configurations,
inspected source/test/entrypoint references and documentation, and checked all 495 index rows
against the five evidence stores. Independent bounded checks covered code duplication and
retention candidates. This is whole-tree structural coverage with targeted semantic review,
not a claim to have manually read every code line or every raw result value. Installed environment
contents were counted, not modified.

| Decision | Actual action |
|---|---|
| MERGE / DELETE | Removed 48 duplicate 1 MiB streaming file-hash implementations from 46 dataset CLIs and two adapters; reuse existing `autorole.utils.provenance.sha256_path` |
| Compatibility | Retained private `_sha256` names as aliases, existing call sites, import bootstraps, CLI behavior and error semantics; removed 15 now-unused hashlib imports |
| DELETE / CORRECT | Removed superseded P1 result prose and the misleading current “P2 is blocked” wording from `docs/datasets.md`; point to the existing index and active state |
| KEEP | Original positive/negative/failed evidence, source and split/rights constraints, measured hardware artifacts, firmware inputs, licenses, retained entrypoints and unique regressions |
| KEEP | Standalone tools without an existing source bootstrap and writers with different serialization/fsync/permission semantics; no blanket helper replacement |
| REVIEW | Existing three specific retention groups in `HUMAN_REVIEW_QUEUE.csv` remain intact; no new archive, ledger, report tree or ZIP |

No whole file was established as safely disposable. No cache/build/scratch candidate was found
outside the protected environment. No raw evidence was deleted to meet a file-count target.
Earlier cleanup changes belong to Git history, not this checkpoint's savings.

## Size and protection

| Metric | Before | After |
|---|---:|---:|
| Changed production files: lines | 9,624 | 9,274 |
| Changed production files: bytes | 367,458 | 359,814 |
| Regular worktree files / directories, excluding `.git` | 31,721 / 2,884 | 31,721 / 2,884 |
| Regular files excluding environment | 2,656 | 2,656 |
| Environment files / bytes | 29,065 / 5,182,727,269 | unchanged |
| Indexed records / unique artifacts | 495 / 862 | 495 / 862 |
| Protected indexed artifact bytes | 2,682,188,849 | unchanged |
| Guide + active-state lines | 288 | 288 |

The production reduction is 350 lines / 7,644 bytes; regression tests are not counted as
production savings. Logical worktree size remains approximately 8.04 GB including the environment,
or 2.86 GB without it. This was code/documentation simplification, not a major disk-space recovery.

All 862 indexed paths exist with declared sizes, safe targets and non-conflicting identities.
There are 866 artifact references because some evidence rows legitimately share files. The five
stores contain 952 regular files: 862 indexed and 90 unindexed. Those 90 are the 88 protected
historical P1 support/recovery files (968,937 B) plus two ResearchOps runtime/log files (953 B).
Both recent refresh-control results are already indexed and remain unchanged.

All original/repaired delivery ZIPs are retained; equal member metadata does not establish
interchangeable external archive identity. There is one worktree, no stash and no proven
disposable temporary branch. `main` is not removed.

## Fresh checks and remaining development

- The new delegation check first exposed three script copies; all final affected checks pass.
- 200 test cases passed across provenance, Room Climate/Exathlon, representative Beijing/Intel/
  FlockLab/P1 CLIs, existing EPA task-reporting/runner tests and index/hygiene checks.
- At this cleanup checkpoint, `tests/test_epa_aqs_pm25_rendezvous.py` was an untracked six-function
  RED draft awaiting implementation and suite mapping, producing one suite-ownership failure.
  It was not deleted or counted as passing. Subsequent Goal continuation implemented the protocol
  and assigned its now-passing expanded regressions to the existing unit suite.
- One full-store rehash test was deselected. All-index path/size checks are fresh, not a fresh
  rehash or independent scientific reproduction.
- All 48 consumers imported successfully; 48 whole-module AST comparisons found only the intended
  helper/import changes. Historical and shared hashes/errors agreed in 288 checks, including empty,
  binary, multi-chunk and symlink inputs, missing files and directory errors.
- All 1,301 current project Python files compile without bytecode. All 289 tracked YAML/YML,
  two JSON and five TOML files parse. All 435 test files were inventoried (2,973 test function
  definitions, not expanded parametrized case counts).
- Checks ran serially, one numerical thread, nice19/idle I/O, at most 25 s / 1 GiB per command.
  No training, native evaluation, data preprocessing, long confirmatory or hardware experiment ran.
- Unrelated work is preserved and excluded from the cleanup commit: four weekly-package files
  and their two Makefile integration mappings. At cleanup time the rendezvous draft was uncommitted.
  These were the cleanup-time draft/status; later validated continuation commits retain the
  protocol and its regressions. No reset, worktree creation, remote deletion or Agent/ResearchOps
  configuration change occurred.

The cleanup is a validated smaller continuation point, not research completion or a claim of an
all-green unfinished development tree. Keep the existing Goal; resume the named development task
after this maintenance boundary.
