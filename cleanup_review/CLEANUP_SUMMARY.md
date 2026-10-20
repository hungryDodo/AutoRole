# Repository cleanup checkpoint

Updated: 2026-10-20. Branch: `research/p1-data-semantics-20260901`.
Scope: owner-requested whole-tree simplification before further research; starting HEAD `8b0a10d`.
The research Goal/state, experiment index, configs and original results are unchanged.

## Coverage and actual changes

Enumerated every regular worktree file/directory outside `.git`, including environment metadata,
without following external Skill links. Reviewed source/test ASTs, configuration syntax,
entrypoint references, documentation and all indexed evidence paths. Independent bounded agents
checked code duplication and evidence retention; a separate reviewer checked the shared writer.
This is whole-tree structural coverage plus targeted semantic inspection, not manual rereading of
every source line or every raw result value. The installed environment remains intact.

| Decision | Action in this checkpoint |
|---|---|
| MERGE / DELETE | Replace 75 identical pre-serializing exclusive JSON writers with one shared implementation in `autorole.utils.provenance`; remove eight unused `os` imports |
| Compatibility | Preserve `_exclusive_json` aliases, source bootstraps, exact output bytes, serialize-before-mkdir ordering, exclusive creation, private permissions and failure cleanup |
| KEEP | The existing fsync writer has different durability/failure semantics and remains separate; repository-state capture is unchanged |
| DELETE | Remove `.pytest_cache/`: five generated files, 21,012 logical bytes, three directories; pytest can recreate it |
| MERGE | Replace this superseded checkpoint summary instead of appending another report; earlier cleanup remains in Git history |
| KEEP | All positive/negative/failed raw results, source/split/rights records, hardware artifacts, firmware inputs, licenses and unique regressions |
| KEEP / REVIEW | Preserve the existing three specific groups in `HUMAN_REVIEW_QUEUE.csv`; do not move them into an archive |

The production reduction is **891 lines / 33,670 bytes across 76 files**, excluding added tests
and documentation. The earlier 48-helper hash consolidation is not counted again.

## Size and retention

| Metric | Before | After |
|---|---:|---:|
| Regular files / directories outside `.git` | 31,733 / 2,887 | 31,728 / 2,884 |
| Files excluding `.venv` | 2,668 | 2,663 |
| Environment files / bytes | 29,065 / 5,182,727,269 | unchanged |
| Indexed records / unique artifacts | 498 / 865 | unchanged |
| Protected indexed artifact bytes | 2,908,215,010 | unchanged |
| Guide + active-state lines | 293 | unchanged |

Logical size remains about 8.27 GB with the environment, 3.09 GB without it. This is code/context
simplification and a small cache removal, not major disk-space recovery.

All 869 artifact references resolve to 865 safe, non-conflicting paths with matching sizes.
The five stores contain 955 files: 865 indexed plus 88 P1 historical support/recovery files
(968,937 B) and two ResearchOps runtime/log files (953 B). None was proved safely disposable.
All 21 measured/support files under `artifacts/` remain protected.

Original/repaired delivery ZIPs are retained: matching member metadata does not establish equal
outer ZIP identity or absence of external references. There is one worktree, no stash and no
proven disposable temporary branch. `main` is retained. Smoke-named loader tests and small model
configs still cover unique behavior or serve live entrypoints; their names are not deletion grounds.

## Fresh verification and boundaries

- Observed RED before implementation: the new sharing regression failed on the missing helper.
- 201 relevant test cases passed: 124 provenance, 55 representative runner/math/hygiene and 22
  Beijing/Intel/index checks. Four large-artifact/full-store tests were deliberately deselected.
- Across all 75 consumers, whole-module ASTs differ only in the intended writer/import changes;
  525 independent historical/shared byte, mode and error comparisons agree.
- All 1,302 current Python files compile without bytecode; 292 tracked YAML/YML, two JSON and
  five TOML files parse. The inventory contains 435 test modules / 3,007 test function definitions,
  not expanded pytest case counts; two modules are the preserved untracked weekly-package tests.
- All-index path/size checks are fresh; this is **not** a fresh 2.91 GB raw-data rehash or an
  independent scientific reproduction. No experiment, preprocessing, training or hardware ran.
- Checks ran serially at nice19/idle I/O, one numerical thread, at most 25 s / 1 GiB per command.
- The four pre-existing weekly-package files and their two Makefile mappings remain untouched
  and outside the cleanup commit. No Agent/ResearchOps configuration or research route changed.

This is a smaller validated continuation point, not scientific completion or a claim that every
historical route is active. Retain the existing Goal and its frozen evidence boundaries.
