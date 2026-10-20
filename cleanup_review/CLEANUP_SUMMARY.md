# Repository cleanup checkpoint

2026-10-20; branch `research/p1-data-semantics-20260901`; starting HEAD `b0544c0`.
Maintenance only: no training, evaluation, preprocessing, download or hardware experiment.
The pre-existing Goal/state, Makefile, weekly repair work, index, source register and infrastructure
were preserved. This replaces the earlier summary; earlier actions remain in Git, not a new archive.

## Actual cleanup

- MERGE/DELETE: replace 13 identical Daphnet `_exclusive_json` bodies with the existing
  `provenance.write_exclusive_json_preserialized`; remove eight unused `os` and 13 unused
  `subprocess` imports. Production change: **177 lines / 6,060 B removed**, no new dependency.
- Preserve JSON bytes, pre-serialization, private permissions, exclusive/no-follow creation and
  failure cleanup. Other non-import algorithm AST is unchanged. Python's old descriptors already
  were noninheritable; the shared helper's explicit `O_CLOEXEC` agrees in actual execution.
- DELETE: two unindexed duplicate CSV aliases, **2,952 B**, under these historical bundle roots:
  `outputs/p1_data_semantics/p1_data_semantics_20260901T1220Z/` and
  `outputs/p1_data_semantics/p1_data_semantics_reproduction_20260901T0500Z/`.
  Each removed `negative_controls/results.csv` exactly matched its own retained
  `headroom/negative_controls.csv` (1,476 B, matching the indexed original SHA).
  The runner explicitly created these with `shutil.copy2`; current references and all three weekly
  artifact manifests do not require the aliases. Restore an alias by copying from that bundle's
  retained `headroom/negative_controls.csv`; no experiment is necessary. No unique result was lost.
- MERGE: update this summary and the existing review queue in place. No new report/index/archive.
  No complete source/test file was deleted. No cache/build tree remained to delete this time;
  previous bytecode cleanup is not counted again.

## Whole-tree coverage and inventory

Enumerated all regular files/directories outside `.git`, without following symlinks. Checked source
AST duplicates, imports/CLI/test references, configs, docs and evidence bindings; two read-only
workers and one bounded writer had separate scopes. This is complete structural coverage plus
targeted semantic review, not a claim to reread every source line or raw measurement.
External Skill targets, active dependencies and user/system files were not cleaned.

| Measure | Before | After |
|---|---:|---:|
| Regular files | 28,981 | 28,979 |
| Directories, including root | 2,459 | 2,459 |
| Regular-file bytes, not allocated blocks | 8,205,140,785 | 8,205,137,706 |
| Files excluding `.venv` | 2,703 | 2,701 |
| `.venv` files / bytes | 26,278 / 5,113,860,107 | unchanged |
| Default guide + active-state lines | 71 + 225 | unchanged |

| Area | Files after | Decision |
|---|---:|---|
| `src/` | 587 | KEEP scientific implementations |
| `scripts/` | 284 | MERGE 13 writers; preserve untracked work |
| `tests/` | 438 | KEEP unique regressions, fixtures and suite docs |
| `configs/` | 291 | KEEP distinct boundaries; no byte-identical copies |
| `firmware/` | 67 | KEEP source, generated headers and hardware context |
| `docs/` | 7 | KEEP distinct architecture/source/safety/integration docs |
| `outputs/` | 526 | DELETE only two proven CSV aliases |
| `runs/` / `artifacts/` / `data/` | 118 / 21 / 5 | KEEP; all indexed |
| `.researchops/` | 322 | KEEP 320 indexed + two runtime/log files |
| Root / `.agents` / `.codex` / dashboard / cleanup | 35 | KEEP entrypoints, six historical ZIPs, derived UI and handoff |

Evidence: **505 records / 902 references / 898 unique artifacts / 2,912,657,844 B**, unchanged.
All indexed files exist at declared sizes; raw-result and related-artifact bindings resolve.
The five stores have 992 files: 898 indexed, 86 P1 support/recovery files (965,985 B), two runtime/log
files (953 B), six recent geometry/reference files (695,353 B). The latter six belong to interrupted
research and are preserved, not silently indexed here. Negatives, failed access and separate
reproduction bundles remain evidence; duplication of bytes alone does not erase their provenance.

Test layers (modules / function definitions): unit **342 / 2,430**, integration **42 / 252**,
hardware-host **39 / 226**, integrity **3 / 24**, long-run **9 / 91**; total **435 / 3,023**,
not expanded parameterized counts. Two modules are pre-existing untracked work. Every module has
one Makefile layer. No unique regression was deleted for age or association with a closed route.

## Verification and remaining boundaries

- New delegation coverage failed before the change. Final combined check: **198 passed,
  four large checks deselected, 3.94 s** across provenance, repository hygiene, core data types,
  index regressions and seven source-free Daphnet CLI dry-runs. No reserved subject was opened.
- The initial 13-module CLI selection hit `MemoryError` during collection at 1 GiB. A direct
  prefix-teacher CLI check confirmed `libtorch_python.so: failed to map segment`.
  Six Torch-dependent CLIs remain unexecuted. The cap was not raised and nothing was stubbed.
  Actual shared-writer tests and all 13 delegation checks passed; this is not a Torch-suite PASS.
- **1,299 tracked + four untracked Python files compile**, **292 YAML/YML + two JSON + five TOML**
  parse. No bytecode output. Indexed path/size checks are fresh, not a new 2.91 GB hash pass or
  scientific reproduction. Protected state/index/config, Makefile and weekly bytes are unchanged.
- Checks were serial, one numeric thread, nice19/idle I/O, at most 25 s / 1 GiB per command.
- Existing review queue: three groups (weekly repair files, 86 P1 support files, repaired ZIP pair).
  Keep them in place; do not treat unknown ownership or archive identities as permission to delete.
- One worktree, no stash, no proven disposable temporary branch; retain `main` and the research
  branch. No remote branch/history, physical hardware or ResearchOps behavior was changed.

This is a smaller validated engineering starting point, not research completion or a new Goal.
