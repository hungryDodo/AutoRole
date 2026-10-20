# Repository cleanup checkpoint

2026-10-20; branch `research/p1-data-semantics-20260901`; starting HEAD `bf72631`.
Maintenance first: no training, evaluation, preprocessing, download or hardware experiment.
Preserved the pre-existing dirty research state, Makefile, weekly repair work, evidence index,
source register and infrastructure. Earlier cleanup remains in Git, not a new archive or ledger.

## Actual cleanup

- MERGE: four identical JSON-writing bodies in `scripts/data/run_mhealth_paid_tiny_union_aco.py`,
  `run_opportunity_sequential_anchor_acquisition.py`, `run_opportunity_dynamic_anchor.py` and
  `run_opportunity_recurrent_acquisition.py` now delegate to the existing
  `provenance.write_exclusive_json_preserialized`. Their `_plain(value)` conversions remain local.
  The runners lose **36 lines / 1,380 B**; no dependency, algorithm or config changes.
- Preserve serialization bytes, validation before parent-directory creation, permissions 0600,
  exclusive/no-follow creation and partial-write cleanup. Independent review found a portability
  regression risk: make the shared helper's `O_CLOEXEC` optional, as Python descriptors are already
  noninheritable. A missing-constant test genuinely failed before this one-line repair.
- DELETE: four redundant `*.headers` files, **382 B**, in
  `outputs/p1r_spatial/dechorate_small_v1/`: `annotations`, `first_sofa`,
  `record_metadata` and `record_hdf5_metadata`. Each byte sequence was verified equal to
  `"\n".join(record["sanitized_headers"]) + "\n"` in its retained same-stem `.attempt.json`.
  Restore from that field if needed; do not repeat the HTTP request. All four request records,
  original bodies, failure/tombstone and their size/SHA bindings remain intact.
- Update this existing summary only. No additional report/index/archive, source/test file deletion,
  cache/build deletion or branch deletion. Earlier bytecode, Daphnet-helper and duplicate-CSV
  cleanup was already committed and is **not counted as fresh work** here.

## Whole-tree coverage and inventory

Enumerated all regular files/directories outside `.git`, without following 15 symlinks. Examined
source AST duplicates, imports/CLI/test references, configs, docs and evidence bindings. Two scouts
and one bounded writer had disjoint scopes; only one local verification job ran at a time.
This is complete structural coverage plus targeted semantic review, **not** a claim to reread every
source line, rehash every large file or independently reproduce all experiments. External Skill
targets, active dependencies, runtime infrastructure and user/system files were not cleaned.

| Measure | Before | After |
|---|---:|---:|
| Regular files | 28,992 | 28,988 |
| Directories, including root | 2,460 | 2,460 |
| Regular-file bytes, not allocated blocks | 8,206,985,025 | 8,206,986,823 |
| Files excluding `.venv` | 2,714 | 2,710 |
| `.venv` files / bytes | 26,278 / 5,113,860,107 | unchanged |
| Default guide + active-state lines | 71 + 227 | unchanged: 298 |

The retained regression tests and updated summary make total bytes slightly larger; this is not
a disk-space win. Production code loses 1,365 B including the compatibility fix; four files go away.

| Area | Files after | Decision |
|---|---:|---|
| `src/` | 587 | KEEP scientific implementations |
| `scripts/` | 284 | MERGE four writers; preserve untracked work |
| `tests/` | 438 | KEEP unique regressions, fixtures and suite docs |
| `configs/` | 291 | KEEP distinct boundaries; no byte-identical copies |
| `firmware/` | 67 | KEEP source, generated headers and hardware context |
| `docs/` | 7 | KEEP distinct architecture/source/safety/integration docs |
| `outputs/` | 535 | DELETE only four redundant header sidecars |
| `runs/` / `artifacts/` / `data/` | 118 / 21 / 5 | KEEP; all indexed |
| `.researchops/` | 322 | KEEP 320 indexed + two runtime/log files |
| Root / `.agents` / `.codex` / dashboard / cleanup | 35 | KEEP entrypoints, six historical ZIPs, derived UI and handoff |

Evidence: **507 records / 909 references / 905 unique artifacts / 2,913,358,045 B**, unchanged.
All indexed files exist at declared sizes; raw-result and related-artifact bindings resolve.
The five stores have 1,001 files: 905 indexed, 86 P1 support/recovery files, two runtime/log files,
eight current dEchorate download bodies/request records. The latter eight belong to interrupted
research and are preserved, not silently indexed here. Negatives, failed access and distinct
reproduction bundles remain evidence; identical bytes alone do not erase separate provenance.

Test layers (modules / function definitions): unit **342 / 2,432**, integration **42 / 252**,
hardware-host **39 / 226**, integrity **3 / 27**, long-run **9 / 91**; total **435 / 3,028**,
not expanded parameterized counts. Two modules are pre-existing untracked work. Every module has
one Makefile layer. No unique regression was deleted for age or association with a closed route.

## Verification and remaining boundaries

- Four new delegation cases failed before consolidation; the missing-constant case also failed
  before its fix. Final combined check: **205 passed, four large checks deselected, 2.38 s**:
  `pytest -q -p no:cacheprovider tests/test_provenance.py tests/test_repository_hygiene.py
  tests/test_data_types.py tests/test_experiment_index.py tests/test_opportunity_sequential_acquisition.py
  -k 'not single_compact_hash_bound_ledger and not paid_rendezvous and not ack_leased_clearing
  and not shared_ACK_promise'`. No reserved subject was opened.
- Sequential runner's source-free CLI dry-run passed. MHEALTH, dynamic-anchor and recurrent
  dry-runs could not map `libtorch_python.so` at 1 GiB; their module tests hit collection
  `MemoryError`. These checks **did not pass**. The cap was not raised and nothing was stubbed.
- **1,299 tracked + four untracked Python files compile**, **292 YAML/YML + two JSON + five TOML**
  parse. Other AST in all four runners matches HEAD. No bytecode output. Fresh path/size/binding
  checks are not a new 2.91 GB hash pass or scientific reproduction. Current download bodies also
  match their request-record SHA/size. Protected state/index/config, Makefile and weekly bytes
  are unchanged; the pre-existing lockfile/Python-version resolution issue was not repaired here.
- Checks were serial, one numeric thread, nice19/idle I/O, at most 25 s / 1 GiB per command.
- Existing review queue: three groups (weekly repair files, 86 P1 support files, repaired ZIP pair).
  Keep them in place; do not treat unknown ownership or archive identities as permission to delete.
- One worktree, no stash, no proven disposable temporary branch; retain `main` and the research
  branch. No remote branch/history, physical hardware or ResearchOps behavior was changed.

This is a slightly smaller, boundedly checked engineering starting point, not research completion.
Most remaining disk use is the installed environment and retained evidence, not disposable cache.
