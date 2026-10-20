# Repository cleanup checkpoint

Updated: 2026-10-20. Branch: `research/p1-data-semantics-20260901`; starting HEAD `f013a72`.
Scope: whole-tree simplification before further research. No training, evaluation, preprocessing,
download or hardware experiment ran. Goal, active-state bytes, index, source register, raw results
and Agent/ResearchOps infrastructure were not changed by this cleanup.

## Coverage and actual actions

Enumerated all regular files/directories outside `.git`, including environment metadata, without
following symlinks. Checked source AST duplication, imports/CLI/test references, config syntax,
current documentation and indexed evidence paths. Two bounded read-only workers checked code and
evidence retention. This is whole-tree structural coverage plus targeted semantic inspection,
not a claim to have manually reread every source line or every raw measurement.

| Decision | Action in this checkpoint |
|---|---|
| DELETE | 2,787 generated `.venv/**/__pycache__/*.pyc` files, each with matching Python magic and existing nonsymlink source; then 425 empty cache directories |
| MERGE / DELETE | Replace two duplicate streaming SHA-256 bodies in `run_battledim_ordered_graph.py` and `run_battledim_reporting_opportunity.py` with the existing `provenance.sha256_path` |
| Compatibility | Preserve lazy package loading, CLI/launch timing, 1 MiB streaming, returned digest and file errors; no new dependency or experimental behavior |
| MERGE | Replace this stale checkpoint summary in place; previous cleanup changes remain in Git, not a new archive |
| KEEP | Distinct regressions, reproduction CLIs, configurations, source/rights records, firmware, licenses and indexed positive/negative/failed evidence |
| KEEP / REVIEW | Existing three specific groups in `HUMAN_REVIEW_QUEUE.csv`, unchanged and retained in place |

Deleted generated-file bytes: **68,867,162 B (65.68 MiB)**; regeneration uses the installed sources.
The final 2,080-byte pytest-rewritten cache needed its alternate filename convention checked;
it also had a matching source and was removed. No dependency/source/result file was removed.
The two production files shrink by **6 lines / 252 B**; the existing provenance test gains one
parameterized regression function (two cases, 17 lines). No unique smoke/regression was deleted.
Similar helpers with different flags, status formats or bootstrap semantics were deliberately
not forced into a common abstraction. No non-environment cache/build tree needed deletion.
Earlier consolidations, including `ad14595` and `71cef8c`, are not counted again.

## Whole-tree inventory

Counts are regular-file bytes, not allocated disk blocks; `.git` and external symlink targets
are excluded. Final totals include this summary update.

| Measure | Before | After |
|---|---:|---:|
| Regular files | 31,758 | 28,971 |
| Directories, including root | 2,884 | 2,459 |
| Regular-file bytes | 8,271,142,080 | 8,202,275,659 |
| Files excluding `.venv` | 2,693 | 2,693 |
| `.venv` files / bytes | 29,065 / 5,182,727,269 | 26,278 / 5,113,860,107 |
| Default guide + active-state lines | 71 + 222 | 71 + 222 |

| Area | Files | Retention / action |
|---|---:|---|
| `src/` | 586 | Shared/current scientific implementations; unchanged |
| `scripts/` | 284 | Two duplicate hash bodies consolidated; pre-existing untracked files preserved |
| `tests/` | 438 | Unique regressions, fixtures and suite documentation preserved |
| `configs/` | 291 | Distinct task/source/runtime boundaries; no byte-identical YAML copies |
| `firmware/` | 67 | Sources, generated source headers and hardware build contracts preserved |
| `docs/` | 7 | Distinct operational/source/safety documents preserved |
| `outputs/` | 519 | 431 indexed files; 88 historical P1 support files preserved |
| `runs/` | 118 | All directly indexed |
| `artifacts/` | 21 | All directly indexed hardware/measurement/support records |
| `data/` | 5 | All directly indexed |
| `.researchops/` | 322 | 320 indexed; two small runtime/log files retained |
| Root / `.agents` / `.codex` / dashboard / cleanup | 35 | Current entrypoints, six historical ZIPs, local derived UI and small handoff |

Evidence remains **503 records / 899 references / 895 unique artifacts / 2,910,511,471 B**.
All paths exist, have their indexed sizes and consistent identities. The five stores contain
985 files: 895 indexed, 88 P1 support/recovery files (968,937 B), two runtime/log files (953 B).
Failed native downloads and decisive negative results explain decisions; they are not garbage.

Tests remain explicitly layered in the existing Makefile (files / test-function definitions):
unit **342 / 2,425**; integration **42 / 252**; hardware-host **39 / 226**;
integrity/confirmatory **3 / 22**; long-run **9 / 91**. Total: **435 test modules / 3,016
definitions**, not expanded parameterized case counts. Two modules are pre-existing untracked work.

## Fresh validation and remaining boundaries

- New delegation test first failed for both consumers; after consolidation **164 passed in
  2.17 s** across provenance, repository hygiene and both affected BattLeDIM suites, including
  source-free/non-writing CLI checks. **26 passed, four deliberately large store checks deselected
  in 0.80 s** across index regressions and core data-type tests.
- **1,298 tracked + four pre-existing untracked Python files compile** without bytecode output;
  **292 YAML/YML, two JSON and five TOML files parse**. No training/model/hardware suite ran.
- All-artifact path/size and reference checks are fresh. Index bytes are unchanged. This is not
  a fresh 2.91 GB hash pass or scientific reproduction. No replacement ledger was created.
- An initial inventory attempt included a large raw JSON in line counting and hit the existing
  1 GiB cap. The corrected scan uses metadata only for raw stores and streams source line counts;
  it completed without raising resource limits. Checks ran serially at nice19/idle I/O, one thread,
  at most 25 s / 1 GiB per command. Full Torch suites were not claimed to pass under that cap.
- Preserve the pre-existing `ACTIVE_RESEARCH_STATE.yaml` and `Makefile` diffs and four weekly
  packaging files byte-for-byte. Three review groups remain: those files, 88 P1 support files,
  and two repaired weekly ZIPs. The ZIPs have equal sizes but `cmp` confirms different bytes;
  external delivered identities are unresolved, so both and the original remain.
- One worktree, no stash and no proven disposable temporary branch. Keep `main`; no branch,
  worktree, remote history or hardware envelope was removed or changed.

This is a validated, slightly smaller continuation point, not scientific completion. Further
route pruning must distinguish inactive reproduction assets from redundant disposable outputs;
no available evidence justified deleting an indexed result or unique regression merely for age.
