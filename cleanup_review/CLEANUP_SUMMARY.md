# Repository cleanup checkpoint

2026-10-20; branch `research/p1-data-semantics-20260901`; starting HEAD `cb2a526`.
Scope: whole-tree structural/reference review, proven consolidation, minimal verification.
No research continuation, training, experimental rerun, preprocessing, download or hardware work.

## Actual cleanup

- MERGE six BattLeDIM `_strict_json` bodies into `provenance.strict_json_object`, imported
  under the original alias. Runners: continuous false-alarm root cause, multimodal sufficiency,
  persistent selector/detector, reporter dropout, online calibration and robust quantile.
  Production code: **−76 lines / −2,679 B**. No dependency/task/config/metric change.
- Preserve byte decoding, nested duplicate rejection, NaN/Infinity token rejection, object checks,
  labels and exception messages, including legacy exponent-overflow behavior.
- Add two parameterized tests (six real imports + eleven parser cases) to the existing suite.
  Restore import-time thread variables and Python paths after each case.
- No further safe whole-file/cache deletion was established. Earlier Daphnet/writer/CSV/header
  cleanup (`b7d5a64`, `a9e799c`) is already landed and is **not counted again**.
- Update this summary only: no new archive, ledger, review ZIP or governance files.

## Whole-tree review

Enumerated every regular file/directory outside `.git`, without following 15 symlinks.
Parsed tracked Python ASTs, checked nonempty tracked files for byte-identical copies, and traced
imports, CLI/test/config and evidence references before reading relevant fragments.
This is structural coverage plus targeted semantic review, not line-by-line rereading or
independent experimental reproduction.

| Measure | Before | After |
|---|---:|---:|
| Regular files / directories including root | 29,006 / 2,461 | unchanged |
| Files / directories excluding `.venv` | 2,728 / 481 | unchanged |
| Regular-file bytes excluding `.venv`, decimal GB | 3.099 | 3.099 |
| Installed `.venv` files / bytes | 26,278 / 5,113,860,107 | unchanged |
| Default guide + research-state lines | 71 + 231 = 302 | unchanged |
| Non-environment cache/bytecode files | 0 | 0 |

Coverage/decisions (regular files): `src` 587, `scripts` 284, `tests` 438, `configs` 291,
`firmware` 67, `docs` 7, `outputs` 553, `runs` 118, `artifacts` 21, `data` 5,
`.researchops` 322; remaining root/infrastructure/dashboard/cleanup files 35.
Retain referenced implementations, CLIs, distinct regression coverage, evaluation boundaries,
hardware sources, rights and current docs. No nonempty byte-identical tracked files were found.
Smoke-named configs have formal CLI/export/int8 consumers. Hardware `_safe_json` readers have
different file/hash/error/top-level semantics and were deliberately not merged.

## Evidence and protected work

- **509 records / 932 artifact references / 928 unique artifacts / 2,920,948,739 B**.
  Paths/sizes, 432 raw-result bindings and seven related-artifact bindings resolve.
  This is not a fresh content-hash pass over all 2.92 GB.
- All **1,019** files in the five evidence stores retain their size/mtime. Index, state, source
  register and guide retain their bytes. Negative/failed evidence is not disposable.
- Unindexed outputs: 86 historical P1 support/recovery files (**965,985 B**) plus three current
  Speech Commands access-failure files (**10,342 B**). Preserve them and all historical ZIPs.
- Protected and excluded from commit: modified `Makefile`, four untracked weekly repair/
  validator scripts/tests. All five retain their bytes.
- Existing review queue remains three groups: weekly repair work, P1 support, repaired ZIP pair.
  One worktree, no stash, two meaningful branches; no disposable temporary branch established.
  ResearchOps, hooks, Skills, Goal, remote branches/history and hardware authorization unchanged.

## Verification

- RED: delegation check failed before extraction. Final: **263 passed, four large integrity
  checks deselected, 4.29 s**. Suites: provenance; BattLeDIM continuous-false-alarm, multimodal,
  persistent-selector/detector, reporter-dropout, online-calibration, robust-quantile;
  repository hygiene, data types and bounded experiment-index checks.
  Run with `pytest -q -p no:cacheprovider` and filter
  `-k 'not single_compact_hash_bound_ledger and not paid_rendezvous and not ack_leased_clearing and not shared_ACK_promise'`.
- **96** old/new parser differential cases agree on values and exceptions. Six source-free CLI
  dry-runs pass; non-parser runner ASTs match HEAD. Independent review's test-isolation issue fixed.
- **1,299 tracked + four protected untracked Python files compile** without bytecode;
  **292 YAML/YML + two JSON + five TOML** parse. `git diff --check` passes.
- Test layers (modules/functions, not expanded cases): unit **342/2,435**, integration **42/252**,
  hardware-host **39/226**, integrity **3/28**, long-run **9/91**; total **435/3,032**.
  Every test module has exactly one Makefile layer; no unique regression removed.
- Serial checks, one numeric thread, nice19/idle I/O, ≤25 s / 1 GiB per stage. No full training,
  confirmatory or physical suite. This is a small maintenance reduction, not a disk-space win.

The tree is simpler with relevant checks passing; this checkpoint is not scientific completion.
