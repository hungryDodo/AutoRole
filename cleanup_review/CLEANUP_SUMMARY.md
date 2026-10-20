# Repository cleanup checkpoint

Updated: 2026-10-20. Branch: `research/p1-data-semantics-20260901`.
Scope: owner-requested whole-tree simplification; starting HEAD `551a32c`.
No research, training, preprocessing, download or hardware experiment ran. The research Goal,
active state, source register, experiment index and Agent/ResearchOps infrastructure are unchanged.

## Coverage and actual changes

Enumerated every regular file/directory outside `.git`, including environment metadata, without
following symlinks. Reviewed code AST duplication, imports/CLI/Makefile/test references, config
syntax, all seven docs, historical-summary references and all indexed evidence paths. Two bounded
read-only agents checked code and evidence/document retention separately. This is whole-tree
structural coverage with targeted semantic inspection, not manual rereading of every source line
or every value in the 2.91 GB evidence store.

| Decision | Action in this checkpoint |
|---|---|
| MERGE / DELETE | Remove nine identical `_exclusive_json` bodies from BattLeDIM/Exathlon runners; reuse existing `autorole.utils.provenance.write_exclusive_json_preserialized` |
| Compatibility | Preserve serialized bytes, pre-serialization before directory creation, mode 0600, O_EXCL/O_CLOEXEC/O_NOFOLLOW, no fsync, existing-file/symlink rejection and partial-write cleanup |
| KEEP | Their nine CLI entrypoints, configs, evaluators, launch/compute guards and unique regression tests; these are historical reproduction tools, not disposable smoke scripts |
| KEEP | Other superficially similar helpers with different flags, exception contracts or early no-package bootstrap behavior; no forced merge across those differences |
| MERGE | Update this existing summary in place; do not add an archive, report tree, dependency or second evidence index |
| KEEP | All indexed positive, negative, failed and source-access evidence, firmware, measured hardware bundles, source/rights records, licenses and unique regressions |
| KEEP / REVIEW | Existing three specific groups in `HUMAN_REVIEW_QUEUE.csv`; preserve in place, not in a new archive |

Actual production reduction: **108 lines / 4,113 bytes across nine files**, plus nine regression
cases in the existing provenance test. No complete source/test/config/result file was deleted.
There were no non-environment cache/build directories to remove; do not claim disk recovery that
did not occur. Previous consolidations (`64e5f94`, `96c35c2`, `71cef8c`) remain in Git history and
are not counted again here.

## Whole-tree inventory and retention

| Area | Regular files | Bytes at inventory | Decision |
|---|---:|---:|---|
| `src/` | 586 | 7,674,598 | Keep current/shared scientific implementations |
| `scripts/` | 284 | 2,262,462 | Consolidate nine writer copies; preserve two untracked human files |
| `tests/` | 438 | 3,170,104 | Keep distinct regressions; includes 435 test modules and suite docs |
| `configs/` | 291 | 1,218,687 | Keep unique evaluation/source/runtime boundaries; no exact duplicates |
| `firmware/` | 67 | 442,055 | Keep CMake/test-connected sources and generated source headers |
| `docs/` | 7 | 95,407 | Keep distinct current operational documentation |
| `outputs/` | 493 | 2,721,177,662 | 405 indexed; 88 historical support/recovery files preserved |
| `runs/` | 118 | 44,268,951 | Referenced historical results, not disposable build output |
| `artifacts/` | 21 | 206,896 | All indexed measured/support artifacts |
| `data/` | 5 | 1,019,179 | Referenced source/materialization evidence |
| `.researchops/` | 322 | 142,795,466 | Referenced legacy evidence plus two small runtime/log files |
| `.venv/` | 29,065 | 5,182,727,269 | Environment metadata only; no environment changes |

Whole tree before this checkpoint: **31,732 regular files / 2,884 directories / 8,269,091,151 B**
excluding `.git`; excluding `.venv`: **2,667 files / 479 directories / 3,086,363,882 B**.
File/directory counts remain unchanged. Size reduction is source simplification, not major disk
recovery. The guide plus active state remain **71 + 217 = 288 lines**.

All **501 index records / 873 references / 869 unique artifacts / 2,908,498,264 indexed bytes**
remain. Every artifact resolves to a safe path with the indexed size; shared paths have consistent
identities. The five stores contain 959 files: 869 indexed, 88 P1 support/recovery files (968,937 B)
and two runtime/log files (953 B). Unindexed does not mean useless: the P1 group includes profiles,
split/channel maps and original-artifact recovery inputs. Failed transfers and negative results
explain scientific decisions and are not deletion candidates.

Three human-review groups remain unchanged: four pre-existing weekly-package source/test files;
the 88 P1 support files; two repaired weekly ZIP deliveries with unresolved external identity use.
The original ZIP is also retained. One worktree, no stash, no proven disposable temporary branch;
`main` is retained. No remote branch or history was altered.

## Fresh verification and limitations

- Observed RED: new shared-writer consumer case failed before the consolidation; GREEN below.
- **147 tests passed in 0.92 s**: provenance and repository hygiene, including all nine new cases.
- **74 tests passed in 17.21 s**: all nine affected BattLeDIM/Exathlon test modules. Their nine
  source-free, non-writing CLI dry-run checks also passed separately in 2.27 s.
- All nine whole-module AST comparisons differ only by replacing the writer with its shared
  import. **45 historical/shared differential cases agree**: Unicode/nested JSON, NaN, invalid
  objects, existing files and dangling symlinks; bytes, exceptions, permissions and parent effects.
- **1,298 tracked Python files compile**, and **292 YAML/YML, two JSON, five TOML files parse**.
  Four pre-existing untracked Python files remain untouched; the inventory contains 1,302 Python
  files total and 3,012 test-function definitions (not expanded pytest case counts).
- Index bytes are unchanged from the starting commit. All-artifact path/size checks are fresh;
  this is **not** a fresh 2.91 GB rehash or an independent scientific reproduction.
- Checks ran serially at nice19/idle I/O, one numerical thread, at most 25 s / 1 GiB per command.
  No full training, hardware, confirmatory or broad Torch suite ran. Earlier Torch mapping limits
  at this address-space cap remain a limitation, not a passing result or permission to raise it.
- The pre-existing `Makefile` diff and four weekly-package files remain outside this change.

This is a smaller, validated engineering continuation point, not scientific completion and not a
claim that every historical route remains active. No research Goal was paused or replaced.
