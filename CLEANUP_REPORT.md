# Repository cleanup handoff

Date: 2026-08-31

Baseline: `56b3102743c3e180e5ec5cba05bd34f30957ea9d`

State: paused for internal review; no scientific run, training, fresh evaluation, firmware flash or
hardware measurement was performed during cleanup.

## Result

| Measure | Before cleanup | Final handoff |
|---|---:|---:|
| Repository size (`du -sh`) | about 6.7 GiB | 753 MiB |
| Ignored files | 48,706 | 768 |
| Tracked files after commit | 1,103 | 959 |
| Mandatory startup text | 512 lines | 167 lines |
| Registered worktrees | 8 including main | main only |
| Evidence rows | 197 | 207 |
| Unique indexed artifacts | 680 | 606 |

The retained review archive is `AutoRole_internal_review_latest_20260831.zip` (`84,245,537`
bytes, SHA-256 `70310bd812dce6492bdb03b3f91d8fc9c29a98a14385e756c07c0463ce9c4fc3`). It is the
only ZIP at the repository root and passes `unzip -t`.

## Preserved review surface

- Shared simulator, `PhysicalWorld`, causal episode, routed transport, task/fault/resource tapes,
  data adapters, integer export/runtime, nRF52840 firmware and host hardware utilities.
- `EXPERIMENT_INDEX.jsonl` as the single active evidence ledger: 207 unique rows, 162 unique
  contract IDs, 606 unique artifacts and `216,899,668` verified bytes with references.
- Every config and artifact referenced by the index, including positive and negative outcomes.
- Third-party raw data (`199,538,297` bytes), the five indexed processed results (`1,019,179`
  bytes), hardware records and power captures.
- The latest internal-review ZIP, weekly progress handoff and two human-authored recovery tags:
  `autorole-p0-artifact-closure-20260823` and `autorole-p1-s8-headroom-audit-20260823`.

Ten source/route audits that existed as useful outputs but were absent from the old index were
added as closed evidence before unindexed outputs were removed. They cover FIT IoT-Lab, RL-ASL,
robot-swarm specialization/message-action work, WISHFUL/SODA, LoRa adaptation, UTIAS replay,
Tour Perret and Route-A supersession.

## Deleted or consolidated

- Removed seven detached worktrees after checking unique commits and recovery refs. A separate
  exact-prefix cleanup removed 128 stale `/var/tmp/autorole-*` directories: 120,095 files and
  `11,941,579,782` bytes outside the repository.
- Deleted 146 tracked obsolete files and 33,248 hand-written/history lines: 55 closed
  experiment-only modules, 20 one-shot runners, 40 dedicated one-shot tests, seven duplicate
  governance/planning documents, two unindexed OPPORTUNITY intermediates and 19 byte-identical
  archived config copies. Three non-build placeholder PDFs were also removed. The active config
  paths are now the indexed canonical copies.
- Consolidated root governance into the six mandatory startup files. `OPERATING_RULES.md`,
  `STATUS.md`, `NEXT.md` and four superseded planning reports were retired; Git and the review
  archive remain their recovery path.
- Removed 8,282 unbound `.researchops` files (`419,661,646` bytes), 2,582 unbound `runs/` files
  (`255,757,622` bytes), and 165 unbound processed-data files (`328,724,835` bytes). Indexed paths
  were checked after each pass; five accidentally encountered read-only indexed files were
  restored byte-for-byte from the review ZIP before cleanup continued.
- Consolidated 84 byte-identical primary/replay artifacts (`35,331,019` bytes). One canonical
  result remains for each digest; the independent-replay completion status and exact matching hash
  remain in the corresponding terminal audit/index row.
- Removed derived firmware exports, superseded review-guidance copies, build products, Python and
  pytest caches, and the reproducible `.venv` (`5,104,826,032` bytes). Recreate dependencies with
  `uv sync --frozen`.

Retained bulk areas are now bounded: `.researchops` `142,794,513` bytes, `runs` `44,268,951`,
`outputs` `17,052,986`, `data` `200,557,476`, and `artifacts` `190,418,919`.

## Test and integrity validation

Validation ran in one-thread host mode before deleting `.venv`:

| Check | Result |
|---|---:|
| Unit layer | 123 passed |
| Shared integration layer | 66 passed |
| Confirmatory/index layer | 28 passed |
| Hardware-host layer (no device action) | 77 passed |
| Full historical regression | 1,590 passed, 2 skipped |
| Experiment index | 207 rows and all referenced hashes valid |
| Python compile | passed |
| `git diff --check` | passed |
| Review ZIP integrity | passed |

The test layout and proof boundary are documented in `tests/SUITES.md`; `make check` runs the
unit, integration and confirmatory layers, while `make test-hardware` is explicit and host-only.

## Bounded manual review

- `data/raw` remains `199,538,297` bytes across four third-party source packages. Keep or remove
  each package only after checking its license, provenance and likely next task; cleanup did not
  silently discard source data.
- `artifacts/power` remains `189,977,406` bytes across 63 files. Twenty compact exploratory files
  are indexed; the remaining captures include three `61,400,192`-byte PPK2 raw traces. They are
  retained because physical measurements are expensive to reproduce, but an owner should decide
  whether to index or retire the raw traces.
- `artifacts/hardware` contains 11 small files (`428,566` bytes) that are not currently indexed.
  They were retained as hardware audit material pending an owner decision.
- The two 2026-08-23 recovery tags and the external snapshot
  `/home/dodo/projects/AutoRole_preconvergence_unmerged_20260830.tar.gz` are intentionally outside
  the active startup path. They may be retired after the internal review confirms no further
  recovery need.

No further route is authorized by this cleanup. The repository should remain paused until the
owner supplies the next objective.
