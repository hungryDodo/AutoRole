# Repository cleanup checkpoint

2026-10-25; branch `research/p1-data-semantics-20260901`; starting HEAD `9e147e05`.
This is the existing review handoff, not another evidence index. The current pass inventories
the tracked tree, parses tracked source/configuration, reviews active-path duplication and
clarifies navigation. It does not claim every historical line or experiment was reproduced.

## Code organization

| Area | Responsibility and entry |
|---|---|
| `src/autorole/` | Shared data/model/graph/simulator/training/export mechanisms; architecture in `docs/architecture.md` |
| `scripts/data/`, task-specific `src/autorole/train/` | Current and retained research instruments; presence does not imply an active route |
| `configs/` | Runtime/source/task definitions; active LOCATA contract in `configs/tasks/locata_native_activity.yaml` |
| `firmware/nrf52840/`, `scripts/hardware/` | Shared int8 deployment and host tools; physical work needs its own hardware envelope |
| `tests/`, `Makefile` | Deterministic suite ownership and entrypoints described by `tests/SUITES.md` |
| `dashboard/`, `scripts/evidence/` | Derived review views, validation and packaging; the dashboard currently lags the index |
| Five ignored raw stores | Retained evidence, not disposable build output; lookup and rights in `docs/evidence.md` and `docs/datasets.md` |

README and architecture now distinguish reusable mechanisms from retained task runners and
connect the active state, LOCATA config, convergence runner's head selection, separate fit/evaluate
stages, source boundaries, tests and the single `EXPERIMENT_INDEX.jsonl`.

The earlier verified helper consolidation remains in commit `3e3b87fd`: six duplicate bodies,
net 58 production lines removed with existing regression coverage retained. Its historical
before/after inventory is available in Git. The present 596-file LOCATA/core AST scan found no
duplicate whole files and no justified active-path extraction. Repeated tiny adapter helpers
alone do not justify changing historical import/provenance boundaries. No whole file was deleted.

## Retention and validation

- All 1,315 tracked Python files and all tracked YAML/TOML files parse. README/architecture
  relative links and `git diff --check` pass. These checks do not establish scientific efficacy.
- Before evaluation, 264 activity-pilot, repository-hygiene and provenance checks passed in
  11.25s. Four current/historical independent artifact replay tests passed in 3.70s afterward.
- The single index has 559 rows and 2,472 unique artifacts totaling 3,092,100,289 bytes.
  Fresh path/size/SHA/raw-result binding checks, plus production validation of the three new
  rows and 11 new artifacts, passed in 4.594s. All prior 556 index lines are byte-preserved.
  This is not a full historical-config validator run or optimizer reproduction.
- The pre-existing Makefile change and four weekly-package scripts/tests remain in place and
  outside this checkpoint's commit. Their pending ownership is recorded in
  `HUMAN_REVIEW_QUEUE.csv`. Hardware records, licenses, historical ZIPs, support material and
  negative results remain intact.

## Research handoff

Recovered the prior AutoRole session and found two completed, unregistered nonlinear fits.
Their frozen candidates were evaluated without repeating training. One initial mean evaluation
stopped at the memory-pressure gate before loading inputs; its report is retained, and recovery
uses a distinct report path. Both candidates remain nonstationary at the frozen iteration cap.
Independent replay covers 5,944 subset rows, saved objectives/gradients, choices and costs.

Current interpretation and exact source fields live in `ACTIVE_RESEARCH_STATE.yaml`; results,
commands and hashes live in the single index. The next bounded question is R1-only contiguous
block selector sensitivity, with no refit or R2 retuning. The full research objective stays ACTIVE;
R3 and physical-device boundaries remain closed.
