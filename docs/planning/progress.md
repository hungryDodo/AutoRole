# Progress Compatibility Log

This concise log exists only for compatibility with the older startup workflow. Durable project
state remains in [`../../STATUS.md`](../../STATUS.md), and retained experiments remain in
`EXPERIMENT_INDEX.jsonl`.

- 2026-08-30: Began the shared-geometry `PhysicalWorld` implementation after completing a
  read-only audit of field, topology and event-network semantics.
- 2026-08-30: Completed the opt-in `shared_world_v1` simulator path. Coordinates and full field
  prefixes are exact through `N=200`; radio edges use the same metre coordinates and survive into
  event-network provenance; all H=0/1/2/3/adaptive routes are checked. Verification: the dedicated
  suite passed 26 tests, `make check` passed 99 tests, and the full suite passed 1572 tests with
  2 skipped.
- 2026-08-30: Closed the milestone without starting a scientific run. Legacy v1 retains its exact
  canonical result digest, the v2 runner refuses dirty retained runs and pre-existing outputs, and
  PPK2/hardware remain unused. Work is paused pending owner direction.
- 2026-08-30: Resumed software work after owner direction. Froze the next implementation boundary:
  paid pre-sense decisions, actual routed payloads, relay/listen gating, delayed ACK visibility,
  persistent resource/fault tapes and task/work scoring shared by two physical-world tasks. No
  experiment, learner or hardware run has started.
- 2026-08-30: Completed the shared causal episode seam. All nodes pass combined resource/battery
  preflight before any current truth is read; policy calls receive only outcome-free receipts;
  evaluator truth remains sealed until episode completion. Relay capacity is admitted as a
  continuous path prefix, unreachable requests settle with zero logical work, and result types
  enforce exact causal-context/resource/logical/physical ledger joins.
- 2026-08-30: Verification passed: focused shared-task suite `75 passed`; compact `make check`
  `174 passed`; full host regression `1647 passed, 2 skipped`; `git diff --check` clean. The only
  first full-suite failure was a 609-line test file, which was split by responsibility before the
  passing rerun. No experiment/index row or hardware evidence was created. Work is paused here.
- 2026-08-30: Resumed at the owner-defined experimental objective. Began two bounded train-only
  causal-global headroom implementations on the shared episode: signed-field reconstruction and
  event-region detection/localization with recovery scoring. Scientific execution remains blocked
  on deterministic tests and independent review; learner, fresh evaluation and hardware remain off.
- 2026-08-30: Froze the signed-field headroom package with a paid-H3 persistent primary, fixed
  node-0 consumer, matched direct/static/periodic controls, and the retained current-local Q7
  delta/age control (`delta=31`, refresh `12`, gap `6`, cap `6`). Its fit-only static selector uses
  five predeclared grids; free causal-global and future-aware views are diagnostics only. Focused
  verification passed `40` tests and the dry-run reported `scientific_run=false` with no writes.
- 2026-08-30: Froze the event-region package with full presence/region/IoU/center/recovery
  denominators and the retained S8-style node-local delayed-ACK posterior plus age-bounded reprobe
  control (`trigger=6`, maximum gap `8`). Message ablation replays the exact paid arm and masks only
  delivered content. Focused verification passed `35` tests and the dry-run reported ready while
  keeping scientific execution, learner, fresh data and hardware false.
- 2026-08-30: Independent first-P0 review returned `GO_FOR_REVIEW` for both packages. Final compact
  verification passed `249` tests; the full host suite passed `1722` with `2` skipped; compile and
  `git diff --check` passed. No actual scientific run, output artifact or index row was created.
  Work is paused at this reviewed pre-execution boundary.
- 2026-08-30: After temporary review authorization, the first signed-field invocation stopped in
  its fit roster before publishing output. Each power-action axis passed its mask, but the combined
  sensing/compute/radio/listen request exceeded the remaining logical battery. The event task was
  not executed; this is an infrastructure failure, not a scientific result.
- 2026-08-30: Closed the combined-action defect in both task packages. Every recomputed arm now
  prices its complete requested `PowerIntent` against its own previous successfully committed
  request and the frozen cost model. An unaffordable request falls back to sleep only when that
  transition is affordable, and intent history advances only after the all-node power commit.
- 2026-08-30: Post-fix verification passed `94` combined focused tests, `make check` passed `268`,
  and the full host suite passed `1741` with `2` skipped. Independent review returned
  `GO_FOR_REVIEW`; both canonical contracts were relocked to
  `pending_independent_review/false`. No retained output, experiment-index row, learner, fresh
  evaluation or hardware action was created. Work is paused.
