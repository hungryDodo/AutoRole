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
