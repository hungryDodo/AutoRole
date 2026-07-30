# Current Task

## Focus

Main-branch integration and end-to-end nRF52840 closure: establish a reproducible `uv`
baseline, safely integrate useful RA work, repair the integer inference contract, and run
the smallest repeatable one-board then five-board topology/fault smoke loop.

## Status

In progress as of 2026-07-30. The first action is evidence collection: preserve the existing
worktree, discover branches/toolchains/boards, and run deterministic baseline checks before
changing implementation behavior.

## Scope

- Create and lock the project-local `uv` environment; retain CPU operation when CUDA is absent.
- Discover and classify RA branch changes through a backup and temporary integration branch.
- Establish Python integer reference/C++ golden parity and traceable continuous-role interfaces.
- Audit firmware memory and create repeatable board discovery/build/flash/log/topology tools.
- Add the smallest useful simulation, CTDE, architecture-registry, and capacity-search seams.
- Record real tests, hardware evidence, deferred options, and unresolved blockers.

## Result

Pending. Existing preliminary official-pipeline results remain exploratory and are not paper
eligible.

## Guardrails

- Do not merge the RA branch wholesale or restore archived ESP32 code.
- Do not claim hardware, energy, or model-quality results without captured measurements.
- Do not let direct-radio bring-up block the USB/serial relay closure.
- Keep each implementation group independently testable and commit only verified groups.
