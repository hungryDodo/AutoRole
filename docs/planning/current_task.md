# Current Task

## Focus

Main-branch integration and end-to-end nRF52840 closure: establish a reproducible `uv`
baseline, safely integrate useful RA work, repair the integer inference contract, and run
the smallest repeatable one-board then five-board topology/fault smoke loop.

## Status

In progress as of 2026-07-30. Environment/RA/numeric-contract/continuous-role/CTDE work is
integrated. The real board loop is working on all three probes that currently enumerate; the
next active focus is compile-and-run capacity boundary search and final regression. A true
five-board run remains pending because two expected boards are not visible to USB.

## Scope

- Create and lock the project-local `uv` environment; retain CPU operation when CUDA is absent.
- Discover and classify RA branch changes through a backup and temporary integration branch.
- Establish Python integer reference/C++ golden parity and traceable continuous-role interfaces.
- Audit firmware memory and create repeatable board discovery/build/flash/log/topology tools.
- Add the smallest useful simulation, CTDE, architecture-registry, and capacity-search seams.
- Record real tests, hardware evidence, deferred options, and unresolved blockers.

## Result

Partial closure with hardware evidence: three nRF52840 targets build, recover, flash, verify,
boot, execute the integer model and exchange messages through host-selected graphs. Line,
star, ring, mesh, seeded random-connected, total loss, 100 ms delay, disconnect and recovery
scenarios passed on those three boards. This is smoke evidence only; five-board, energy and
research-quality performance claims remain pending.

## Guardrails

- Do not merge the RA branch wholesale or restore archived ESP32 code.
- Do not claim hardware, energy, or model-quality results without captured measurements.
- Do not let direct-radio bring-up block the USB/serial relay closure.
- Keep each implementation group independently testable and commit only verified groups.
