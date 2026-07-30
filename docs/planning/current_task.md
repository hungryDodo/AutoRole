# Current Task

The active focus includes repository hygiene and a hand-written code-size guard: remove
recoverable backup/bundle/cache/build clutter, keep only referenced evidence, and enforce review
before any code file exceeds 600 lines.

## Focus

Main-branch hardware identification and quantized deployment closure: make every enumerated
board physically visible, connect host AMP/QAT to the firmware numeric contract, and search
compute/scratch/Flash trade-offs with real-board evidence.

## Status

Three visible probes are mapped to physical USB ports and run slow, serial-verifiable identity pulses.
After swapping only the boards, the same three probe serials followed the known-good boards onto
new ports; no fourth or fifth serial appeared. The two missing boards therefore fail on previously
validated data paths and also fail when connected directly to the computer, isolating the fault to
their board-side J-Link/interface USB path.
QAT Q7, optional CUDA AMP, CMSIS-NN accumulation, bounded output tiling, and resource-aware
architecture filters are implemented and tested. A true five-board run remains pending because
two powered boards do not enumerate a J-Link USB device even after one was moved away from the
hub; energy, real-dataset quality, and direct-radio results remain explicitly unclaimed.

## Scope

- Create and lock the project-local `uv` environment; retain CPU operation when CUDA is absent.
- Keep only `main` after the completed @yuanhao-bai integration; rely on ordinary commit history.
- Establish Python integer reference/C++ golden parity and traceable continuous-role interfaces.
- Audit firmware memory and create repeatable board discovery/build/flash/log/topology tools.
- Add the smallest useful simulation, CTDE, architecture-registry, and capacity-search seams.
- Record real tests, hardware evidence, deferred options, and unresolved blockers.

## Result

Runnable closure with scoped hardware evidence: three nRF52840 targets build, recover, flash, verify,
boot, execute the integer model and exchange messages through host-selected graphs. In the current
post-swap layout, direct path `1-1` node 0 uses slow code `12`; direct path `1-3` node 1 uses `13`;
hub path `1-6.2` node 2 uses `14`. Each is cross-checked against a targeted probe serial and AR1
telemetry. Line,
star, ring, mesh, seeded random-connected, total loss, 100 ms delay, disconnect and recovery
scenarios passed on those three boards. Multi-axis storage search improved the observed maximum
to `h384,se256,me96,m9`: 1,021,021 parameter/bias bytes, 99.992% Flash, and verified repeated
inference mostly at 144.9–146.4 ms; adjacent `m=10` overflows by 404 B. It is a storage boundary, not a
selected design. Width-128 CMSIS tile 64 is bit-exact, measures 12.41 ms, and bounds accumulator
scratch to 256 B; full-output is 12.17 ms with 1,024 B scratch. Seeded synthetic QAT recovered the
observed float accuracy but only 33.4% of the loss gap. Five-board, energy and research-quality
performance claims remain pending.

## Guardrails

- Do not reapply superseded @yuanhao-bai test code over the validated runtime or restore archived ESP32 code.
- Do not claim hardware, energy, or model-quality results without captured measurements.
- Do not let direct-radio bring-up block the USB/serial relay closure.
- Keep each implementation group independently testable and commit only verified groups.
