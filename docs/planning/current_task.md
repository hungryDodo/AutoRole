# Current Task

## Focus

Main-branch hardware identification and quantized deployment closure: make every enumerated
board physically visible, connect host AMP/QAT to the firmware numeric contract, and search
compute/scratch/Flash trade-offs with real-board evidence.

## Status

Three visible probes are mapped to physical USB ports and run persistent identity LED patterns.
QAT Q7, optional CUDA AMP, CMSIS-NN accumulation, bounded output tiling, and resource-aware
architecture filters are implemented and tested. A true five-board run remains pending because
hub ports 2 and 4 do not enumerate any USB device; energy, task-quality recovery, and direct-radio
results remain explicitly unclaimed.

## Scope

- Create and lock the project-local `uv` environment; retain CPU operation when CUDA is absent.
- Keep only `main` locally after the completed RA classification; rely on ordinary commit history.
- Establish Python integer reference/C++ golden parity and traceable continuous-role interfaces.
- Audit firmware memory and create repeatable board discovery/build/flash/log/topology tools.
- Add the smallest useful simulation, CTDE, architecture-registry, and capacity-search seams.
- Record real tests, hardware evidence, deferred options, and unresolved blockers.

## Result

Runnable closure with scoped hardware evidence: three nRF52840 targets build, recover, flash, verify,
boot, execute the integer model and exchange messages through host-selected graphs. Direct-port
node 0 is LED4+LED1; hub-port-1 node 1 is LED4+LED2; hub-port-3 node 2 is LED4+LED3. Line,
star, ring, mesh, seeded random-connected, total loss, 100 ms delay, disconnect and recovery
scenarios passed on those three boards. The first cell-width search found width 289 as the
maximum linked and board-stable point (1,015,023 parameter bytes, 99.403% Flash), immediately
followed by a width-290 Flash overflow; its 158.13 ms mean latency makes it a capacity bound,
not a selected design. This is smoke evidence only; five-board, energy and research-quality
performance claims remain pending. Width-128 tiled CMSIS inference is bit-exact with the scalar
kernel and reduces measured no-neighbor latency from 26.64 ms to 12.09 ms while bounding int32
scratch to 64 B.

## Guardrails

- Do not merge the RA branch wholesale or restore archived ESP32 code.
- Do not claim hardware, energy, or model-quality results without captured measurements.
- Do not let direct-radio bring-up block the USB/serial relay closure.
- Keep each implementation group independently testable and commit only verified groups.
