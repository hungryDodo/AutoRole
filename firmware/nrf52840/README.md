# nRF52840 firmware skeleton

This directory contains the initial Zephyr/C++ skeleton for the AutoRole-Tiny MCU runtime. It is intentionally minimal: the first hardware milestone is data replay + local int8 inference + mailbox + role schedule, not a full production BLE Mesh stack.

## Build strategy

Recommended first prototype path:

1. Use **hand-written int8 kernels** for the small AutoRole Cell.
2. Keep weights in `generated/weights_autorole.h`, exported from Python.
3. Run sampling, inference, mailbox ageing, and radio opportunities from one global
   base-period clock while keeping their role-controlled cadences independent.
4. Keep debug telemetry and LED behavior behind compile-time flags.

Optional later path:

- Enable TFLM/LiteRT Micro if the model grows beyond hand-maintained kernels or operator portability becomes more valuable than strict memory control.

## Runtime architecture

The firmware is a Zephyr RTOS application, not a bare-metal image. The current bring-up
build uses Zephyr threads and message queues to keep responsibilities separated:

- `sensor_thread`: emits one frame per global base tick, samples only when the sensing
  cadence is due, and otherwise carries the last sampled values and masks. It reads one
  mutex-protected schedule snapshot at tick release and sends that snapshot and decision
  with the frame.
- `inference_thread`: ages the mailbox once per base tick, runs `autorole_step` only when
  the independent compute cadence is due, and uses the frame's schedule rather than
  rereading mutable state. A completed model call transactionally publishes the next
  schedule generation. `AR1 STEP` is emitted only for actual model calls.
- `radio_thread`: receives one opportunity per base tick and applies the last completed
  action and outgoing payload until a later inference replaces them. This lets a node keep
  receiving or forwarding while it samples or computes less often.
- `scheduler_thread`: services only the optional identity LED. It never republishes a
  stale model action.

The periods are not multiplied together: for example, `sample_period=4` and
`infer_period=2` mean four samples and eight inference calls over sixteen base ticks
(before any separately configured inference stride), not one inference every eight
sampling waits. Mailbox age is measured in base ticks. Queue/deadline behavior and the
exact receive-to-next-inference boundary still require board-level timing evidence; a
successful build or host cadence test is not that evidence.

The bring-up transport is the bounded `AR1` UART protocol. A host relay selects the graph and
injects loss/delay/disconnect faults while every MCU runs the real int8 cell. The opt-in
`AUTOROLE_DIRECT_RADIO=1` profile instead compiles a non-connectable BLE broadcaster/observer
mailbox adapter and requires `AUTOROLE_USB_RELAY=0`; it therefore has no host payload path.
The adapter carries a fixed version/sender/sequence/int8-payload/CRC frame, filters self and
malformed frames before the mailbox, and exposes neither BLE address nor signal metadata to the
actor. It deliberately has no authentication, ACK, retry, GATT, connection, MCUmgr, or production
company identifier, so build evidence is not radio-reliability, energy, security, or task evidence.
Bluetooth starts with scanning and advertising closed. On each global base tick,
`communication_q8` opens a passive-scan window for
`round(q8 * AUTOROLE_BASE_PERIOD_MS / 255)` milliseconds; only a packet admitted in that
window can affect a later inference. A persistent denominator-255 credit accumulator converts
the held `message_q8` action into fixed 50 ms transmit windows. When selected and the last
completed message head is active, a window carries the held outgoing payload with the current
base-tick wire sequence; producing a new payload is not required on that same tick. Those windows
use an explicit 30 ms advertising interval, and the fixed wire frame always carries the full
configured message dimension. RX and TX close independently, and `AR1 RADIO` telemetry reports
requested windows, errors, elapsed time, and queue counters.
This makes the action boundary executable but still does not guarantee that an advertisement was
emitted or received; that requires a separately frozen multi-board HIL receipt.

## Inference and quantization status

Training is done in PyTorch. `scripts/export/export_int8.py` loads a PyTorch checkpoint and writes
`generated/weights_autorole.h` for the firmware. `scripts/export/calibrate_int8.py` runs a
representative sequence through the PyTorch model and writes
`generated/activation_scales_autorole.h`.

The firmware does not currently use TensorFlow Lite Micro; the active path is hand-written
int8/Q7 kernels with explicit parity tests against Python. `src/int8_nn.cpp` now executes
the exported local-cell structure: sensor encoder, message encoder, mean/max mailbox
aggregation, state update, role head, message head, and task head.

The active `legacy_q7_v1` contract uses fixed Q0.7 weights, biases and activations, int32
accumulation, half-away-from-zero right-shift rounding and int8 saturation. A Python integer
reference and compiled production-C++ golden test cover hidden state, role latent/action,
messages and task logits. Calibration scales are diagnostic-only until a future contract
explicitly consumes them.

`model.quantization.mode: qat_q7` enables firmware-exact fake quantization during training.
Continuous-role exports use `continuous_q7_v2`, where the five-dimensional Q7 latent directly
conditions the message head and independently decodes all five action gates. `legacy_q7_v1`
remains the argmax-one-hot message baseline. `continuous_q7_task_scale_v3` keeps every internal
tensor Q0.7 but interprets a task byte as
`raw * 2^AUTOROLE_TASK_OUTPUT_SCALE_LOG2 / 128`; this gives selected task heads more semantic
range without allocating another activation buffer. QAT export automatically checks three recurrent steps
against the integer reference and fails
closed on any mismatch. Host execution precision is independent: `training.precision: amp_fp16`
uses CUDA AMP when available and records an FP32 fallback otherwise. Numeric plumbing is now
covered by the retained Q7, export, integer-reference, and compiled-runtime tests. Historical
matched quantization experiments are indexed evidence; their one-shot comparison driver is no
longer part of the active firmware workflow.

nRF52840 does not support Linux-style dynamic library loading. To control peak RAM, prefer
static Flash-resident weight blocks, role/task-selected heads, and layer-by-layer scratch
buffers. If multiple models are needed, compile them as separate const weight sections and
select among them at runtime instead of copying full models into RAM.

## OTA strategy

The slot audit and OTA release validators are in the
[historical checkout](../../docs/repository_map.md#historical-checkout).
Preserve their checks and release margins before making a deployment claim.

- Early development and model/power search: use SWD/J-Link and keep OTA disabled.
- `prj_ota.conf` plus `-DAUTOROLE_OTA_SMP=1` enables a non-production BLE SMP startup prototype.
  It initializes Bluetooth and advertises the MCUmgr service UUID, but remains unauthenticated and
  is not a deployable updater. Release signing, image confirmation, rollback and interrupted-update
  recovery are still unverified.
- A retained wireless OTA candidate must report bootloader/slot capacity, application Flash and
  SRAM, update energy, OTA-on idle energy and an interrupted-update recovery test separately.
- Audit ELF/HEX placement against the actual single-image and dual-slot budgets with
  `scripts/hardware/audit_slot_capacity.py`; the release margin is mandatory and the existing
  near-1 MiB search results are explicitly no-OTA only.
- Final model-only power experiments disable active OTA service, telemetry and LEDs. A release
  image with OTA is a distinct Pareto candidate, not an invisible build flag.

## Zephyr 3.7 LTS toolchain in the project container

The firmware currently builds against upstream Zephyr v3.7.0 LTS and Zephyr SDK 0.16.8.
The reproducible setup command installs the minimum Zephyr modules, ARM SDK and OpenOCD under
the user cache without changing the repository tree:

```bash
scripts/hardware/setup_zephyr.sh
```

`./setup.sh -h` installs SDK host tools and needs the Linux `file` utility. The project
Dockerfile installs `file`; if you are in an older already-running container without it
and have root inside the container, run:

```bash
apt-get update && apt-get install -y file
```

The setup script prints the exact environment exports. With the default cache location they
are:

```bash
export ZEPHYR_BASE="$HOME/.cache/autorole/zephyrproject-3.7/zephyr"
export ZEPHYR_SDK_INSTALL_DIR="$HOME/.cache/autorole/zephyr-sdk-0.16.8"
export ZEPHYR_TOOLCHAIN_VARIANT=zephyr
export AUTOROLE_OPENOCD_ROOT="$HOME/.cache/autorole/openocd/xpack-openocd-0.12.0-7"
export PATH="$PWD/.venv/bin:$PATH"
```

## Build commands

The board-farm build target is `nrf52840dk/nrf52840`.

```bash
uv run python scripts/hardware/board_farm.py discover
uv run python scripts/hardware/board_farm.py build --telemetry 1 --base-period-ms 20 \
  --identify-leds --cmsis-nn --cmsis-output-tile 64 --cmsis-message-batch 1
uv run python scripts/hardware/board_farm.py flash --method openocd --docker-image nvidia/cuda:13.2.1-base-ubuntu24.04 --recover
```

The direct-radio readiness build is isolated from the UART relay and does not flash or access a
board. It is a non-production compile check only; keep build parallelism bounded on a workstation:

```bash
CMAKE_BUILD_PARALLEL_LEVEL=2 west build -b nrf52840dk/nrf52840 \
  -d /var/tmp/autorole_direct_radio_build -p always -o=-j2 firmware/nrf52840 -- \
  -DEXTRA_CONF_FILE=$PWD/firmware/nrf52840/prj_direct_radio.conf \
  -DAUTOROLE_DIRECT_RADIO=1 -DAUTOROLE_USB_RELAY=0
```

`prj_direct_radio.conf` uses the test-only `0xffff` manufacturer-data prefix used by Zephyr's
scan/advertise example. Replacing it with a Bluetooth SIG assigned identifier, authentication,
and hardware reliability/energy evidence is a separate, explicitly frozen future milestone.

The on-chip-temperature readiness build is likewise opt-in and build-only. It uses the nRF52840
die-temperature peripheral (not an external or ambient sensor), maps its 0.25°C value only to
sensor dimension zero, and marks every other model input invalid. It never silently substitutes
replay data after a live-read failure:

```bash
CMAKE_BUILD_PARALLEL_LEVEL=2 west build -b nrf52840dk/nrf52840 \
  -d /var/tmp/autorole_onchip_temp_build -p always -o=-j2 firmware/nrf52840 -- \
  -DEXTRA_CONF_FILE=$PWD/firmware/nrf52840/prj_onchip_temp.conf \
  -DAUTOROLE_ONCHIP_TEMP=1
```

This verifies a firmware interface only. It does not flash a board or establish physical
temperature accuracy, calibration, task performance, swarm behavior, energy, or a paper claim.

The identification build emits a deliberately slow pulse: the node's two-LED code is on for
200 ms once per 1,000 ms. Codes are node 0=`12`, node 1=`13`, node 2=`14`, node 3=`23`, and
node 4=`24`. The same code, period, node ID, kernel, and scratch size are printed in `AR1 BOOT`,
so a pre-existing steady or high-frequency light cannot be mistaken for an identified board.
Build without `--identify-leds` for role LEDs or release/power measurements.

`--recover` mass-erases a protected target and is intended only for an authorized first
deployment. Later flashes omit it. If the host user lacks `dialout` permission, run the relay
inside the existing hardware container:

```bash
scripts/hardware/run_privileged.sh scripts/hardware/board_farm.py smoke \
  --nodes 5 --duration 6 --fault-duration 6
```

The smoke command requires exactly the requested board count and validates line, star, ring,
mesh, seeded random-connected, 100% loss, 100 ms delay, disconnect and recovery scenarios.
Raw JSONL evidence is written under ignored `artifacts/hardware/`. The privileged wrapper grants
the container host-device access; use it only on a trusted workstation. Board names may differ
for non-DK hardware; update the board and overlay deliberately.

Summarize a retained profile without touching hardware:

```bash
uv run python scripts/hardware/summarize_profile.py \
  artifacts/hardware/<date>/<run>.jsonl --output /tmp/autorole-profile-summary.json
```

With telemetry enabled, `AR1 BOOT` reports two clocks. `cycle_hz=32768` is the Zephyr scheduler
clock; `profile_hz=64000000` is the timing source used by `AR1 STEP cycles`. Do not convert current
STEP samples with the scheduler frequency or compare them directly with historical low-resolution
logs that lack `profile_hz`.

## Capacity search

The commands in this section apply to the historical checkout linked above.

The first real capacity tool scales the current cell without editing tracked generated files:

```bash
uv run python scripts/hardware/search_capacity.py --dry-run
uv run python scripts/hardware/search_capacity.py
uv run python scripts/hardware/search_capacity.py --widths 128 --cmsis-nn --cmsis-output-tile 64
uv run python scripts/hardware/search_capacity.py --multiaxis-trials 8 \
  --target-params 1019000 --direct-dsp --seed 31
uv run python scripts/hardware/search_capacity.py \
  --shape h=96,se=32,me=32,m=8,d=2 \
  --shape h=96,se=32,me=32,m=8,d=3 \
  --inference-strides 1,4 --communication-rounds 1,3 --dry-run
```

It exports each deterministic probe into `/tmp`, performs actual Zephyr builds, reports Flash,
static SRAM, allocated sections, compiler stack frames, activation workspace, estimated MACs and
a build-only resource frontier, and stops at the first failure by default. Hidden state, both
encoder widths, message width and state-update depth are independently buildable. Inference stride
is a real compiled cadence control. Communication rounds currently change only analytical
compute/traffic estimates because the relay does not yet implement synchronized multi-round
exchange. A successful
link is only a candidate: flash it, require BOOT/STEP/MEM telemetry and inspect runtime stack
high-water before calling it stable. The measured 2026-07-30 boundary and its latency caveat remain
in Git history and the experiment index; they are not a current release certificate.
The optional CMSIS path uses an output-row tile to bound visible int32 scratch while preserving
the exact Q7 bias/requantization contract. The measured default is 64 rows; `--direct-dsp`
selects a zero-scratch hand-written Cortex-M4 SMLAD baseline. `--cmsis-message-batch 2`
packs two valid mailbox rows into one CMSIS matrix call so the repeated message encoder traverses
each weight tile once for both rows. Batch one remains the compatibility default. The accumulator
and mailbox workspace grow with the selected batch, and BOOT/resource reports expose that cost.
On the same baseline board/model with four mesh neighbors, the first 64 MHz A/B measured a
35,358.5-cycle median for batch one and 33,378.5 for batch two (5.60% lower); batch two adds 320 B
static SRAM and 288 B reported scratch. This is a latency result with interrupt-tail variance, not
an energy result. CMSIS reuses RHS for two LHS rows at a time, so batches above two do not imply a
single RHS traversal and remain secondary until separately measured.
Intermediate tensors use two
static lifetime-reused arenas owned by the single inference thread instead of reserving every
activation at once on its stack. `AR1 BOOT` reports the activation arena, CMSIS accumulator and
their sum separately; these figures exclude persistent model state, mailbox/radio storage, OS
objects and thread stacks.

The exported `const` weights remain memory-mapped in Flash. Output tiling and activation reuse
reduce SRAM pressure; they do not allow uncompressed weights plus firmware to exceed physical
Flash. Lowering `AUTOROLE_INFERENCE_STACK_BYTES` after an arena build can release the former stack
reservation, but the smaller value is not accepted until real-board `AR1 MEM` high-water remains
safe under repeated traffic. Full resource detail remains available through
`scripts/hardware/report_firmware.py`; board-farm build output intentionally prints a compact
summary.
