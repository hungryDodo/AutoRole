# Findings

## Skill Failures

- 2026-08-01: Required `superpowers` and `planning-with-files` skill paths remain unavailable at
  their `AGENTS.md` locations; continued with the repository's ordinary test-first workflow and
  planning files.

- 2026-07-31: Required `superpowers` skill path is still unavailable at
  `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`;
  continued with the repository's ordinary test-first workflow.
- 2026-07-31: Required `planning-with-files` skill path is still unavailable at
  `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/skills/planning-with-files/SKILL.md`;
  continued using `PLAN.md` and `docs/planning/*` directly.
- 2026-07-30: Required `superpowers` skill path remains unavailable at
  `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`;
  continued with the repository's ordinary test-first workflow.
- 2026-07-30: Required `planning-with-files` skill path remains unavailable at
  `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/skills/planning-with-files/SKILL.md`;
  continued using `PLAN.md` and `docs/planning/*` directly.
- 2026-07-07: Required local skill path
  `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`
  is unavailable in the active tree.

## 2026-08-01 PPK2 Wiring Decision

- For the first capture, P21 direct Source Meter supply is preferable to cutting SB40: it is
  reversible, lets PPK2 measure the complete current it supplies to the nRF direct-supply path, and
  uses the DK's documented SW6/SW9/SW10 isolation controls. It is a bring-up measurement, not yet a
  residual-leakage-qualified SoC-only paper result.
- PPK2 has no separate sampled voltage-sense input. `VOUT` supplies the configured voltage, while
  logic `VCC` is only the threshold reference for D0--D7. PPK2 `VIN` must remain open in Source
  Meter mode, and both measurement and logic grounds must share the DUT ground.
- Arduino D2--D9 map to otherwise unused P1 GPIOs in the selected Zephyr board devicetree and avoid
  the default UART, LED, button, NFC and QSPI assignments. The exact mapping is part of firmware,
  not a handwritten trace annotation.
- A valid capture needs a single gate rise/fall and four D7 preamble pulses. A one-shot firmware is
  safer than a repeating role loop because capture start/stop cannot silently truncate an open
  trial. Only node 0 was flashed with this image after a probe-serial-targeted OpenOCD verify; its
  missing old identity pulse now makes the physical DUT distinguishable from the other four boards.

## 2026-07-31 Balanced Replay And Time-Series Claim Boundary

- A file-disjoint split can still produce invalid learning evidence. KAIST's load-domain splits are
  93.33% positive because each torque has one Normal and fourteen fault files. A short uniform-file
  replay often sees no negative target at all; metrics must validate both target classes and finite
  task-active predictions instead of silently substituting zero for undefined AUPRC/AUROC.
- Binary-balanced episode sampling is an evaluation/training control, not a claim about source
  prevalence. Population-prior metrics and balanced decision metrics answer different questions and
  must record the sampling policy in the run artifact.
- Holding out 0/2/4 Nm files measures load-domain transfer only. Repeated fault families across
  torque do not establish unseen-machine, unseen-fault-instance or topology generalization.
- A single sensor can be expanded into causal lag/filter/noise views to test graph-domain
  randomization. Those views, their coordinates and their seeded graph are experiment constructs,
  never physical nodes or evidence that random-graph training converges to an unknown real graph.
- The first balanced KAIST replay-PPO screen does not pass the role-quality gate: all aggregate
  AUPRC changes are negative, latent shuffling is nearly neutral and neutral gates improve reward.
  Its mechanical Pareto row is useful for debugging only.

## 2026-07-31 Architecture, Tiling And Capacity Boundary

- The current PM task is saturated by the 3,799-parameter baseline. Larger roughly 100k candidates
  lose QAT ranking quality under the matched short budget, so they are capacity/operator probes,
  not evidence that extra parameters improve the task. Longer training of one d3 seed did not fix
  the loss; convergence-controlled multi-seed training is required before architecture selection.
- At matched roughly 100k capacity, depth four strictly dominates the width-two candidate on the
  current validation/resource axes, while depth three trades better validation AUPRC for slightly
  more Flash/SRAM/MAC. This supports a deep/narrow search direction, not a global optimum claim.
- Exported `static const int8_t` weights are memory-mapped from Flash and are not copied wholesale
  into SRAM. Current 100k dense cells need under 1 KiB model workspace; Zephyr queues, radio/mailbox
  state and thread stacks dominate the roughly 14.5 KiB static SRAM total.
- Output tiling bounds int32 accumulator SRAM, and lifetime arenas bound activation SRAM. Neither
  permits firmware plus uncompressed int8 weights to exceed physical Flash. Copying a dense weight
  tile into RAM for a single use adds traffic; staging is justified only when measured reuse across
  multiple rows/timesteps repays that cost.
- CMSIS-NN's M4 matrix kernel pairs two LHS rows. Its RHS traversal proxy for six neighbors is
  batch 1/2/3/4/6 -> 6/3/4/3/3, not 6/3/2/2/1. Search should keep batch one/two as the primary axis
  until larger batches have exact board evidence.
- TinyEngine/MCUNet ideas transfer as tensor-lifetime analysis, first-fit/reusable arenas, proven
  in-place operators, fusion and device-measured search feedback. Patch inference is not a generic
  cure: it is useful when early spatial activations dominate, whereas the current cell is
  Flash-weight dominated and already has sub-KiB model workspace.

## 2026-07-31 Final Hardware Acceptance And Timing Boundary

- Scenario isolation is part of hardware correctness. Without an explicit MCU mailbox clear,
  neighbor state from a previous topology contaminated the next run. `AR1 CLEAR/CLEAR_OK`, all-node
  readiness and observed-degree bounds are now acceptance requirements.
- A five-board smoke must see every requested node execute and transmit. Accepting one active node
  hid partial failures; current acceptance verifies exact inventory, per-scenario STEP/TX coverage,
  mailbox-clear acknowledgement and topology degree.
- Zephyr's scheduler clock is 32,768 Hz while the explicit timing API reports the 64 MHz core-scale
  counter. BOOT exposes both `cycle_hz` and `profile_hz`; STEP inference cycles use the latter.
  Historical low-resolution cycle counts remain evidence only when interpreted with their own boot.
- Same-board batch A/B supports a narrow latency conclusion: at four neighbors, batch 2 lowers
  median inference by 5.60% but adds 320 B static SRAM and 288 B reported scratch. Interrupt-tail
  variance remains and PPK2 is not wired, so this is not an energy or universal scheduling optimum.
- The final uniform five-board image and all seven relay/fault scenarios pass, superseding the
  earlier mixed-model bring-up. It is still USB/UART relay evidence, not direct-radio, PHY or power
  evidence.

## 2026-07-31 Training DAG And CTDE Boundary

- Teacher, student, AutoRole and QAT are not interchangeable labels for independent random
  initializations. They form a checkpoint DAG. Cross-stage role-mode and quantization switches are
  normalized in one chain fingerprint; every other configuration field plus task and seed must
  match, while data/split hashes and strict state loading close separate failure modes.
- The student already exposes the continuous latent interface but does not receive the role-budget
  objective. This preserves one actor state-dict contract; AutoRole enables the resource objective
  without swapping a legacy decoder into a continuous decoder midway through training.
- Detaching every outgoing message before routing prevents the message head from receiving
  downstream task gradients. Truncation should happen only at sequence-chunk boundaries. Within a
  chunk, the directed graph route must stay differentiable; discontinuous source indices reset
  hidden/mailbox state to avoid cross-experiment leakage.
- A centralized critic that flattens `N*C` is order-dependent and fixed-size. Masked per-node
  encoding plus permutation-invariant mean/max pooling supports varying `N`; optional clean target,
  fault or cost state remains critic-only. Changing those features must not change actor output.
- Recurrent MAPPO is the first implementation candidate because it directly supports a shared
  recurrent decentralized actor and a global training-only value function. The three-seed toy
  result validates the optimization plumbing only. It cannot establish superiority over IPPO,
  MATD3, QMIX/VDN or supervised unrolling, and cannot establish a sensor-task role benefit.
- Role evidence requires causal environment gates and freeze/shuffle/zero interventions. A latent
  visualization or a budget loss alone is insufficient; retained methods must add a non-dominated
  task-quality/resource point across repeated real-data seeds.
- 2026-07-07: Required local skill path
  `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/skills/planning-with-files/SKILL.md`
  is unavailable in the active tree.

## 2026-07-31 Five-Board And PPK2 Boundary

- Stable hardware identity is the SEGGER probe serial, not the hub port or `/dev/ttyACM*` order.
  The two additional boards enumerate as `001050299869` and `001050272594`; together with the
  original three they close the expected five-board inventory. USB paths may continue to change
  without changing node IDs.
- All five targets passed the same compile/program/verify/runtime path and every topology/fault
  scenario saw all five nodes. This supersedes the 2026-07-30 three-board availability blocker,
  but it remains USB/UART relay evidence rather than direct-radio evidence.
- The attached PPK2 is serial `D9BCD57B39C3`. Its primary VCOM port answers a read-only metadata
  query; the secondary port does not. Merely enumerating the PPK2 or observing its green breathing
  LED does not establish that it is sourcing the DUT or recording valid current.
- Nordic's supported interactive path is the Power Profiler app. The inspected Python package
  `ppk2-api` is a third-party IRNAS implementation, not a public Nordic API, so automation must
  pin the protocol expectation, default to non-power-changing operations, and fail clearly on
  incompatible firmware.
- The official app's USB sample word includes ADC, automatic range, a six-bit rolling counter, and
  all eight digital inputs at the same sample index. Any automation that ignores counter continuity
  can silently turn USB loss into incorrect energy. The raw words and full calibration metadata are
  therefore primary artifacts; decoded arrays and summaries are derived artifacts.
- Final current measurements require correct Source/Ampere wiring, removal of competing DUT
  supply paths, an explicit voltage/current safety check, and a telemetry-free measurement image.
  Digital phase markers require physical GPIO-to-PPK wiring and must be validated against a known
  transition before they are used to segment energy results.

## 2026-07-31 Simulation Backend Boundary

- The training inner loop should not invoke ns-3 or Renode per step or per episode. On this host,
  a minimal batched CUDA transport kernel is orders of magnitude faster, while ns-3 and Renode
  provide protocol and firmware fidelity at seconds-per-process and hundreds of MiB RSS.
- Stock ns-3 is useful when CSMA/CA, collision/interference, ACK/backoff, packet airtime,
  association or 6LoWPAN changes candidate ranking. Its mainline has no BLE module, and the
  LR-WPAN energy framework lacks a radio-energy model/sleep state, so it cannot establish power.
- Renode is useful for Zephyr boot, radio API, UART/GPIO and packet-flow regression. Its wireless
  medium is abstract and it must not be treated as PHY, precise latency, or energy ground truth.
- Continuous role gates need causal environment effects before learning them is meaningful.
  Requested gate values and realized duty-cycle events are different quantities; cost/trace code
  must retain both. Intermediate gate values use deterministic credit accumulation so results do
  not gain a hidden scheduling RNG stream.
- Keep a high-throughput tensor API separate from detailed event-object APIs. Both should emit a
  versioned canonical trace so protocol simulation and five-board/PPK2 data can calibrate the fast
  model without forcing a lowest-common-denominator runtime interface.
- The detailed acceptance backend now models one half-duplex airtime timeline per node, absolute
  microsecond deadlines, ACK/retry, duplicate suppression, directed-link burst loss and scheduled
  disconnect/recovery. ACK has priority over already queued data, and a reverse directed link is
  required for confirmation. This is a queue/transaction model, not collision, PHY or power
  evidence.
- Application receive time and sender completion time are different: `RxEvent.received_at_us`
  preserves the first successful delivery while `time_us` records ACK success, retry exhaustion or
  deadline completion. A future step adapter must not delay mailbox visibility until ACK completion.
- Canonical network JSONL is `autorole.network` schema version 1. Every event includes run/backend/
  seed/scenario provenance, integer microsecond time and a monotonic event ID; packet events add
  endpoint, size/hash, attempt, loss-state and outcome fields. Raw source traces remain immutable
  inputs to later converters rather than being rewritten into simulator claims.

## 2026-07-31 Dataset Integrity Boundary

- Dataset identifiers, run numbers, labels and provenance columns must be excluded through an
  explicit channel allowlist. Numeric-dtype sniffing allowed `experiment_number` to leak into the
  Indoor Fire input and is not acceptable for research runs.
- Time windows from one physical experiment must not cross train/validation/test. Indoor Fire now
  splits contiguous experiment/background groups; future window generation inherits the parent
  group. Intel uses chronological blocked splits and still needs a history-length guard gap before
  official windowed results.
- Missing coordinates must stay missing. Intel rows without an official mote coordinate are
  filtered and recorded; LWSNDR has no registered coordinates; Indoor Fire geometry is pending.
  A line or chain may be a seeded policy-topology assumption but cannot be stored as raw geometry.
- Intel Lab is the first primary background/reconstruction dataset: automatic public download,
  54 official locations, real missing readings, and average directed connectivity, but no event
  labels or packet-level trace. Seeded events/faults on Intel must be described as injection.
- LWSNDR is a small labelled steam-event sanity and cross-hop transfer check. Its source page asks
  for citation but provides no standard SPDX license. EN54 v2 is CC BY 4.0 and is the intended real
  fire/nuisance dataset after one manual download and the geometry gate.
- A baseline that predicts the same observed tensor it is scored against proves nothing. Masked
  reconstruction metrics must be computed only on the held-out task mask; the repaired baseline
  test prevents identity predictions from returning zero error.

## Repository State

- `AGENTS.md`, `SPEC.md`, `PLAN.md`, and `docs/planning/*` were missing after the zip
  replacement. Minimal active versions were restored so future agent work has a stable
  workflow and planning record.
- ESP32 implementation work remains archived in git tag `esp32-archive-20260707`; the active
  tree stays focused on nRF52840 and the deliberate archive tag is not a cleanup target.
- @yuanhao-bai's two source branches were `origin/yuanhao-telemetry-test` (four commits) and
  `origin/yuanhao/large-model-power-profile` (the same chain plus one commit). Their full ancestry
  is now merged into main after functional classification.
- The temporary @yuanhao-bai integration and pre-integration safety branches were local safeguards during
  the audit, not deliverables. They were deleted after integration verification at the user's
  request. Local branch state is now only `main`; ordinary commit ancestry preserves the history.
- The repository-local identity `AutoRole Codex <autorole-codex@local>` incorrectly attributed 19
  recent nRF52840 commits; 14 foundational nRF52840 commits also used the non-human
  `AutoRole Handoff` identity. The active mainline now uses the verified
  `hungryDodo <gr_yao@126.com>` identity, while @yuanhao-bai commits retain their original author
  metadata. A full current-tree blame contains only hungryDodo and @yuanhao-bai. Older
  pre-nRF52840 ancestry still contains service identities without enough Git
  provenance for safe reassignment, but none owns a current tracked line.

## 2026-07-30 @yuanhao-bai Merge Quality Boundary

- A clean Git merge was not used as a correctness signal. Of @yuanhao-bai's five source commits, two
  telemetry ideas were reimplemented in the versioned AR1 protocol, the blocking replacement of
  normal `main.cpp` was excluded from the active tree, and two isolated profiling changes were
  retained/adapted.
- Twenty targeted tests and seven fresh Zephyr images passed: normal runtime, cycling profiler,
  and sleep/sentinel/scout/relay/reporter fixed-role builds. This closes source/static/link gates.
  It does not close board runtime, current measurement, or energy-comparability gates.
- The normal Zephyr build emits a non-fatal board-default warning that `USE_SEGGER_RTT=y` resolves
  to `n` because the minimal workspace does not include SEGGER RTT support. UART remains the
  intended console/relay backend; the final ELF linked successfully.
- The verified GitHub login is @yuanhao-bai. Use that exact mention in contributor prose and
  commit messages while preserving the original Git author metadata.

## 2026-07-30 Repository Hygiene And Code Size

- The longest hand-written code file is `scripts/hardware/board_farm.py` at 437 lines; firmware
  `main.cpp` is 394 lines. No hand-written file reaches 500 lines, so no speculative split is
  justified. A repository test now fails when one exceeds the 600-line review ceiling.
- `.venv` is intentionally retained because the locked uv environment is a project deliverable.
  Generated firmware headers and paper figure PDFs are also retained because firmware/paper builds
  consume them directly.
- Python/pytest/package caches, one-off `/tmp/autorole*` outputs, history-rewrite bundles,
  superseded hardware logs, generated paper output, redundant early planning documents, reflogs,
  and unreachable rewrite objects are cleanup targets. The deliberate ESP32 archive tag remains.

## 2026-07-30 Physical Board Identity

- Probe serials are the stable identity; USB paths change when boards move. Before the board-only
  swap, direct path `1-1` was node 0 and hub paths `1-6.1`/`1-6.3` were nodes 1/2. After the swap,
  the same serials appeared at `1-1`, direct `1-3`, and hub `1-6.2` respectively. No new serial
  appeared in five polls.
- A board that never enumerates has no readable probe serial and cannot be selected by software.
  A steady LED alone is not identity evidence. The verified marker is a slow 200/1,000 ms pulse
  whose two-LED code is also reported in `AR1 BOOT`: node 0=`12`, node 1=`13`, node 2=`14`, node
  3=`23`, node 4=`24`. Probe-targeted reset plus matching serial node/code closes the chain.
- The board-only exchange is the stronger isolation test: known-good boards enumerate on the paths
  previously occupied by missing boards, while the missing boards remain absent on paths that had
  enumerated known-good boards. Hub ports 1/3 now report `not attached`, not descriptor errors, and
  have zero over-current events. The remaining fault boundary is the two boards' debug connector,
  interface-MCU power/state/firmware, or board-level damage—not the exchanged data paths. It does
  not by itself establish that the target nRF52840 is damaged.
- Keep node IDs 3/4 unassigned until a new J-Link serial enumerates. Re-check that each missing board
  uses its interface/debug USB connector, fully power-cycle it, and compare its interface controls
  with a working board before attempting board-level repair.
- A final test with both missing boards connected directly to the computer produced no USB attach
  event at all—not even an unknown device or failed descriptor read. This excludes the hub from the
  remaining path. The last non-repair sanity check is using the board's J-Link/interface-MCU USB
  connector rather than its target USB connector; if that matches a working board and a full power
  cycle still yields no device, returning the boards is supported by the evidence.

## 2026-07-30 QAT And Precision Boundary

- The pre-existing training configuration used FP32, not FP16. CUDA AMP FP16 is a host throughput
  policy and is independent of firmware INT8 representation.
- QAT is the conversion bridge. The new `qat_q7` path mirrors the active fixed Q0.7 kernel and
  makes integer export parity a hard gate. A seeded synthetic comparison recovered accuracy from
  PTQ 0.935345 to QAT 0.969828, equal to float 0.969828, and matched exported integer evaluation
  at 0 LSB. Only 33.4% of the cross-entropy loss gap was recovered, so this does not justify a
  blanket “no int8 loss” claim; matched real-dataset seeds and board parity remain required.
- Generic per-tensor affine QAT must not be presented as firmware-aligned unless the C++ kernel
  consumes the same scale/zero-point/requantization metadata. The current custom Q7 path is small,
  reversible, and exact; a calibrated affine v2 remains an alternative if accuracy demands it.

## 2026-07-30 CMSIS And Tiling Boundary

- CMSIS-NN's whole fully-connected output contract was not substituted blindly because it can
  change requantization semantics. Its s8-to-s32 primitive accelerates dot products while the
  project retains Q7 bias/requant/activation code; real reset traces are bit-exact.
- Width-128 CMSIS tiles 4/16/64/256 measured 17.78/13.47/12.41/12.17 ms and used
  16/64/256/1,024 B visible accumulator scratch. The 64-row default is 1.9% slower than full
  output while saving 75% of scratch. Tiny tiles repeat call/input-packing overhead.
- The zero-scratch direct `SMLAD` kernel measured 22.46 ms versus scalar 26.64 ms. It is useful as
  an auditable hand-kernel baseline but misses 20 ms and is slower than CMSIS-NN.
- The intended memory design is to keep the largest safe weight set in Flash and process it in
  bounded layer/tile working sets so the full model never has to coexist in SRAM. This makes model
  capacity much larger than peak RAM. Current dense weights are memory-mapped const Flash data;
  CMSIS output tiling bounds accumulator scratch. Explicit Flash-to-RAM weight staging remains a
  benchmarkable latency/energy trade-off rather than a prerequisite for fitting the model.
- “Meets 20 ms” currently means raw no-neighbor inference is under the 20 ms base period. It is
  only a candidate screen until end-to-end scheduling, radio, faults, energy, and task quality are
  included with margin.

## 2026-07-30 Host And Board Baseline

- The RTX 3050 and driver are functional. The locked PyTorch `2.13.0+cu130` environment
  completed a real CUDA tensor operation, so the GPU path is usable while CPU remains a
  supported fallback.
- Only three of the claimed five nRF52840 DK J-Link probes enumerate in both `lsusb` and
  sysfs. This is a physical USB enumeration gap, not merely a missing programmer CLI.
- The visible serial devices are owned by `root:dialout`, mode `0660`, while user `dodo` is
  not a member of `dialout`. Firmware log collection must use a corrected host group/session
  or an explicitly device-mapped container until that is fixed.
- The host began without the Zephyr build/programming toolchain. Continue with host/Python
  parity, dry-run board-farm tests, and local toolchain installation rather than treating the
  missing tools as evidence about firmware buildability.

## Export Defect

- `export_model_header()` originally instantiated `AutoRoleCell` from the CLI config before
  loading the checkpoint. This failed for checkpoints trained with architecture overrides or
  NAS-selected shapes.
- The correct behavior is to load the checkpoint metadata first and instantiate the model from
  `ckpt["cfg"]` when available, falling back to the CLI config only for header-only exports
  or legacy checkpoints without config metadata.

## Data Preparation CLIs

- Missing Intel Lab and LWSNDR raw data is an expected state in a fresh checkout. The scripts
  should fail as user-facing CLIs, not with a Python traceback.
- The scripts now catch `FileNotFoundError`, print `error: ...` to stderr, and exit with code 2.

## Firmware Bring-Up

- Batch flashing needs per-node compile-time identifiers. Passing `EXTRA_CFLAGS` from
  `flash_all.sh` was not connected to the app CMake file.
- `firmware/nrf52840/CMakeLists.txt` now exposes `AUTOROLE_NODE_ID`, `AUTOROLE_DEBUG_LEDS`, and
  `AUTOROLE_TELEMETRY` as CMake cache variables and wires them into `target_compile_definitions`.
- The current firmware builds with upstream Zephyr 3.7.0 and Zephyr SDK 0.16.8 for
  `nrf52840dk/nrf52840`.
- Zephyr 3.7 uses `CONFIG_CPP=y` for C++ support; `CONFIG_CPLUSPLUS=y` is not a valid symbol
  in this build.
- Zephyr 3.7 accepts the slash-qualified nRF52840 DK board spelling
  `nrf52840dk/nrf52840`; the underscore spelling is treated as deprecated compatibility.
- SDK host-tools setup with `setup.sh -h` requires the Linux `file` utility. After `file`
  was installed manually in the container, `~/zephyr-sdk-0.16.8/setup.sh -h` completed
  successfully and the firmware rebuilt without the previous sysroot `PATH` workaround.
- The active firmware is a Zephyr RTOS application. The current runtime splits sensor
  replay/live sampling, inference, radio transport handoff, and role scheduling into
  separate Zephyr threads connected with message queues and mutex-protected state.
- The transport seam remains backend-agnostic, but USB/UART `AR1` relay is now implemented
  and validated for multi-node smoke. BLE, ESB, or 802.15.4 are direct-radio follow-ups.
- nRF52840 should not be treated like a Linux target with runtime dynamic libraries. To
  control peak RAM, keep weights Flash-resident, execute layers with bounded scratch
  buffers, and select role/task heads or const weight blocks at runtime.

## Inference And Quantization

- Training uses PyTorch and `AutoRoleCell`.
- Firmware inference is not TensorFlow Lite Micro. The active path is hand-written int8 C++
  kernels using exported C headers.
- `scripts/export_int8.py` and `autorole.export.int8_export.export_model_header()` convert
  a PyTorch checkpoint into `firmware/nrf52840/generated/weights_autorole.h`.
- `scripts/calibrate_int8.py` records representative activation ranges and writes
  `firmware/nrf52840/generated/activation_scales_autorole.h`.
- Before the 2026-07-30 audit, firmware `autorole_step()` executed an undocumented Q7
  approximation. It was no longer placeholder evidence logic, but its export scales and
  floating activation semantics did not match the kernel.
- 2026-07-30 audit found that the previous exporter fitted a separate scale to every weight
  and bias tensor while `dense_q7()` ignored every emitted scale. Bias was multiplied by 128,
  and all products were shifted by seven, so exported real values did not obey the C++ math.
- The repaired `legacy_q7_v1` contract uses fixed Q0.7 for weights, bias and activations,
  explicit half-away-from-zero requantization, int8 saturation, and exporter provenance
  macros. Activation calibration values are labelled diagnostic-only until a calibrated v2
  consumes them.
- Python integer reference versus compiled production C++ golden parity covers recurrent
  hidden state, mailbox aggregation, role, outgoing message and all task logits. The legacy
  activation/role differences from float PyTorch remain explicit rather than being used for
  unqualified accuracy claims.

## Continuous Role Boundary

- Named SLEEP/SENTINEL/SCOUT/RELAY/REPORTER roles remain an explicit legacy baseline, not the
  active claim about final role mathematics.
- The first continuous role is the existing five-dimensional role-head signal plus a
  replaceable decoder for sensing, communication, compute, message and task gates. A linear
  clamp was selected because it is reversible, testable in Q7, and easy to replace; learned
  decoders and conditional heads remain alternatives.
- Firmware retains the argmax label only for baseline comparison and logs. Its scheduler now
  derives runtime behavior from the continuous action. Golden parity includes latent and action,
  preventing a Python-only continuous-role claim.

## CTDE And Simulation Boundaries

- The decentralized actor API has no global-state argument; teacher and critic are separate
  training-only modules. This makes the execution-information boundary testable without
  freezing a MARL algorithm.
- Physical topology and policy communication topology are separate environment inputs.
  Synthetic coordinates remain environment provenance and are not part of local actor
  observations.
- The in-memory network backend covers seeded loss, delay, disconnect, recovery and trace
  emission. Its protocol is the integration seam for ns-3, Renode, serial relay or direct
  radio; installing a heavy simulator is not required for the current closure.

## Architecture Search Boundary

- Block family, width/depth, heads, message dimension, communication rounds and buffer-reuse
  intent are now explicit search dimensions rather than hard-coded assumptions.
- `approx_params` is deliberately labelled an estimate. A candidate cannot be called stable or
  Pareto-efficient until its generated model is compiled, booted and repeatedly executed with
  Flash sections, peak SRAM, stack and latency evidence.
- The first seeded random sample (seed 31) exercised linear, MLP, Conv1D, depthwise Conv1D and
  recurrent candidates with estimated sizes 744–14,848 parameters. It validates the search
  plumbing only.
- The first real Zephyr width boundary is 289/290 for the coupled-width axis: width 289 consumes
  99.403% Flash and runs on board, while width 290 overflows Flash by 720 B. It was not a global
  storage maximum.
- A four-dimension search plus minimal-scalar edge test found `h384,se256,me96,m9` at 1,021,021
  parameter/bias bytes and 1,048,492 B Flash (99.992%, 84 B free). Adjacent `m=10` overflows by
  404 B. The passing image ran on node 0 mostly at 144.9–146.4 ms. This is the largest observed same-topology storage point, not a
  release layout or task optimum; radio/MCUboot/settings need reserved Flash.
- Width 289 uses only 6.696% static SRAM but needs 158.13 ms mean inference time and a 5,120 B
  inference stack. Flash, not SRAM, is the first linker limit; latency is the practical limit
  well before Flash exhaustion for a 20 ms schedule.
- Runtime stack high-water at width 289 was 3,504 B, close to the compiler's 3,280 B
  `autorole_step` frame but still larger. Stack reservation must remain candidate-dependent
  and runtime-validated.
- The privileged hardware container creates ignored artifact directories as root. Host-side
  searches must either choose a writable output or fail before computation; the capacity
  tool now defaults to `/tmp` and checkpoints every candidate.

## Environment Limitations

- Docker image rebuild is not part of normal validation while already working inside the
  project container. Keep Dockerfile and compose checks static so the environment remains
  reproducible for future rebuilds.
- The current container user cannot run `sudo apt install` non-interactively because sudo
  requires a password.

## 2026-07-30 Hardware Bring-Up Findings

- Only three SEGGER serials physically enumerate. The configured expected count remains five;
  do not fabricate IDs for missing devices or call the current result a five-board test.
- J-Link MSD volumes being writable does not imply target programming support. These probes
  return a concrete SWD drag-and-drop failure; OpenOCD/J-Link SWD with explicit verify is the
  working path. First deployment required `nrf52_recover`, which mass-erases/unlocks the target.
- Host membership in `dialout` is absent, but Docker membership provides a scoped workaround
  for the current session. `run_privileged.sh` is intentionally explicit about its broad device
  access and should be replaced by normal udev/group permissions on a maintained workstation.
- Enabling `CONFIG_UART_INTERRUPT_DRIVEN` and handing bytes into a bounded Zephyr message queue
  is reliable on the DK virtual COM port. `uart_poll_in` did not receive host relay traffic in
  this configuration.
- Per-function `.su` numbers are not a call-chain bound. Newlib `sscanf` made the radio stack
  exceed 1 KiB even though the radio function's compiler frame was only 304 B; the overflow
  corrupted the neighboring scheduler stack and surfaced as UsageFault with PC near zero.
  Bounded hand parsing removed the hidden libc call chain, cut Flash from about 74.9 KiB to
  31.1 KiB, reduced static RAM from 15.4 KiB to 13.2 KiB, and eliminated the fault.
- Runtime stack high-water and GDB fault inspection are acceptance evidence; parameter count,
  linker totals and `.su` output alone are insufficient. Current minimum free worker stack is
  432 B in the radio thread during real multi-node traffic.
- `CONFIG_SYS_CLOCK_HW_CYCLES_PER_SEC` is 32,768 for `k_cycle_get_32()` on this build, so raw
  cycle counts must be converted with the boot-reported frequency instead of assuming 64 MHz.
- The USB relay is now a validated transport backend, not direct-radio evidence. BLE,
  802.15.4/Thread or ESB remain alternatives to test after the five-board closure is unblocked.
- Paper work should focus on source/content generation locally. Final LaTeX compilation is
  handled in Overleaf, so local `pdflatex`/`bibtex` are not required for this repository
  validation pass.

## Real Dataset Pipeline

- The path requested by the experiment commands, `/data/shared/datasets`, is not mounted in
  the current container. The actual available raw dataset root is
  `/home/appuser/projects/datasets`. Dataset CLIs resolve the requested path first and fall
  back to the mounted project dataset root with a warning when needed.
- Raw datasets must remain outside the repository. Processed smoke outputs are written under
  ignored repo paths such as `data/processed/` and `runs/`.
- Intel Lab `data.txt` is whitespace-delimited with columns interpreted as `date`, `time`,
  `epoch`, `moteid`, `temperature`, `humidity`, `light`, and `voltage`. Node IDs are preserved
  and mapped to contiguous tensor indices only inside the processed artifact metadata.
- Intel `connectivity.txt` is directed radio reliability data. Treat it as `G_radio`
  evidence; `G_interact` remains a sparse algorithmic graph selected by kNN, radius,
  connectivity threshold/top-k, or hybrid config.
- LWSNDR filenames and headers contain spelling variants such as `Lebelled`, `Tepmrature`,
  and `Temprature`. The loader uses numeric-row parsing and normalized column names rather
  than strict header matching.
- LWSNDR multi-hop is the default labelled event dataset. Single-hop is retained as a sanity
  or ablation subset.
- Indoor Fire schema is parsed opportunistically from CSV. The detection CSV currently
  provides `Sensor_ID`, numeric environment/gas channels, and labels including `fire_label`,
  `anomaly_label`, and `ternary_label`; if these expected labels disappear, Indoor Fire
  should fail gracefully and not block Intel or LWSNDR experiments.
- Current smoke training uses the existing PyTorch model path and adapts config sensor
  dimensions from processed data. These runs validate plumbing, not final model quality.
- Baseline implementations are intentionally smoke-sized and should be expanded before
  final comparison tables.

## Experiment Artifact Discipline

- Smoke artifacts have repeatedly caused confusion in this project class; treat them as
  disposable validation output only.
- Smoke output directories must contain `smoke` and should normally be under
  `runs/_smoke/`. Smoke processed data should normally be under `data/processed/_smoke/`.
- Official long-training outputs must live under `runs/official/` and must include a
  manifest with `paper_eligible: true` before any aggregation into paper tables or figures.
- Official processed datasets must live under `data/processed/official/`.
- The generic configs under `configs/experiments/` now point to official processed paths;
  smoke commands must override `--processed` explicitly.
- Preliminary matrix runs should use `runs/official/_exploratory/` and
  `paper_eligible: false`. These runs validate scheduling, training stability, and runtime
  estimates; they are not final paper results.
- The current real-data official trainer is sufficient for preliminary long-run plumbing:
  reconstruction uses MSE over masked targets, while event tasks use node-level cross entropy.
  It still needs distillation checkpoint wiring and stronger baseline aggregation before final
  paper-quality claims.
- The first exploratory pipeline run verified that preprocessing and 12 GPU-scheduled
  stage jobs can finish cleanly. It used only seed 7, 2 epochs, and 2048 time steps, so it is
  useful for runtime/stability evidence but not for final paper metrics.
