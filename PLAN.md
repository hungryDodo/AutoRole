# PLAN.md

## 2026-08-01 Status

- Current-source board capacity and raw scheduling are now separated by evidence. The 1,015,600 B
  release-edge CMSIS image boots and repeats on node 4 with 448 B minimum stack free, but runs at
  61.50 ms p95. In a frozen four-shape ~320k bracket, three shapes pass 20 ms with an empty mailbox;
  no shape passes after four current-fleet neighbors are present. The fastest empty-mailbox shape
  becomes the slowest full-mailbox shape, so subsequent NAS must jointly screen local and message
  paths rather than optimize width, parameter count or Flash occupancy alone. A follow-up bracket
  with message embedding fixed at 8 closes the first joint loop: all three 235k--269k shapes pass.
  The frozen upward bracket then locates a local boundary: H (`291,007` parameters) passes at
  `18.914/19.026 ms` empty/full p95, while I (`314,303`) first fails at `20.397/20.966 ms` and J
  remains above 21 ms. H is only the largest sampled joint pass, not a global optimum. Stop adding
  capacity points and move retained G/H into a separately frozen trained-quality/QAT comparison.
  These measurements exclude radio airtime and energy; node 3/PPK2 remains a separate power-domain
  diagnostic line.
  The first one-seed screen promotes only G: QAT validation AUPRC is 0.998869 versus compact
  0.982646 and H 0.998085. Its exact node-4 QAT artifact uses 300,416 B Flash and 14,932 B static
  SRAM and passes empty/four-neighbor p95 at 17.974/18.070 ms with 432 B minimum stack free. This
  closes one trained deployment loop but not stability; add only fold-1/seed-13 and
  fold-2/seed-23 quality runs before selecting a validation-median representative. Freeze the
  stability gate before those runs: all three QAT validation AUPRC values must be at least 0.99
  and their mean float-to-QAT gap must be at most 0.01. A failure stops G replication without
  adding seeds; a pass permits only the validation-median checkpoint (lexicographic tie-break) to
  receive one exact resource/board check if it is not already the measured fold-0 artifact.

- The Indoor Fire graph-distance reconstruction gate passes both PM channels, but its approximately
  99.99% RMSE reduction is construction-level plumbing evidence: an upstream node's previous value
  is deliberately aligned with the downstream target. It does not admit a dynamic-role claim. The
  next frozen gate instead asks whether a target-aware dynamic three-of-nine reporter oracle beats
  an exhaustive train-fitted static three-node subset on a group-safe seeded spatial localization
  task. Even a pass admits only a train-fitted local-observation selector gate, not CTDE directly.
- The frozen seeded-spatial Indoor Fire dynamic-K gate is now a negative result. The target-aware
  three-reporter oracle improves validation localization RMSE by 21.69% and wins all four groups,
  but changes its subset in only 10.45% of eligible within-group transitions, below the frozen 20%
  dynamicity requirement. Stop that route without tuning seed, K, field width or threshold and
  advance to the pre-ranked LWSNDR onset/recovery suitability audit.
- The LWSNDR audit is also closed without implementing a formal gate. Its current chronological
  validation/test partitions contain no positive event, and each acquisition contains only one
  event whose full onset-to-recovery support is covered by one fixed reporter (singlehop node 1,
  multihop node 3). A target-aware dynamic K=1 reporter therefore cannot establish state-dependent
  role value over a validation-best static K=1 arm. Retain LWSNDR for static message plumbing and
  cross-acquisition sanity only; do not manufacture groups or retune K/topology. Advance to a
  reset-safe MetroPT-3 causal-view missing-recovery gate.
- The frozen MetroPT-3 gate is also RED. One shared train-fitted masked ridge, a disjoint train-only
  static ranking and an exact two-of-seven causal-lag reporter budget give only 0.00179% static-over-
  local and 0.0000968% target-oracle-over-static macro-RMSE gain; zero of four phases pass and
  within-phase changes are 11/59. Do not tune or launch a selector. The run also exposed a separate
  representation defect: train-constant digital `Oil_level` and `Caudal_impulses` use the generic
  1e-6 z-score floor, so validation zeroes become -1e6 and dominate the all-channel macro metric.
  Preserve the gate as a valid negative result for the current representation, then audit a
  semantics-aware analog/digital normalization contract as data engineering rather than rerunning
  this gate to rescue it.
- MetroPT semantic normalization v1 is now a separate, future-facing data artifact rather than a
  reinterpretation of that RED result. The official PDF name-maps seven analogue and eight binary
  channels; analogue values use February-only p99.9/Q7-aware scaling, while binary 0/1 maps exactly
  to Q0.7 -64/+64 with missing held at numeric zero plus mask zero. The publisher Motor/Oil ordinal
  order and CSV storage order are both bound. Official transform, train split, data shape, source
  hashes and metadata are externally pinned, so direct callers cannot mutate/reseal or downgrade
  the profile. Keep the legacy artifact for its immutable result and use only semantic-v1 for a new
  predeclared task. Validation analogue saturation remains a reported quantization risk; do not tune
  this transform to rescue the old gate.
- The next dynamic-role route is frozen on KAIST rather than another MetroPT reinterpretation.
  Four synchronous native vibration points form a 32-step target-sensor-observation dropout task;
  0 Nm complete files train a shared decoder and local bidder, 2 Nm files are validation only and
  4 Nm remains unopened. Static and local-bid arms use exact K=2 and the same logical forward,
  scalar and common-control counts. A pass requires both information and locally predictable
  routing gains, ten of fifteen file wins, onset/interior non-degradation, schedule change and a
  noncausal shuffle attribution check. It still permits only one Q7-parity gate before CTDE and
  cannot establish whole-node failure, measured-energy equality or deployed int8 execution.
- That KAIST gate is now a valid negative result. Train-static K=2 is 1.887% worse than the fixed-
  history local baseline; the allowed-local bidder recovers only 0.800% versus static and remains
  1.072% worse than local. It changes pair on 76.46% of steps and wins 10/15 files, but a noncausal
  state shuffle retains 98.85% of its small gain, failing attribution. Stop without tuning. Before
  another real-data task, use one frozen controlled switched-reliability benchmark to separate
  absent task dynamicity from a bidder-mechanism defect; keep it explicitly synthetic.
- The controlled benchmark is now frozen but its formal validation namespace remains unopened.
  Five nodes rotate one live target and four candidate reporters under hidden two-good/two-bad
  link states. All routed arms share four delayed heartbeat/ACK opportunities, exact K=2 payload
  attempts and one decoder; their actual selector compute is deliberately reported as unequal.
  A train-only privileged link-logit teacher may supervise the shared bidder, but execution sees
  only prior ACK and local sensor history. The design-spike namespace is discarded plumbing, test
  IDs 80--95 fail before RNG construction, and selection hashes exclude delivery outcomes. Pass
  would establish only a synthetic causal-routing mechanism and admit Q7 bidder parity before a
  separately frozen Indoor Fire gate; it cannot establish task credit, CTDE, energy or deployment.
- That controlled benchmark is now a valid negative result and its v1 route is closed. The hidden-
  regime oracle improves the best reference by only 10.89%, below the frozen 15% generator-headroom
  gate; causal EWMA and the learned bidder improve by 4.74% and 4.84%, below 10% and 8%, and their
  eight-step switch-window gains are 0.42% and -0.06%. Learned wins 10/16 rather than 12. A state
  shuffle reverses the small learned gain, so allowed local state is attributable, but attribution
  cannot rescue insufficient headroom or performance. Do not change probabilities, dwell, IDs,
  model, threshold or seed, do not rerun v1, and do not enter Q7 parity or the Indoor Fire pass
  action. Rank a genuinely new task/data route rather than repairing this completed experiment.
- The next real-data route is OPPORTUNITY rather than another reinterpretation of a closed gate.
  Its official UCI archive supplies five native upper-body IMUs, not virtual copies, and is now
  bound by archive size/hash, exact column/label schema and a subject/run-disjoint processed
  fingerprint. Every run is a declared recurrent reset. The first experiment is only a frozen
  target-aware exact-K2 task-information upper bound on S3; S4 remains unopened. It must call the
  official-data validator and fail closed on source, split, actor-column or run-boundary drift.
  Passing may admit one local-observation selector gate, not CTDE, QAT, radio, energy or deployment.
- The OPPORTUNITY gate is now frozen immediately before its one allowed S3 execution. A phase-gated
  archive reader keeps design/prepare on S1/S2 and excludes S4 from every gate allowlist. Strict
  same-run-name OOF class weighting fits only ten non-held groups; the final model and uniform OOF
  scoring use all-S1/S2 train weights. The frozen train artifact contains 7,175 windows and 251,125
  rows and is externally bound by both artifact and manifest-file hashes. A 256-shift run-local
  label null controls the same six-pair target-aware selection optimism. Treat 6 runs x 5 targets as
  correlated coverage, not 30 replicates, and the null as a seeded diagnostic, not a p-value. The
  single S3 execution is permitted only after this code and binding are committed, pushed and
  independently rechecked; S4 remains unopened regardless of PASS or RED.
- The single frozen OPPORTUNITY S3 execution is now a valid positive task-information result. The
  target-aware exact-K2 oracle reduces the best train-frozen reference loss by 17.64%, wins all
  30 correlated run-target coverage cells, changes pair on 9,696/16,885 eligible adjacent windows,
  and exceeds the 256-shift diagnostic p95 by 24.94 percentage points. This admits exactly one
  local-observation selector feasibility gate. It does not establish that such a selector is
  realizable, nor CTDE, learned roles, physical radio topology, int8 parity, latency or energy.
  S4 remains unopened. Freeze the downstream selector protocol from S1/S2-only evidence before any
  further outcome access; do not reinterpret or rerun this completed upper-bound gate.
- The one admitted S1/S2 local-selector gate is now a valid negative. Train-static loss is
  `0.0425857`; the shared additive scalar bidder is worse at `0.0440970` (`-3.5487%` gain), with
  only 4/60 correlated cell wins and no run or outer-fold wins. The target-aware oracle still gains
  `16.1198%` and the learned schedule changes 50.60% of eligible times, so the failure is not absence
  of counterfactual headroom or switching. It closes only the v1 independent-score/additive-pair
  decomposition. Do not tune, rerun, reuse S3 or open S4. Any successor must use a new frozen
  causal representation and justify its additional target-side compute/control budget first.
- The only approved successor is one post-v1 S1/S2 static-anchored residual gate. It freezes a
  target/pair bias from each outer fold's ten-group nested-OOF macro losses, subtracts that bias from
  teacher utilities, uses teacher-specific eight-group class weights, and evaluates all six
  `bias+bid_left+bid_right` scores. Zero residual must equal train-static; identity and clock share
  the same bias; the frozen v1 scorer remains an exact differential ablation. Communication stays
  at four bids and K=2, while 30 constants and six target-side edge evaluations are newly charged.
  Any original threshold failure kills the full residual family without tuning or S3/S4 access.
- That static-anchored residual gate is now a valid negative. It improves the frozen v1 ablation by
  1.2922 percentage points but remains 2.2565% worse than train-static, wins 9/60 cells and no run
  or fold, and recovers negative oracle headroom despite a 51.93% pair-change rate. Preserve the
  16.12% oracle gain as task-information evidence, but stop the full additive scalar residual
  family without tuning, S3 reuse, S4 access or Q7/deployment escalation. A bilinear interaction
  model would be a separately budgeted route, not a v2 retry.
- The active PPK2 fixture is bound to node 3/probe `001050299869`. The user has reconfirmed the
  D0--D7 wiring is correct, but the last short preflight still saw D0 constant high and D1--D7
  constant low. Long capture therefore remains fail-closed while the agent audits GPIO, pin-map,
  channel/threshold and decoder semantics; there is no open human rewiring action. Without a
  multimeter, SB40 is operator-declared open and only functionally supported by bounded
  current/UART/SWD evidence; no open-circuit resistance or calibrated absolute energy is claimed.
- The 5--30 node fleet path now has a transport-independent execution controller above the existing
  planner/simulator. It performs pre-rollout and per-batch runtime attestation, defaults uncertain
  transfer failures to rollback, quarantines partial confirmation and requires hash-bound hardware
  authority. No real OpenOCD/USB/BLE/Mesh adapter or execution CLI is enabled, so physical OTA/DFU
  remains an acceptance gate.
- Deployable profiling keeps linked Flash, linked static SRAM reservations, planner activation
  peak/arena, kernel scratch and measured stack high-water as separate quantities. Board runtime
  joins re-derive STEP count, neighbor histogram, latency and stack usage from a hash-bound raw
  trace and bind the artifact, HEX, graph, kernel/tile/batch, board and schedule. Provisional
  energy/runtime can only be diagnostics and cannot enter measured Pareto axes. Quality dominance
  is likewise re-derived from hash-bound QAT evaluation/manifests and rejoined to the exact resource
  shape/contract; measured axes additionally require firmware built from one of those exact QAT
  checkpoints. A combined `peak_sram_bytes` remains unset until other dynamic high-water evidence is
  complete.
- Joint synthetic graph propagation now supplies a source-safe neighbor-dependent reconstruction
  entry task. Three deployable-head seeds improve over forced local-only, and a matched
  float/PTQ/QAT control shows QAT recovers 59.39% of PTQ RMSE loss but remains 21.09% behind float.
  A task-scale-2 Q7 extension improves all three seeds, recovers 82.04% of PTQ loss and leaves a
  9.33% mean float gap. The median endpoint is exact across QAT, Python integer and production C++,
  and links in scalar and CMSIS Zephyr profiles. This closes arithmetic/deployability plumbing,
  not physical graph, calibrated board energy, CTDE convergence or lossless-quantization claims.
- Phase 0--2 closure is reproducible with the locked `uv` environment, Python/C++ integer goldens,
  Zephyr 3.7 builds and five verified nRF52840 targets.
- Phase 3 exploratory interfaces are in place for staged teacher/student/AutoRole/QAT training,
  direct and latent IPPO/centralized-critic replay PPO, temporal multitask pretraining, virtual
  graphs and resource-aware architecture screening. Five independent marker-v2 PPK2 captures and
  an energy-penalized five-seed replay probe now close the provisional measurement-to-training
  loop; both remain `paper_eligible: false`.
- Real, seeded-virtual and whole-episode hybrid topology regimes now preserve graph provenance,
  held-out families and hop-by-payload accounting. A three-seed Intel probe exercises all three;
  it is an exploratory interface result, not convergence evidence. The hashed 12-update
  episode-hybrid validation pass selects direct/every-step; its single locked test falls from
  median validation AUPRC 0.5635 to 0.2760. Freezing a validation-selected threshold raises test F1
  from zero to 0.291 but does not close the validation F1 0.597 gap. The next step is a
  train/validation source-shift diagnosis and true conditional actor execution, not a larger
  coefficient sweep. The repeated-batch operator image is buildable. The SB40-open P22 fixture
  completed one onboard-J-Link program/verify while PPK2 powered the target, but SWD did not
  reconnect after a later target-power cycle. Physical operator-energy capture therefore remains
  blocked on that reconnect defect or an independently powered external debug path, not on model
  compilation.
- MetroPT-3 now has a reset-safe online causal-view backend: an eight-node 64-step window uses
  61,440 B for `x+mask` instead of materializing an estimated 1.456 GB full virtual tensor. This
  enables bounded multitask/RL experiments; disk-streaming the source NPZ remains separate work.
- The staged resolver now forces teacher/student/AutoRole to float even when the deployment config
  enters in QAT mode; the former `0.93721/0.95506` aggregate was stage-polluted and is invalid.
  QAT now selects the earliest best validation checkpoint under a common 24-epoch cap. Across
  three folds by three seeds, the selected compact/deep-4/wide Pareto points reach validation AUPRC
  `0.98648 +/- 0.01214`, `0.99291 +/- 0.01118` and `0.99783 +/- 0.00211`. Their current-source
  CMSIS tile-16/message-batch-2 builds use 35,236/130,788/131,268 B Flash and
  14,092/14,412/14,540 B static SRAM. Median checkpoints pass integer parity and exact Zephyr
  builds. A 12-shape multi-axis screen also brackets the 32 KiB-release boundary near 985k
  parameters; this remains build-only, not board stability or global architecture optimality.
- Upstream validation selection is not a universal improvement: it lowers compact QAT validation
  AUPRC to `0.98195`, while improving wide to `0.99783` and deep-4 to `0.99291`. The official
  scheduler therefore defaults upstream stages to `final`, keeps QAT `best_val`, and exposes
  upstream `best_val` as an explicit architecture-search axis. A bounded 48-epoch extension of only
  the three cap-hitting runs leaves deep-3 dominated and does not change the three-point Pareto set.
- BLE MCUmgr/SMP is an explicit non-production OTA profile, absent from default images. It links at
  166,208 B Flash / 36,336 B static SRAM versus 29,816 B / 13,516 B without OTA; MCUboot is a
  separate 32,642 B / 22,592 B image. Upload, authentication, confirmation, rollback,
  interruption recovery and OTA power remain hardware acceptance gates.

## Phase 0: Server Validation

Goal: verify that the fresh AutoRole-Tiny tree can be installed, tested, simulated, trained
briefly, and exported on the current server.

Docker validation in this phase is static only: keep the Dockerfile and compose file
present and internally consistent, but do not rebuild the image while already working
inside the project container. Paper validation is source/content oriented; final LaTeX
compilation happens in Overleaf.

Smoke commands:

```bash
uv sync --frozen
make smoke
uv run python scripts/train_stage1_teacher.py --config configs/default.yaml --epochs 1
uv run python scripts/train_stage2_student.py --config configs/default.yaml --epochs 1
uv run python scripts/train_stage3_roles.py --config configs/default.yaml --epochs 1
uv run python scripts/export_int8.py --config configs/default.yaml --checkpoint outputs/stage3_roles.pt --out firmware/nrf52840/generated/weights_autorole.h
```

## Phase 1: Dataset Adapter Validation

- Check Intel Lab and LWSNDR preparation scripts.
- Confirm clear failure messages when raw external data is unavailable.
- Add small fixture tests before relying on real datasets.

## Phase 2: Firmware Bring-Up

- Install or document Zephyr/nRF Connect SDK.
- Build `firmware/nrf52840` for the selected board.
- Use Zephyr RTOS threads and message queues for sensor/replay, inference, radio transport,
  and role scheduler responsibilities.
- Add firmware parity tests against exported int8 weights.
- Add activation calibration to the int8 export path before hardware accuracy claims.
- Replace the first Q7 firmware requantization approximation with calibrated per-layer
  requantization once representative real data is available.

Firmware smoke commands:

```bash
python -m compileall -q src scripts
pytest -q
python scripts/calibrate_int8.py --config configs/default.yaml --steps 2 --out /tmp/autorole_activation_scales.h --json-out /tmp/autorole_activation_scales.json
g++ -std=c++17 -Ifirmware/nrf52840/include -Ifirmware/nrf52840/generated -fsyntax-only firmware/nrf52840/src/int8_nn.cpp firmware/nrf52840/src/mailbox.cpp firmware/nrf52840/src/roles.cpp firmware/nrf52840/src/debug.cpp
uv run python scripts/hardware/board_farm.py discover

export ZEPHYR_BASE="$HOME/.cache/autorole/zephyrproject-3.7/zephyr"
export ZEPHYR_SDK_INSTALL_DIR="$HOME/.cache/autorole/zephyr-sdk-0.16.8"
export ZEPHYR_TOOLCHAIN_VARIANT=zephyr
export PATH="$HOME/.cache/autorole/zephyr-sdk-0.16.8/sysroots/x86_64-pokysdk-linux/usr/bin:$PATH"
west -z "$ZEPHYR_BASE" build -p always -b nrf52840dk/nrf52840 firmware/nrf52840 --build-dir /tmp/autorole_nrf52840_build -- -DAUTOROLE_NODE_ID=1 -DAUTOROLE_DEBUG_LEDS=0 -DAUTOROLE_TELEMETRY=0
```

## Phase 3: Experimental Runs

- Keep smoke artifacts under `data/processed/_smoke/` and `runs/_smoke/`; delete them after
  validation and never use them for paper statistics.
- Prepare official processed datasets under `data/processed/official/`.
- Run the first paper-quality matrix from `configs/official_runs.yaml` under
  `runs/official/<task>/<method>/seed_<seed>/`.
- Use `scripts/run_official_pipeline.py` for automated preprocessing and multi-GPU
  stage scheduling.
- Require `run_manifest.json` with `paper_eligible: true` before a result can feed paper
  figures or tables.
- Train teacher, decentralized student, and role-gated student on selected tasks.
- Structure the training curriculum as composable stages rather than one monolithic objective:
  masked reconstruction/next-step prediction, graph aggregation and missing-information recovery,
  supervised event detection/localization, then CTDE role/resource control. Permit joint fine-tuning
  only after each parent checkpoint and split provenance passes its gate.
- Treat dataset topology as an explicit mode: registered physical geometry/connectivity, seeded
  virtual views/graphs, or hybrid graphs whose physical and simulated edges are separately tagged.
  Hold out source groups, time ranges and graph families; never let virtual views of one source
  window cross train/validation/test.
- Charge realized sensing, compute, payload and communication actions using measured profiles.
  Multi-hop information may train useful representations, but every forwarded byte/hop and role
  transition must remain observable and penalizable rather than being free critic-only context.
- Compare against local-only, consensus, graph interpolation, fixed duty-cycle, and
  LEACH-like baselines.
- Generate plots for task quality, communication, energy, robustness, and role dynamics.

## Phase 4: Resource/Quality Selection

- Use exact exported parameter bytes, linked Flash sections, whole-firmware static SRAM, model
  workspace, runtime stack high-water and board p50/p95 latency as separate axes.
- Screen MLP/linear, deep-narrow recurrent, causal Conv1D/depthwise and role-conditioned
  adapter/head candidates; implement MCU int8 kernels only for candidates that survive host/task
  screening.
- Export an operator-level compute graph and statically schedule tensor lifetimes, aliases,
  in-place eligibility, tile/chunk scratch and residual/multi-head joins. Calibrate predicted peak
  SRAM separately against the linker map, thread-stack high-water and board runtime; none is a
  substitute for the others.
- Make conditional execution real: skipped message/task/adapter heads must avoid their kernels and
  memory traffic in Python integer reference and C++ firmware, with exact QAT/export golden parity.
- Profile scalar, DSP and CMSIS-NN kernels plus tile/chunk candidates by energy as well as latency.
  Weight staging is optional and retained only when measured reuse offsets the extra Flash/SRAM
  traffic; current Flash-resident dense weights do not require wholesale SRAM loading.
- Retain a Pareto set with explicit release margins. A physical-Flash edge probe is capacity
  evidence only and cannot be selected as a release model without code/radio/bootloader margin.

## Phase 5: Physical Acceptance

- Re-run uniform five-board line/star/ring/mesh/random and fault scenarios for every retained
  firmware candidate, with mailbox clearing and all-node readiness.
- After safe PPK2 wiring, require known-load and idle controls, lossless raw words, counter and
  digital-marker validation, then add absolute and idle-subtracted energy to the Pareto table.
  Start with three independent power cycles; extend to five only when variance, a close decision
  boundary or a paper protocol justifies the extra long captures.
- Evaluate direct radio only when the protocol/PHY changes candidate ordering; USB relay remains the
  controllable topology backend and is not direct-radio evidence.
