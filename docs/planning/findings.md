# Findings

## 2026-08-12 Nonzero Gradients Do Not Prove An Architecture Has No Redundant Parameters

- A model can give every scalar a finite nonzero gradient while still containing an exact
  parameter nullspace. Repeating message columns makes two key-weight columns observable only
  through their sum, so equal-and-opposite perturbations leave every downstream value unchanged.
- Executable NAS candidates therefore need both participation tests and cancellation/rank attacks.
  The N0 set-message family now uses bounded Chebyshev basis functions whose sampled lift has full
  column rank at every frozen tier; old repeated-column perturbations change a multi-step output
  signature instead of silently cancelling.
- Mailbox identity is part of the model contract, not incidental metadata. Valid sender IDs are
  exact int64, nonnegative and unique per node; invalid slots use exactly `-1`. This lets later
  fixed-topology and fault experiments distinguish missing delivery from duplicate or fabricated
  neighbor evidence without making the physical topology dynamic.

## 2026-08-12 Software Exploration Does Not Require Interactive Approval

- Reversible exploratory software runs may proceed unattended when inputs, code/config identities,
  seeds, budgets and output paths are recorded, outputs are isolated/create-once, and failures are
  retained. This includes bounded NAS screens, training pilots and simulator/MARL experiments.
- An approval artifact is an experiment-integrity lock, not a request for a human to click every
  run. It prevents outcome-aware protocol drift and accidental one-shot execution. Stronger human
  gates remain appropriate for consequential sealed-data access and unsafe or irreversible
  hardware actions such as recover, mass erase, uncontrolled flashing or uncertain power wiring.
- Exploratory authorization does not upgrade the evidence class. Provisional software cost units,
  virtual radio graphs and uncalibrated energy coefficients remain engineering diagnostics until
  later board/radio/power acceptance replaces them with bound measurements.

## 2026-08-12 Foundation Transfer Needs A Held-Out Target Domain

- Training a shared parent on UCI, Indoor and Intel and then fine-tuning back on one of those same
  anchors tests multi-domain curriculum or warm-starting, not held-out cross-dataset inheritance.
- The primary transfer comparison must leave the target anchor out of the parent, then compare
  scratch, frozen-parent and fine-tuned-parent under matched seeds, update budgets and task heads.
  Negative transfer is a valid result and must be reported per target rather than averaged away.
- Dataset-specific adapters, normalization, heads and labels remain outside the shared core. Fixed
  policy graphs also remain dataset-specific; UCI/Indoor virtual graphs cannot be called native or
  physical, and Intel's coordinate graph is not a measured radio graph.

## 2026-08-12 Exact Parameter Rosters Are Not Executable NAS Candidates

- A closed-form parameter count does not establish forward semantics, gradient flow, activation or
  scratch memory, operator/export support, latency or task quality. The N0 twelve-entry registry is
  therefore only the candidate roster until each family has a tested model implementation whose
  actual shared-core parameter count matches the frozen entry exactly.
- Architecture filtering must first reject nonfinite, mask/state/permutation-invalid or runtime-
  infeasible operators. Quality training follows only for survivors, and constrained MARL follows
  representation selection. Joint NAS+MARL would confound architecture, transfer and credit
  assignment and is not the active route.

## 2026-08-12 Intel Gate-Only Credit Does Not Ground Continuous Roles

- A complete short-budget Intel matrix shows that optimization can improve its own replay reward
  without establishing the desired held task behavior. Every learned gate arm was beaten on both
  held AUPRC and reward by the all-on intervention, so an apparently improving PPO return is not a
  sufficient role-learning criterion.
- The provisional resource coefficient produced a clear action response for IPPO but almost none
  for the centralized-critic MAPPO-like arms. This is useful interface evidence: the cost signal is
  connected, yet the optimizer/credit path is algorithm-dependent and must be tested per method.
  It cannot be assumed that adding an energy term automatically enforces a useful constraint.
- Latent shuffle changed reward negligibly and latent-vs-direct directions reversed across cost and
  critic modes. Continuous representation remains a candidate interface, not a learned semantic
  role. The next method matrix needs all-on, no-role and parameter-matched controls, task-aligned
  constrained objectives, explicit dual variables and intervention gates before any larger run.
- Static ring replay does not test dynamic neighbors, held-out line topology or multi-hop routing.
  The physical/policy graph remains fixed; future robustness varies availability and realized
  delivery costs while preserving the preregistered graph and deterministic paths.

## 2026-08-11 Skill Failures

- The repository-mandated `superpowers` and `planning-with-files` skill paths are absent. The
  research-engineering helper also could not start through its documented `python` command because
  this environment exposes only `python3`. This software-only orchestration task continues under
  the loaded research-engineering procedure; no hardware path is invoked.

## 2026-08-11 Read-Only BLE SMP Attestation Boundary

- A standard image-list response is insufficient for a real OTA preflight. Accepted evidence must
  join the stable BlueZ controller/peer identity, bonded/authenticated/encrypted connection, device
  UID, active slot, confirmed flag, MCUboot digest and monotonic boot epoch under a fresh challenge;
  the manifest, response, external tool and parsing sources are separate hash-bound identities.
- Credential material does not belong in a fleet or attestation manifest. The contract stores only
  a restricted credential reference and passes that reference to a future bound tool; strict
  manifest fields reject inline password/passkey/token/key additions.
- The current `prj_ota.conf` has `CONFIG_BT_SMP=n` and firmware exposes no UID/boot-epoch management
  endpoint. A compatible external mcumgr JSON tool is also absent. Therefore live attestation must
  fail before subprocess/Bluetooth I/O; enabling the endpoint constant requires a reviewed firmware
  and tool change, not a manifest assertion.
- Parser success is not HIL. Replay files, fake responses and injected subprocesses always retain
  `real_hil=false` and a no-hardware evidence class. This slice proves adapter/parser behavior only
  and does not authorize upload, reset, test boot, confirmation, OTA execution or a production BLE
  profile.
- Independent REVISE exposed two post-hoc checks that were not resource bounds: CLI replay used
  `read_bytes()`, and live subprocess capture could allocate all stdout before parser rejection.
  Both paths now stop reading at 64 KiB+1; live stderr is discarded rather than captured.
- Hashing an executable pathname before `Popen` does not bind the executed bytes. Live execution
  now retains the hashed no-follow descriptor, invokes `/proc/self/fd/N`, and compares descriptor
  plus named-path stat/hash after exit. Unlink/replacement changes are fatal even when stdout is a
  syntactically valid attestation response.
- Credential references are capability identifiers, not URLs. Allow only an approved scheme and
  opaque `[A-Za-z0-9._-]` key ID with no path/query/fragment or sensitive material terminology.

## 2026-08-11 Wired-Service Orchestration Boundary

- The current-contract five-node wired-service module is deliberately a pure planner plus injected
  execution seam. Its CLI has no execute option, so a dry plan cannot discover devices or reach
  serial, OpenOCD, PPK2, power or network code. A future concrete adapter needs separate explicit
  hardware authority and physical acceptance evidence.
- Program/verify observations are bound to node/probe/HEX and are insufficient until a fresh parsed
  BOOT matches the expected runtime contract. Any action, identity or BOOT failure stops later work;
  node-3 shutdown is still attempted. This only closes a software composition gap: it is neither
  unattended five-cycle acceptance nor five-board current-contract runtime, calibrated energy,
  radio, OTA/DFU, G4, G5 or G6 evidence.
- A complete BOOT join must compare every canonical field, including cadence, state depth, identity
  signalling and all reported scratch/workspace totals; retaining only fields convenient to a
  latency profiler lets a different current-contract image pass. An injected adapter supplies no
  mutation attestation, so its report must use unknown/null rather than claim no mutation occurred.

## 2026-08-11 Closed Experiment Dry-Run Boundary

- A historical experiment contract cannot be made current by replacing its source hashes after a
  foundational runtime change. The soft-ranking v2 negative result remains retained historical
  evidence, while its source lineage is invalid for reuse on the current tree.
- A current-tree smoke for a closed route must be a separate non-executable lifecycle plan. It may
  validate current source and historical contract identity, but it must not open the declared
  validation data, model checkpoint, energy profile or historical result, run parity/rollout code,
  or imply that the closed experiment is executable.
- `write_free` and `data_free` are separate properties. This repair tests both: no requested output
  appears, and the exact frozen plan succeeds when every experiment-artifact reader and runtime
  parity entry point is replaced by a failing sentinel.
- A self-hashing CLI needs one explicit cycle-breaking rule. The current canonical digest replaces
  only `lineage.source_sha256["scripts/probe_reconstruction_soft_ranking.py"]` with a fixed
  sentinel. The real script hash remains mandatory and is checked separately; no data, checkpoint,
  profile, lifecycle, budget, retention or unknown field is excluded from the canonical pin.

## 2026-08-11 Compact Evidence Registry Boundary

- Evidence outcome, retention, local availability and paper eligibility are independent axes. A
  `valid` record can be locally unavailable; a tracked provisional profile remains non-paper; and
  an invalid or negative result stays registered rather than being deleted or silently relabelled.
- The six initial records are externally pinned from the mutable JSON/schema by code-side semantic
  digests and must remain the exact registry prefix. This closes seed deletion, in-place downgrade
  and claim/retention rewriting. A later conclusion must append a new ID and use an allowed
  supersession edge; valid/negative may only be invalidated, provisional may resolve to
  valid/negative/invalid, and invalid is terminal.
- Default validation does not open artifacts. Explicit `--check-local` is the path that hashes
  referenced files and checks Git tracked/ignored status; it reports `missing`, `hash_mismatch` and
  `present_hash_verified` separately. Presence, matching bytes and Git retention are separate
  booleans and never alter claim scope or paper status.
- The initial registry is compact governance metadata, not an artifact archive. Local ignored
  OPPORTUNITY selector paths are not fresh-clone promises; the tracked compact information-gate
  report and provisional energy profile are fresh-clone records. The Exact-G resource report with
  no known retained path is metadata-only/external-required, and the deleted invalid raw trace is
  non-recoverable.
- No source-report snapshot was recoverable from existing compact metadata without inspecting
  report members. Schema v1 therefore records this binding as explicitly null, requires the
  `source_report_snapshot_bound` denial and rejects invented hashes. It also rejects every paper
  status except `not_assessed`; later source binding or paper authority needs a separately reviewed
  schema/policy version.
- The registry authorizes evidence governance only. It does not guarantee local/external artifact
  availability, paper eligibility, scientific correctness, or tamper resistance against a reviewer
  deliberately changing both code-side pins and records in the same accepted patch. Newly appended
  non-seed entries are protected operationally by create-once locking and review, not by an external
  signature service.

## 2026-08-10 Pair-Interaction Optimizer Boundary

- A random nonconvex optimizer would make a RED result ambiguous. The frozen v3 fit therefore
  starts from a supervised train-only spectral subspace and an exact tiny interaction ridge before
  applying a fixed refinement budget. Zero interaction is an explicit candidate, so optimization
  can never make the selected train objective worse than the static anchor.
- The shared two-dimensional embedding still has scale/rotation non-identifiability, but only the
  folded runtime weight matrix and symmetric interaction matrices enter schedules and hashes.
  Determinism is scoped to the source-bound NumPy/CPU/float64 environment; later lifecycle evidence
  must bind NumPy and `uv.lock` rather than claiming platform-independent floating-point bytes.
- Inner-teacher labels may supervise their own residual utility, but their decoder and class
  weights must exclude both the outer-held run name and the teacher run name. Replacing those with
  all-ten/all-twelve-group weights would leak held distribution into the selector and invalidate
  the nested result even if the final score looked better.
- Synthetic recovery proves the estimator can learn a clean rank-two pair interaction; it does not
  prove the real 62-value local summary is observable or useful. The formal unchanged S1/S2 gate
  remains the falsifier. A failure closes this last OPPORTUNITY selector route without changing
  dimension, seed, optimizer, ridge or thresholds; a pass still would not establish MARL, int8,
  board execution or energy benefit.

## 2026-08-10 Final-Goal Claim Boundary

- “The firmware produces a continuous role latent” and “learned continuous roles improve the group
  task” are different claims. The former is supported by five-dimensional Q7 state/action, exact
  Python/C++ execution and five-board runtime. The latter still lacks a locally realizable policy
  that beats a matched static baseline on a state-dependent real task.
- The current training algorithm is MAPPO-like gate-only PPO: the actor is recurrent and local, the
  training critic is global but feed-forward, and task/message content is largely frozen. Call it a
  CTDE/MARL candidate, not canonical RMAPPO or an end-to-end learned communication policy.
- A target-aware validation oracle proves available task information, not decentralized
  observability. OPPORTUNITY has 16.12% pair-dependent headroom, yet two different additive local
  selectors lose to static. The next hypothesis must change the pair-interaction representation,
  not add PPO epochs, energy coefficients or another additive width sweep.
- A learned schedule that changes often is not evidence of useful roles. Likewise, successful
  message loss, delayed delivery, disconnect/recovery and mailbox cleanup prove systems plumbing,
  not maintained task quality or learned recovery. Robustness results must report both fault
  mechanism and task degradation/recovery relative to matched static/local controls.
- Five boards running the same trained image and host-relayed topologies prove homogeneous MCU
  execution and decentralized actor inputs. They do not yet prove that the physical swarm beats a
  single node, that RF transport is autonomous, or that all five represent independent data nodes.
- The strongest defensible contribution today is the end-to-end systems substrate: source-bound
  staged/QAT training, exact integer export, continuous role-action execution, resource-aware
  kernels, repeatable five-board deployment, fault-capable relay and measured energy feedback. A
  dynamic-role superiority claim remains conditional on the C2--C5 evidence ladder in
  `current_task.md`.
- Closest-work positioning remains bounded by the existing MAPPO/ROMA/RODE/LDSA/ATOC/DCC and
  ETCNet/IMAC/SchedNet snapshot in `docs/ctde_training.md`. Absence of an updated collision search
  is not novelty evidence; no new algorithmic novelty claim is authorized by this audit.
- A symmetric two-dimensional bilinear pair score is the smallest current representation that
  breaks the additive identity shared by v1/v2 while keeping reporter computation local. It raises
  the control payload from four to eight scalars and adds six target-side edge evaluations; any
  later benefit must be compared under that honest budget rather than called free role switching.
- Expressivity is only a prerequisite. The design module can represent non-additive synergy, but it
  does not show that the frozen 64-step local summary identifies the useful pair, that a stable
  nested optimizer exists, or that the representation generalizes. Those are separate falsifiers
  that must be fixed before data execution; failing any one ends the route without a dimension or
  optimizer sweep.

## 2026-08-10 Exact-G CMSIS Tile Energy Boundary

- With exact weights, batch 2 and output tile as the only changed implementation variable, tile
  4/16/64 consumes `384.333/292.572/269.553 uJ/op`. The corresponding active durations are
  `24.246/17.683/16.155 ms`; power rises slightly with tile size, but shorter time again dominates
  energy. Tile 64 is the preferred exact-G execution point when 512 B accumulator scratch is
  affordable.
- Tile 4 is not “free” capacity merely because it minimizes accumulator scratch: saving 96 B versus
  tile 16 costs 31.36% more energy and 37.11% more active time. Tile 16 remains a middle SRAM-energy
  trade point, while tile 64 spends another 384 B for 7.87% less energy. These are Pareto tradeoffs,
  not a universal optimum.
- The runs are one physical cycle each and `Calibrated=0`. Their large within-fixture separation is
  sufficient for the next engineering choice, not for a paper-grade absolute-current or population
  claim. Reporter clipping in tile 64 is rejected; only complete sentinel/scout/relay batches enter
  the three-way mean.

## 2026-08-10 Exact-G Kernel Comparison Boundary

- The canonical deployment name is `direct_smlad_q7`, not the older `direct_dsp` search label.
  Power-build contracts must derive the former from the resource report and keep
  `cmsis_output_tile=null` for scalar/direct; silently inventing a tile would misstate the image.
- Direct SMLAD uses CMSIS support headers for packed Cortex-M helpers even when the CMSIS-NN kernel
  is disabled. Therefore its Zephyr build needs `cmsis_nn.conf`, but its runtime evidence must still
  identify `AUTOROLE_USE_CMSIS_NN=0` and `AUTOROLE_USE_DIRECT_DSP=1`.
- Exact 0-LSB host parity makes scalar/direct/CMSIS energy and latency comparable for the same
  weights and inputs; it does not predict which is most efficient on Cortex-M4. The 2.4--2.5 KiB
  CMSIS Flash overhead and 128 B accumulator are justified only if board time or energy improves.
  One scalar and one direct capture are distinct-kernel measurements, not extra statistical
  repeats. All remain factory-uncalibrated and cannot support an absolute paper-energy claim.
- A recover inside an active PPK window can legitimately produce a complete old-firmware marker
  gate before the programmed image starts. Choosing the last framed gate is safe only when a
  colocated service record proves exact program/verify success and matches the capture-bound
  manifest/HEX. An unbound or failed service record must never authorize prefix removal.
- The original 160 s scalar window was one role boundary short: scalar operator batches stretched
  the five nominal 30 s roles beyond the CMSIS capture envelope. This is a coverage failure, not an
  energy result. The v2 kernel-comparison window is 170 s; the invalid v1 trace is hash-recorded and
  removed rather than accumulated.
- The measured energy ordering is not the same as the active-power ordering. CMSIS has the highest
  incremental active power (~16.55 mW versus 15.13 direct and 14.01 scalar), yet its ~17.7 ms
  duration is short enough to use 42.72% less energy than direct and 58.98% less than scalar.
  Therefore kernel decisions must use measured energy, not latency or power alone.
- Direct SMLAD is a useful zero-scratch baseline and saves 28.39% energy versus scalar, but the
  exact-G data do not justify trading away CMSIS for 128 B SRAM or ~2.5 KiB Flash. CMSIS remains the
  deployable kernel unless a later tile/message-batch screen produces a better role-matched point.
- Tile 4/16/64 have identical exact-G weights and essentially identical Flash, while accumulator
  scratch scales 32/128/512 B. This isolates a meaningful SRAM-versus-energy axis. By contrast, a
  one-neighbor marker cannot identify message-batch-2 weight reuse; use the existing four-neighbor
  timing result for that axis instead of spending PPK captures on an uninformative comparison.

## 2026-08-10 Exact-Model Power Manifest Boundary

- A power-profile HEX hash alone does not show which model or kernel it measures. The exact-model
  path must bind the source resource report, unique artifact identity, QAT checkpoint, exported
  weights header and kernel/tile/batch; otherwise a successful marker trace could be relabeled as
  trained G evidence.
- Power-profile CMake previously accepted an external generated directory but did not expose the
  release kernel definitions. Exact G now compiles with the same CMSIS tile-16/message-batch-2
  contract. The standalone marker application has lower RTOS overhead than the full fleet image,
  so its 290,214 B Flash and 8,832 B static SRAM cannot replace the full-firmware 300,416 B/
  14,932 B resource report.
- The resource-bound marker image is ready for a separately frozen provisional board capture, but
  build success is not authorization to actuate hardware or an energy result. Calibration remains
  false and one exact-G capture would still be diagnostic rather than paper-grade.
- The working service pattern is concurrent rather than sequential: PPK2 must keep draining its
  100 ksample/s stream while OpenOCD performs the exact serial-targeted recover/program/verify.
  Starting the programmer before a reader, or pausing the reader while flashing, can overflow the
  USB stream and invalidate both current and marker alignment. The bounded executor therefore owns
  both processes and forces VOUT off before and after every success/failure path.
- Host OpenOCD cannot access the SEGGER USB nodes because they enumerate `root:root` without a
  user ACL; this is independent of the already-correct `dialout` serial permission. The first
  exact-G attempt therefore failed before target access with `LIBUSB_ERROR_ACCESS`, terminated the
  capture and shut VOUT off. The frozen replacement runs only OpenOCD in an already-local
  privileged container with the tool and HEX mounted read-only; PPK capture/artifacts remain owned
  by the invoking human user.
- A closed D0 edge alone is not proof that the firmware completed its schedule: target power-off
  also pulls D0 low. Exact G stretched each 256-inference burst enough that the 160 s window ended
  during reporter inference. The analyzer must therefore reject every boundary-clipped operator
  derivation independently; valid sentinel/scout/relay batches remain usable, while the truncated
  reporter inference is never averaged into the profile.
- The exact trained G compute term is roughly 30x the historical small-marker coefficient
  (`292.33` versus `9.76 uJ/op`), while sensing/message/mailbox remain sub-uJ. This changes the
  normalized reward geometry so compute dominates. The 31.23% same-seed smoke response is expected
  directional evidence, not proof that the learned task/communication trade-off is correct; radio
  airtime, role-update and task-head skip costs remain zero/unmeasured by contract.

## 2026-08-10 Node-3 Operator-Energy Mapping Boundary

- The power-profile firmware's D4 mailbox batch performs one full `mailbox_update`; D3 relay
  message performs one full message-dimension preparation. Neither includes radio airtime. The
  relay inference batch is `1.693571 uJ` above the non-relay inference mean with one populated
  neighbor, so the provisional `communication` gate combines that increment with the
  `0.036466 uJ` mailbox update instead of adding a received-message event and double counting it.
- The continuous-action RMAPPO smoke consumes normalized gate weights, not realized scheduler
  events. A same-seed penalty comparison can therefore validate interface direction, but cannot
  estimate network energy or demonstrate a deployable policy. The observed 23.49% normalized
  action-energy reduction is a smoke result, not a convergence claim.
- `Calibrated=0`, a single power cycle and use of a small marker image keep all absolute values
  provisional. They do not measure exact trained-G energy and cannot enter a calibrated/measured
  Pareto axis. An official-app/known-load conversion cross-check and an exact-artifact run remain
  separate future evidence gates.

## 2026-08-10 Node-3 Wiring And Marker Activity Are Distinct States

- The unattended fixture had one ambiguous `marker_mapping_verified` flag, so a failed marker
  trace looked like an unconfirmed physical harness even after the user verified D0--D7. The schema
  now records `marker_wiring_confirmed=true` independently from marker-capture evidence, and tests
  prevent either state from silently substituting for the other.
- A 3 s VOUT-only probe drew about 1.40 mA after the first 100 ms but showed no digital edge. With
  PPK2 off, node-3 J-Link still reports 3.300 V and DPIDR `0x2ba01477`; VOUT therefore does not
  create a cold reset. This explains why the already sleeping one-shot marker did not rerun and
  does not contradict correct D0--D7 wiring.
- During one bounded 12 s capture, exact probe `001050299869` recovered, programmed and verified
  the same marker HEX `d4ad9628...c5c0`. The trace then captured four 99-sample D7 pulses, one D0
  rise and one 99-sample D5 pulse with no counter gap/range/saturation defect. The verifier returns
  `valid_probe`; physical rewiring is no longer a blocker. This is a service-path diagnostic, not
  accepted normal-power energy, and PPK2 remains `Calibrated=0`.

## 2026-08-10 G Quality Stability Gate Passed Without Additional Board Spend

- The frozen three-point diagonal yields QAT validation AUPRC `0.99886894` (fold-0/seed-7),
  `0.99588843` (fold-1/seed-13) and `0.99996767` (fold-2/seed-23). All exceed 0.99. Their respective
  float-to-QAT gaps are `0.00108329`, `0.00405521` and `0.00000316`; the mean is `0.00171388`,
  below the frozen 0.01 limit.
- Sorting only by QAT validation selects fold-0/seed-7 as the median. It is already bound to the
  exact node-4 resource/runtime artifact, so the rule correctly avoids another build, flash or
  board capture. This is bounded stability evidence, not a claim that three correlated folds are
  independent population replicates.
- `profile_deployable_models.py` evaluates and stores test diagnostics as part of its existing
  report schema. The frozen decision uses validation only; no test value enters thresholds,
  ranking or actions. Future sealed-test experiments need an explicit skip-test option rather than
  wording that the current profiler leaves test unopened.

## 2026-08-10 Release Certificate Correctly Rejected Stale Build Reports

> Historical pre-G0 finding. It was current when recorded, but is superseded by the
> 2026-08-11 current-contract rebuild: `24/48` rows fit, no CMSIS row fits, and the minimum
> release headroom is `428 B`.

- The full suite returned 8 failures, all rooted in the same fail-closed check: the retained
  release-frontier reports bind an older `scripts/hardware/search_capacity.py` SHA. The later
  firmware node-identity binding changed that source after the reports were produced.
- This is not a kernel numerical regression and must not be fixed by loosening the validator or
  changing expected errors. Rebuilding the identical frozen shapes under current source restored
  the certificate. All 48 candidates link; scalar/direct retain 12/12 release-fit rows, the broad
  CMSIS set retains 0/12 and its fit set retains 4/12. The overall minimum release headroom remains
  208 B and peak fitting static SRAM remains 18,140 B.
- Current-source report SHAs are `740f3d6c...d4f8` (scalar), `543996fa...1e9` (direct),
  `53000f07...4608` (broad CMSIS) and `84e9f350...1b53` (CMSIS fit). The complete certificate and
  adjacent tests pass 48/48; the full repository passes 821 tests with 2 intentional skips.

## 2026-08-10 First Trained Joint-Deployable Candidate

- G is the first current candidate to close the exact quality-to-board chain: float AutoRole
  validation AUPRC `0.999952`, QAT validation AUPRC `0.998869`, Python/integer/C++ parity,
  checkpoint-bound linked resources, verified flash and real empty/four-neighbor p95 below 20 ms.
  This resolves the earlier ambiguity between a large model that merely links and a trained model
  that retains quality and meets the current-fleet compute schedule.
- Exact trained weights changed the linked parameter/Flash totals from the deterministic capacity
  probe (268,863/300,416 B versus 269,311/300,804 B) because the deployment task/config contract is
  not identical to the generic capacity probe. Shape names are insufficient evidence; comparisons
  must use checkpoint/config/artifact hashes.
- One fold/seed is enough to authorize bounded replication, not a final quality claim. A
  three-run diagonal across folds and seeds is the next economical stability check; only its
  validation-median checkpoint should receive another exact resource/board spend if needed. The
  pre-run stability rule is conjunctive: all three QAT validation AUPRC values at least 0.99 and
  mean float-to-QAT validation gap at most 0.01; failure does not authorize extra seeds.

## 2026-08-10 Firmware Node-Identity Finding

- Probe identity, physical fleet node ID and firmware-reported node ID are distinct fields and must
  agree for an artifact-bound runtime claim. Flash verification alone proves the bytes reached the
  selected probe; it does not prove those bytes contain the intended logical node identity.
- Node ID affects BOOT/relay routing and sender metadata. Even if dense-kernel cycles are mostly
  value-independent, accepting node-0 firmware as node 4 would weaken topology and message-path
  provenance. The correct response is an identity-bound rebuild, not a profiler override.

## 2026-08-10 Message-Dimension Export Boundary

- Test-stimulus construction is part of the numerical evidence path. Relying on an out-of-range
  Python integer cast to int8 made export behavior depend on the NumPy version and failed exactly
  when the deployment candidate increased message dimension from 8 to 12. Explicit modulo mapping
  keeps every stimulus within the declared int8 domain and makes Python/C++ behavior portable.
- The failure occurred after the header write but before resource acceptance. Incremental capacity
  reports can therefore contain an empty result set and a generated header after an exception;
  these are failed scratch, not evidence, and must be removed before retrying from clean source.

## 2026-08-10 Runtime-To-Quality Handoff Decision

- Shape-level board capacity evidence and trained-quality evidence must meet at an exact QAT
  checkpoint, not by attaching quality to deterministic capacity weights after the fact. The first
  screen therefore spends only one seed and validation selection; resource/board work follows only
  for a candidate that improves on the smaller validation reference.
- A one-seed promotion result is deliberately weak evidence. It may reject an obviously dominated
  large shape or authorize an exact-artifact build, but it cannot establish mean quality,
  convergence, global Pareto membership or a paper result. Repetition is deferred until a candidate
  survives this cheaper gate.

## 2026-08-10 Upward Joint-Mailbox Boundary Finding

- The frozen bracket locates a local H-pass/I-fail boundary: H (`h152,se192,me8,m12,d3`) remains
  below 20 ms with an exact four-neighbor mailbox, while the sensor-embedding increase in I crosses
  the limit in both empty and full phases. J remains above it. The three-point ordering agrees with
  the preregistered placement diagnostic, but the measured values—not the regression—decide pass.
- H has about 1.086 ms empty and 0.974 ms full p95 headroom; this is useful but modest operating
  margin. I/J still have 400--448 B minimum stack free and use only 345,796/362,724 B Flash, so
  filling more Flash cannot rescue the 20 ms schedule. Architecture search must treat latency,
  quality and resource reserve as separate axes.
- The retained H and G images contain deterministic untrained capacity weights. Their real-board
  execution establishes deployability of those shapes and kernels only. A trained float/QAT/int8
  lineage and task metric must be bound before either can enter a resource--quality Pareto claim.
- Privileged programming of ignored build trees needs an explicit narrow mount. Resolving the path
  and requiring `/tmp/autorole_*` avoids mounting an arbitrary host directory while allowing the
  host build and container programmer to refer to the same artifacts.

## 2026-08-10 Joint Mailbox Boundary Finding

- Shrinking `message_embed_dim` to 8 removed the earlier four-neighbor scheduling cliff without
  forcing a tiny model. E/F/G all pass both empty and four-neighbor 20 ms gates; the largest tested
  joint pass is G at 269,311 parameters and 17.6753 ms full-mailbox p95. This is a sampled lower
  bound on deployable capacity, not proof of the maximum or best quality.
- A same-boot comparison holds firmware, weights, board and boot state fixed while changing only
  mailbox occupancy. The full-minus-empty p95 deltas for E/F/G are about
  `0.5395/0.1070/0.1143 ms`; they exclude UART/radio airtime and cannot be interpreted as energy.
- Role-gated cadence changes how long evidence collection takes without changing the measured
  per-call cycle contract. F needed about 11.5 s between STEP rows and reached 15 samples just
  before the original 180 s timeout. Collection timeout is not the strict 20 ms inference gate.
- UART pacing must fit mailbox TTL. Four 100 ms-spaced updates can span more than four inference
  opportunities and never yield a stable exact-four state. At 25 ms per source, all four RX_ACKs
  remain stable; refreshing after every STEP prevents partial-fill deadlock. This remains a host-
  relay mailbox-compute experiment rather than a direct-radio result.
- Build roots must be resolved before invoking `west` from a different cwd. Otherwise the build can
  land below the Zephyr workspace while resource analysis searches a second path. Generated Zephyr
  trees must be removed after extraction so code-size audits do not mistake generated files for
  hand-written modules.

## 2026-08-10 Node-3 Power Isolation Finding

- A correct digital harness cannot compensate for a target rail that never transfers to PPK2.
  PPK2 OFF and Source Meter 3.0 V ON both produce J-Link `VTarget=3.300 V`, while PPK2 supplies only
  about 2.52 uA and no UART BOOT or GPIO edge occurs. The target remains board-powered; VOUT does
  not create a reset.
- This functionally narrows the remaining physical issue to SB40/P22 target-domain isolation. It
  does not prove whether the cut is incomplete, the contact is on the wrong P22 side, or another
  board path is bridging the rail. Without a multimeter, do not claim resistance or continuity;
  use a visual/cut/contact check and repeat only the short power-transfer gate.
- APPROTECT prevents a normal SWD reset from serving as an unattended workaround. Recover would
  erase the device and might run one capture after reprogramming, but it would not establish that
  later PPK2 power cycles reset the target. Repeating recover/flash is therefore stopped.

## 2026-08-10 Board Runtime Frontier Findings

- A model that nearly fills the release Flash budget can boot and repeat inference with safe
  reported stacks, but Flash capacity and scheduling capacity are separate boundaries. The
  current 1,015,600-byte image runs at 61.50 ms p95 and therefore cannot be called a 20 ms
  candidate.
- Parameter count is an especially weak latency proxy once mailbox work is active. At about 320k
  parameters, B moves from 13.70 ms isolated to 44.12 ms with four neighbors because its large
  message embedding is revisited for each mailbox entry; A changes only from 20.71 to 22.31 ms.
  Search objectives must include state/sensor/message dimensions and both empty/full mailbox MACs.
- The largest sampled isolated pass is D at 320,359 parameters and 19.446 ms p95. It is only the
  largest point in this frozen four-shape sample, not a global maximum or best trained model. None
  of A--D passes 20 ms with four neighbors.
- UART relay injection can perturb RTOS scheduling. Burst input filled the small ISR queue and
  extensive `RX_OK` telemetry starved useful samples. `inference_stride=4` plus paced refreshes
  produced a valid per-call profile, but the result remains mailbox-compute/parser evidence rather
  than radio latency. Future profilers should suppress per-packet RX telemetry or add a binary
  control channel before collecting large samples.
- Raw acquisition must begin at a captured BOOT boundary. Starting from an already open serial
  stream allowed old-firmware STEP rows to appear before the new BOOT; those first measurements
  were rejected rather than filtered after seeing their values. The accepted contract discards all
  pre-BOOT lines and filters the current-fleet result to exact `neighbors=4`.
- Whole linked static SRAM already contains activation workspace, kernel accumulator, thread stack
  reservations, queues and mailboxes. Runtime stack free remains a separate high-water reading;
  neither it nor modeled scratch should be added again to linked static SRAM.

## 2026-08-09 OPPORTUNITY Positive Upper-Bound Boundary

- A target-aware exact-K2 reporter oracle contains substantial task information on held S3 under
  the frozen window-end dropout construction: 17.64% loss reduction over the best train-frozen
  reference, strict wins in all 30 correlated coverage cells, and 57.42% adjacent pair changes.
  This is the first current real-data route to pass both effect-size and dynamicity checks.
- The validation target chooses the oracle pair and the six alternatives are evaluated offline.
  Therefore the result proves task-information headroom only; it does not prove that local sensor
  history, messages or role state can predict the schedule. The only authorized continuation is
  one separately frozen local-observation selector feasibility gate.
- The 30 run-target cells share six S3 runs and are not independent repetitions. The 256 circular
  shifts are a fixed optimism diagnostic, not a p-value. Report coverage/effect sizes without
  significance language.
- S3 has now been consulted by the upper-bound gate. A downstream selector must be designed from
  S1/S2-only evidence and its sequential use of S3 must be explicitly declared; S4 cannot be used
  for architecture, thresholds, feature design or debugging. If a scientifically clean downstream
  validation cannot be frozen under that constraint, stop rather than treating S4 as a tuning set.
- The report preserves group losses, null gains, aggregate schedule counts and a schedule SHA, but
  not the full per-window pair sequence. This is sufficient for the frozen threshold decision but
  prevents independent reconstruction of the schedule hash from the result alone; future gates
  should retain a compact schedule artifact when its size is modest.

## 2026-08-09 OPPORTUNITY Gate And Prepare Boundary

- Formal split safety must exist at archive-member selection, not only as train/validation/test
  arrays after loading. The earlier complete processed artifact had already opened S4 and is thus
  unsuitable for a claim that S4 stayed sealed, even though its normalization was train-only.
- A self-hashed model manifest is not an external evidence anchor. The successful S1/S2 artifact
  and its complete manifest are both pinned in a separate frozen execute-contract state; replacing
  weights and recomputing the manifest self-hash no longer passes the consumer.
- OOF feature exclusion alone is insufficient when nuisance weights use held labels. Fold-fit class
  weights must exclude both held same-name runs. Global S1/S2 weights may still define the final
  decoder and one uniform train-only scoring metric if that narrower scope is explicit.
- The OPPORTUNITY gate is a window-end counterfactual information test, not online recovery. The
  target's current 64 steps are hidden, reporters expose their complete current 64-step window, and
  the output is scored after the window. A pass only says a target-aware K2 upper bound contains
  enough information/dynamicity to justify testing a causal local selector.
- Six S3 runs times five targets form 30 correlated coverage cells, not independent replicates.
  Likewise 256 seeded circular shifts control the same six-pair selection optimism but are not a
  formal randomization p-value. Do not attach significance language to either threshold.
- Exact algebra can still need substantial implementation optimization. The first scientifically
  correct row builder repeated identical target/reporter summaries and timed out after one hour;
  caching ten summaries per window made the design matrix bit-exact and reduced prepare to roughly
  30 seconds. Cacheable, hash-bound sufficient statistics are the right future path if this task
  enters repeated architecture search.
- The generic experimental capture helper timed out its direct child but left a CPU-bound grandchild
  alive. This run was explicitly terminated by PID and kept as failed evidence. Until that helper
  gains process-group cleanup, long captured commands need an external process-tree check at timeout.

## 2026-08-09 OPPORTUNITY Five-Node Evidence Boundary

- Five boards do not justify five data nodes by themselves. OPPORTUNITY is suitable because the
  official package independently defines five upper-body IMU locations, each with the same 13 raw
  modalities. Axes, modalities, shoes, UWB tags, objects, ambient sensors and annotations are not
  nodes and cannot be used to inflate a decentralized role claim.
- Physical body location is not radio topology. The data has no measured wireless adjacency or
  coordinates, so any policy graph remains an explicit virtual communication assumption.
- Subject and run boundaries are causal boundaries, not documentation. `group_ranges` alone was
  insufficient because generic windows could bridge concatenated files. The processed artifact now
  exposes every run start through `sequence_reset_indices`, and the shared replay implementation
  enforces it.
- An unbound mathematical fixture may be saved for tests, but it cannot become official evidence by
  reload or metadata relabel. OPPORTUNITY experiment entrypoints must invoke the dataset-specific
  validator and bind the processed fingerprint before issuing a formal result.
- Four subjects limit claims. S1/S2 may fit and rank, S3 may be opened once under a frozen gate, and
  S4 must not select tasks, thresholds, features, windows, models or policies.
- Tennessee Eastman has far stronger independent-run replication but weaker node provenance. Its
  five publisher process units support an evidence-informed virtual process graph only; they do not
  define one MCU per unit, coordinates or wireless edges. Do not download the 132.96-GiB release
  before a small manifest/ownership audit justifies it.


## 2026-08-09 Switched-Reliability Negative Boundary

- A controlled task can satisfy local observability yet fail to contain enough decision value.
  Prior-ACK EWMA identifies hidden link state on train (AUROC 0.7948), but even a validation hidden-
  state oracle improves the best routing reference by only 10.89%, below the predeclared 15%.
  Therefore the generator has insufficient headroom under its fixed signal, decoder and delivery
  contract; selector failure cannot be isolated from that task boundary.
- Learned and causal hand-coded schedules agree in their negative conclusion: both gain only about
  4.8% overall and essentially nothing in the first eight steps after a switch. This is stronger
  evidence against v1 than a learned-only failure, but it is not evidence that all ACK-based
  routing or all dynamic roles are impossible.
- A negative signed shuffle-retention value is valid when the learned arm has positive gain and the
  shuffled arm is worse than reference. Here it means the shuffle destroys and reverses the small
  gain. Describe it as zero positive gain retained/reversal, not as a negative physical percentage.
- An attribution pass cannot rescue a failed effect-size gate. State dependence appears present,
  yet hidden headroom, EWMA gain, learned gain, episode wins and both switch-window checks fail.
  Frequent or attributable changes alone are not useful roles.
- The v1 namespace is spent. Changing `p_good/p_bad`, dwell, IDs, thresholds, model or seed would be
  a new experiment and cannot overwrite this result. The frozen pass continuation to Q7 parity and
  Indoor Fire is prohibited. A future route must start from a new falsifiable task/data contract.

## 2026-08-09 Switched-Reliability Mechanism Boundary

- A synthetic hidden-state oracle is only a generator headroom check. It cannot rescue a causal
  EWMA or learned bidder failure, and even a full pass would not become real-task, CTDE, mailbox,
  latency, energy or deployment evidence.
- Train-privileged supervision is compatible with a CTDE-style mechanism diagnostic only when the
  deployed selector signature remains limited to prior ACK and local history. The teacher itself
  is not deployable, and its hidden-link labels cannot be described as learned task credit.
- Occupancy must be conditioned on every selector-visible identity. Global reporter balance hid up
  to 8.33% target-conditioned imbalance. Per-target offset assignment closes this confound before
  validation; clock-only and state-shuffle controls remain required for residual identity/age cues.
- Equal communication opportunity is not equal compute or energy. Static/round-robin/clock use
  lookups, EWMA uses scalar updates and learned/shuffle use four ridge forwards. The gate reserves a
  common compute ceiling and reports actual logical operations separately; local is a lower-budget
  reference.
- Causal selection at step `t` may consume ACKs only through `t-1`. Current heartbeat and payload
  success are drawn independently after selection. Selection hashes therefore exclude delivery
  outcomes; a separate delivery trace binds attempted pair and both success bits.
- Fixed eight-step post-switch RMSE is a switch-window task-gain metric, not a recovery-latency or
  pair-settling guarantee. The latter would require predeclared first-match/hold statistics and is
  deliberately outside v1.
- Namespace closure is semantic, not a split string. Reserved IDs `80..95` reject before RNG or
  offset generation even when mislabeled `train`, `design_spike` or `validation`.

## 2026-08-09 KAIST Local-Bid Negative Boundary

- Frequent schedule changes are not evidence of useful dynamic roles. The bidder differs from the
  train-static pair on 76.46% of validation steps, yet improves that weak static arm by only 0.80%
  and remains worse than the no-reporter fixed-history baseline.
- File-win counts can hide tiny, inconsistent effects. Ten of fifteen files favor local bid, but
  the frozen aggregate information and gain thresholds correctly prevent promotion.
- A state-shuffle attribution control is decisive here: circularly misaligning reporter histories
  retains 98.85% of the bidder's gain. The small improvement is therefore largely explained by
  target identity, outage age or stable statistics rather than current allowed-local state.
- The validation-target oracle improves static by only 4.28% and is nondeployable. It provides no
  basis for changing thresholds or bypassing the failed static-over-local and local-bid gates.
- The exact stop rule matters: no K, burst, history, threshold or seed search follows this RED. A
  controlled synthetic reliability-switch task is now justified only to distinguish a selector-
  mechanism failure from insufficient dynamicity in real data; success would not be real-task
  evidence, and failure should trigger mechanism repair before another dataset campaign.

## 2026-08-09 KAIST Persistent-Dropout Evidence Boundary

- Four synchronized native accelerometers support a real multi-reporter information task without
  inventing a fifth sensor or physical graph. A fifth MCU may later observe/relay the protocol but
  must not be counted as a fifth KAIST measurement point.
- The frozen fault removes only the target's sensor observation for 3.2 seconds. Target compute and
  radio remain alive so a common request can name the target and onset; this cannot be relabeled as
  node power loss, radio disconnection or autonomous recovery of a silent target.
- Exact K=2 is necessary but not sufficient for a resource claim. The present gate equalizes
  logical forward, scalar and common-control counts while reporter payloads and ridge kernels remain
  float. It supplies an information/selector gate, not byte-level traffic, int8 parity, latency,
  energy or MCU deployment evidence.
- Target-aware step-MSE selection and circular +97 validation-history shuffle are diagnostics only.
  The former reads the validation target; the latter may be noncausal. Neither can enter the pass
  action or be described as a deployable schedule.
- In-memory mathematical results and official evidence are different types. A lookalike tensor can
  exercise the runner, but it receives an unbound schema and no formal decision. Only the executor
  may attach the processed fingerprint, frozen contract SHA and decision after revalidation.
- Passing the frozen gate would admit only Q7 bidder/kernel parity followed by one KAIST CTDE seed.
  Failure stops this route without tuning K, burst placement/history, thresholds or seed; it does
  not invalidate the separate controlled synthetic mechanism route.

## 2026-08-09 MetroPT Semantic-Normalization Boundary

- A shared-model, fixed-K causal-lag oracle can fail for two distinct reasons: the reporter schedule
  may add no useful information, and the chosen data representation may make the aggregate metric
  ill-conditioned. The frozen MetroPT result exhibits both and must remain RED; changing channels
  or scaling after seeing it would invalidate that contract.
- MetroPT declares seven analogue plus eight digital signals, but the generic z-score applies a
  `1e-6` standard-deviation floor to every channel. `Oil_level` and `Caudal_impulses` are exactly
  one throughout February train but include zero in validation, producing normalized `-1e6` and
  about `242061` macro-channel RMSE in local, static and oracle arms. This is real train-to-
  validation support shift amplified by an unsuitable numeric encoding, not a hash or arithmetic
  mismatch.
- The constant-channel pathology does not reverse the frozen decision. An audit-only sensitivity
  that excludes those two channels from the already-reported per-channel values gives only 0.9501%
  oracle-over-static improvement, still far below 10%; phase wins remain 0 and schedule change is
  18.64%. This sensitivity is diagnostic only and must not replace the declared all-channel metric.
- Do not repair this by silently excluding the two channels, raising the epsilon or reporting a
  favorable per-channel subset from the completed gate. A future data-engineering contract should
  explicitly map analogue versus binary channels, fit transforms on train only, preserve masks and
  rebuild a new processed fingerprint. Any later task result is a new protocol and cannot replace
  the current negative evidence. True burst recovery also remains separate because per-step access
  to real `x[t-1]` is valid only for independent one-step masks.
- The resulting v1 uses official semantics rather than variance inference: analogue channels are
  train-only robust-scaled; binary states are centered to exact Q0.7 -64/+64. A valid raw zero is
  value -0.5 with mask one, whereas missing is value zero with mask zero. This prevents both the
  million-scale constant-channel pathology and a missing/valid-zero collision.
- A hash stored beside mutable arrays is only a self-seal. Evidence consumers must recompute a hash
  over ordered names, executable mean/denominator arrays and the full contract, then compare the
  official profile with an external expected transform/split/shape. Routing only by a mutable
  `profile` field permits downgrade-and-reseal attacks; official dataset/source/shape provenance
  must force the strict validator.
- The semantic transform eliminates digital saturation but not analogue domain shift. Validation
  Q7 saturation remains 7.773% for `DV_pressure` and 9.399% for `Oil_temperature`; report this and
  test QAT under a new contract rather than tuning preprocessing after seeing task outcomes.

## 2026-08-09 LWSNDR Nested-Event Support Boundary

- LWSNDR currently supplies one event per singlehop/multihop acquisition, not repeated independent
  event groups. Its node files must not be split into pseudo-replicates for train/validation.
- The global singlehop event support is exactly covered by node 1 (`2343..2459`), and the global
  multihop event support is exactly covered by node 3 (`2423..2522`). A fixed K=1 reporter can
  therefore match event onset and recovery support within each acquisition; a target-aware dynamic
  K=1 oracle cannot establish dynamic-role necessity over validation-best static K=1.
- The existing synthetic node-ID chain and cross-acquisition change in best reporter do not change
  that conclusion. They can support plumbing/domain-transfer sanity, but not physical topology,
  state-dependent role, credit assignment or CTDE claims. Reconsider this dataset only if a future
  source adds multiple independent events plus source/group/graph provenance; do not manufacture
  those conditions from the current four files.

## 2026-08-09 Synthetic Propagation Entry-Gate Boundary

- A virtual graph attached to independent sensor views is not enough for a neighbor-information
  claim. For this entry task, the same seeded directed graph defines signal lag/attenuation and
  allowed communication, while source group and split boundaries prevent causal leakage.
- Passing a train-fitted local-plus-neighbor regression gate proves only that the constructed task
  contains incremental causal neighbor information. It does not prove physical Indoor Fire
  geometry, local policy realizability, CTDE convergence or deployable role dynamics.
- In the graph-distance construction, a hop-h target at time t and the previous value from its
  hop-(h-1) upstream neighbor both derive from source time t-h. The observed near-perfect gate is
  therefore expected by construction. It is useful as an exact pipeline test but has almost no
  discriminating value for dynamic scheduling.
- Freeze all channels, seed, topology construction, thresholds and stop rules before opening the
  validation result. A failure ends this route without tuning; a pass admits one bounded CTDE seed,
  not a seed sweep. The held-out test remains unavailable to both gate and follow-up selection.
- Before training any actor, hold reporter count exactly fixed and compare a train-frozen static
  subset with a target-aware dynamic oracle over the same subset family. This separates task-level
  dynamic headroom from local realizability. The oracle is deliberately non-deployable; even a pass
  only admits a subsequent selector trained from allowed local observations.
- Aggregate oracle gain is not sufficient for a dynamic-role task. The Indoor Fire upper bound
  improves localization and wins every validation group, yet 89.55% of eligible adjacent active
  steps keep the same optimal reporter subset. The frozen dynamicity conjunct prevents a mostly
  static geometric advantage from being relabeled as rapidly evolving role demand.
- The oracle is more optimistic than any deployable actor: it reads the validation target, charges
  no switch cost and does not use kNN edges, real PM values or masks in scoring. The result therefore
  remains a task-necessity diagnostic; its negative decision cannot be repaired by interpreting the
  21.69% RMSE gain alone.

## 2026-08-09 Deployable Quality-Evidence Boundary

- A resource/energy/runtime evidence chain does not make an unbound quality scalar trustworthy.
  Pareto selection over deployable summaries must reload the QAT evaluation, run manifest and
  checkpoint evidence, re-derive validation AUPRC, and revalidate the exact quality/resource shape
  and deployment contract before dominance.
- Bare rows remain useful for a generic mathematical Pareto helper, but a row carrying resource
  provenance is an evidence-bearing deployable row and must provide file-bound quality evidence.
  Mixing deployable and unbound resource rows is rejected rather than silently comparing unequal
  evidence classes. Any artifact, quality, energy or runtime marker commits the row to this strict
  mode; deleting `resource_report` must not downgrade it to a bare row.
- Internal hash consistency does not prevent evidence relabelling. The consumer must load the QAT
  checkpoint, derive its config fingerprint, source-config SHA, five-dimensional shape and
  deployment contract, and bind the validation task/data/split/protocol/schedule. Measured axes
  additionally require the firmware resource's checkpoint SHA to match one quality run. Otherwise
  a complete h=8 quality bundle can be attached to an h=9 firmware artifact without altering a
  single source evidence file.
- The current runtime raw JSONL still obtains firmware SHA and hardware UID through its enclosing
  report/resource join. A future capture manifest should bind probe UID, HEX SHA and raw trace SHA
  at acquisition time before claiming hardware evidence cannot be relabelled.

## 2026-08-09 Hardware Declaration And Deployment-Evidence Boundary

- Mock self-consistency does not validate the live fixture declaration. The default YAML had
  drifted to node 0 and `marker_mapping_verified=true` even though the DUT is node 3 and its latest
  digital preflight failed. Live identity and marker state need an explicit fail-closed regression.
- Without a multimeter, `sb40: open` is an operator declaration supported by functional
  limited-current, UART and SWD observations, not measured continuity or resistance. This permits
  provisional same-fixture experiments but forbids physical-cut and calibrated-power claims.
- A fleet rollout controller is not real OTA. No physical adapter is retained until it supplies
  UID/current-image attestation, unconfirmed test boot, self-test, confirmation and rollback
  evidence. Transfer failure is presumed to have mutated Flash unless the adapter proves otherwise.
  Attestation occurs before the first mutation and again before each later batch because device and
  transport state can drift after the canary.
- A hash-bound raw trace is not enough if metrics are self-reported. Runtime acceptance must parse
  BOOT/STEP/MEM, re-derive sample count, neighbor condition, latency and stack high-water, and match
  the exact resource schedule. Join APIs must repeat complete validation so direct callers cannot
  bypass loaders.
- Provisional does not mean measured. Diagnostic reports cannot create measured fields or Pareto
  axes, and calibrated candidates can be compared only under identical board/instrument/marker/
  voltage contracts.
- Linked static SRAM, live activation, activation arena, kernel scratch and stack high-water have
  overlapping reservation semantics. Summing them double counts memory. Report each component and
  leave total peak SRAM unknown until allocator, RTOS/radio buffers and other dynamic high-water are
  captured under the same artifact/workload contract.

## 2026-08-09 Oracle Dynamicity Is Not Local Realizability

- On Intel rotating outages, a validation-target exhaustive oracle consistently finds better
  two-reporter sets, but a train-only static priority barely improves last-value local hold. The
  12.92% oracle gap proves target-informed combinatorial headroom, not that allowed local
  observations can identify that headroom at execution time.
- The predeclared static-over-local gate is therefore essential despite making this a mixed negative.
  Removing it after observing the oracle result would convert target leakage into a false dynamic-
  role claim. Stop before fitting a causal selector because the route contract explicitly required
  general neighbor content value first.
- The next task should construct state-dependent information flow by design while labeling it
  synthetic: Indoor Fire provides real sensor background and group-disjoint scenarios; virtual
  coordinates, propagation front, missingness and communication graph must be generated together
  under one frozen provenance contract rather than attaching an arbitrary graph afterward.

## 2026-08-09 Dynamic Roles Need A State-Dependent Task, Not More Credit Tuning

- The selected actor is useful but not dynamically identified. It strongly Pareto-improves its warm
  initialization under the corrected deployment mailbox, yet a five-number duty-rate vector fitted
  on train windows slightly dominates it on validation RMSE and energy. The improvement observed in
  the earlier action-Q run is therefore mostly attributable to static duty calibration on this task.
- Node permutation provides weak evidence that assignment can matter (1.34% aggregate RMSE), but
  only 5/8 paired episodes favor the original node-state assignment. This misses the frozen 6/8
  robustness gate and must not be promoted to a continuous-role mechanism claim.
- Action-Q ranking, soft-gradient ranking and rate-matched dynamicity now fail three independent
  mechanism gates. More epochs, seeds, resource coefficients or scheduler temperatures on the same
  UCI PS1 objective are low-value and prohibited by the stop rules. A future dynamic-role attempt
  must begin from a task whose optimal sensing/communication/compute assignment changes with local
  state or event phase; fixed-rate duty is the honest baseline until then.
- A rotating-outage static baseline cannot be a dead two-node set if the claim requires equal active
  reporter budget: its nodes may themselves be outaged. Use a train-frozen priority and skip only
  unavailable nodes, then take exactly K; compare it with an oracle restricted to the same non-
  outage candidate set. Otherwise a supposed dynamic benefit is confounded by different active
  reporter counts.
- A validation-target exhaustive oracle is deliberately non-deployable. Its only valid use is the
  first task-information gate: if even this upper bound cannot beat a train-only static priority,
  no causal selector or CTDE budget is justified. Passing would admit a separate train-fitted local-
  observation selector gate, not establish a decentralized role policy by itself.

## 2026-08-09 Marker Firmware Versus Digital-Fixture Boundary

- A successful OpenOCD recover/program/verify separates firmware identity from marker wiring. The
  exact node-3 image is present, yet D0 remains constant high and D1--D7 constant low across 600,064
  valid samples. Therefore the next action is to correct the digital harness, not rebuild, retrain
  or reflash the image.
- D0 constant high is specifically inconsistent with `operator_batch_v1`: the firmware emits a
  bounded phase signal and a D7 four-pulse preamble, not a full-window D0 high. The likely causes are
  D0 tied to logic VCC/wrong header or the digital harness remaining on the previous DK.
- The absence of a multimeter narrows the electrical claim but does not block functional testing.
  Continue to describe SB40 as user-opened and operationally validated under limited current; never
  report an open-circuit resistance or calibrated absolute energy without an independent check.
- Fail the short marker preflight closed before any 153-second capture. This avoids retaining tens
  of megabytes of semantically invalid data and is the correct use of the project's raw-data cleanup
  policy.

## 2026-08-10 Node-3 Digital-Wiring Attribution Correction

- The user reconfirmed that node-3 D0--D7, logic ground and 3.0 V logic-reference wiring is correct
  and was already correct during the earlier preflight. The earlier conclusion that the harness
  needed rewiring is withdrawn; it exceeded the evidence.
- Preserve the actual negative observation: D0 was high for all 600,064 samples, D1--D7 were low
  and the expected D7 preamble was absent. `Verified OK` binds the programmed image bytes but does
  not prove GPIO execution, devicetree pin selection, PPK2 channel numbering/threshold or host
  decoding.
- The next step is agent-side inspection of that complete semantics chain. PPK2 remains off; no
  human wiring, switch, J2, P22, SB40 or multimeter action is open. Another capture is allowed only
  as an announced short preflight after the inspection, never as an immediate long run.
- A fresh Zephyr build reproduced the retained marker HEX byte-for-byte at SHA-256
  `d4ad96286c10e85277339c1781408302a1e78c31b7736ca4c5dbfaf72553c5c0`. Its final devicetree maps
  marker 0--7 to `P1.03`, `.04`, `.05`, `.06`, `.07`, `.08`, `.10`, `.11`; the compile definitions
  contain GPIO markers enabled, UART markers disabled and batch repeats 256. This rules out stale
  source, missing overlay and disabled-marker build flags for the flashed image.
- The firmware emits the four D7 pulses before raising D0, then spends its first 30 seconds in the
  SLEEP role. The old observation of D0 high for the entire trace with D1--D7 low is therefore
  consistent with a target that had already passed its preamble before capture and was not reset by
  the VOUT transition. Historical accepted traces validate the host bit order: their D7 preamble
  begins about 0.794 seconds into sampling and their D0 gate at about 0.802 seconds. The next short
  diagnostic must discriminate target-power reset/backfeed from logic-reference/input hold; do not
  reinterpret this hypothesis as an SB40 resistance measurement.

## 2026-08-10 OPPORTUNITY Additive Selector Result Boundary

- The frozen S1/S2 nested cross-fit gate is a valid negative for v1. Train-static is the reference
  at `0.0425857464`; learned additive bidding is worse at `0.0440969713` (`-3.5487%` gain), with
  only `4/60` correlated cell wins and no run or fold win. Schedule variation alone is not task
  benefit: the learned pair changes on `50.5989%` of eligible adjacent windows yet fails every
  performance, coverage and attribution-margin conjunct except the change-rate and zero-positive-
  gain-retention checks.
- The nondeployable target-aware oracle still gains `16.1198%`, so this result does not show that
  the OPPORTUNITY dropout task lacks pair-dependent headroom. It shows that a sum of four
  independently scored reporter utilities fails to recover it from the allowed same-window local
  summaries. Pair redundancy, complementarity and conflict are excluded by construction.
- Honor the frozen stop action: do not rerun this v1, tune its ridge/thresholds/features, reuse S3,
  or open S4. Any later selector route must be a new contract with a genuinely different causal
  representation, such as an explicit target-side pair scorer or a prior-window policy, and must
  state why its added control traffic/compute is acceptable before receiving experimental budget.
- The smallest non-post-hoc successor is not a deeper v1 ridge. It is a separately contracted
  static-anchored residual: each outer fold freezes six target/pair biases from its ten fit groups'
  nested-OOF group-macro losses, subtracts the bias from every privileged utility target and adds it
  back only after enumerating all six pair scores. This creates a decisive zero-residual=static
  control while leaving the four-bid communication budget unchanged.
- The residual route is still post-v1 exploratory because its mechanism was selected after seeing
  the v1 RED. Even a PASS cannot become confirmatory S3/S4 evidence. A FAIL closes the full
  static-anchored additive residual family; it cannot trigger ridge, seed, bias-scale, dimension or
  threshold search on S1/S2.
- Residual training must preserve the same nested nuisance boundary as v1. The pair bias may use
  the ten outer-fit groups' fixed scoring weights, but every teacher-specific residual bidder row
  must use class weights fitted from the same eight groups as that teacher's decoder. Reusing the
  ten-group weights for bidder fitting would let the teacher label distribution alter its own
  nuisance weights and invalidate the nested comparison.

## 2026-08-10 Build-Screened MCU Resource Boundary

- The current 1,019,575-parameter scalar build with 80 B free Flash, CMSIS tile16/batch2 with 332 B
  free and direct-SMLAD batch7 with 448 B free are linker boundaries, not maximum stable deployable
  models. They use deterministic untrained weights and lack boot, repeated inference, runtime stack
  high-water, latency, energy and quality evidence.
- Output-row tiling reduces int32 scratch/activation pressure and message batching reuses weight
  traversal; neither creates Flash capacity beyond the remaining image space. Do not describe the
  current tile path as a full graph-level weight-streaming engine.
- Freeze the next host certificate at at least 32 KiB Flash release margin, exact 0-LSB integer/C++
  parity and estimated total SRAM below 80% only when static, arena, scratch, configured/runtime
  stack and explicit OS/radio/mailbox reserves remain separately auditable. Until board boot and
  high-water evidence exist, call passing points `build-screened Pareto candidates`, not stable
  deployment maxima.

## 2026-08-10 OPPORTUNITY Additive Selector Boundary

- The first allowed-local selector is a same-window communication selector: all four reporters
  sense and summarize their current 64-step window, each emits one scalar bid, and the target then
  requests exact-K2 large payloads. It can reduce payload traffic but cannot support an early
  sensing/compute-gating claim. Static and round-robin reserve the same logical control slots, but
  actual selector compute, airtime and energy are not equal or measured.
- Outer run-name folds hold both S1/S2 subjects; every fit-side teacher row uses a decoder excluding
  both the outer-held run name and its own run name. This nested rotation is required because a
  simpler OOF decoder would let an outer-held run influence teacher utilities indirectly.
- The shared scalar bidder makes pair utility additive across the two selected reporters. It cannot
  express pair synergy, redundancy or conflict. A failed frozen gate therefore rejects only
  additive scalar-bidder v1; it does not prove that every target-side pair scorer or prior-window
  local selector is unrealizable. S3 reuse remains forbidden and S4 remains sealed.
- The attribution null shifts the already learned exact-K2 schedule within each run; it does not
  shift reporter state and rerun the bidder. It is therefore named a run-local schedule temporal
  shift and supports only a timing-alignment diagnostic, never a state-shuffle mechanism claim.
- Dry-plan readiness and execution authorization are separate states. The source-bound plan was
  first proven deterministic with `ready_to_execute=false`; the subsequent frozen contract binds
  pushed parent `87f5d64`, only subjects S1/S2, upstream evidence and exact source snapshots. Even
  with `ready_to_execute=true`, execution waits for a clean pushed lifecycle commit and independent
  review. A CLI flag alone is never the authorization boundary.
- A bound wrapper must never trust an unbound core's action or allow dictionary merge order to
  overwrite source/subject/holdout evidence. The wrapper derives PASS/FAIL and its exact contract
  action from strict `checks.all`, rejects all reserved-key collisions and requires an operator-
  supplied source-snapshot SHA from the reviewed dry plan before it reads S1/S2.
- A preflight `exists()` followed by atomic replace is not a one-shot guarantee: two processes can
  both pass the check and the later replace can overwrite the first result. Use an exclusive lease
  for the full run and publish via a no-replace filesystem operation; failure must leave neither a
  partial result nor a stale agent-created lease.

## 2026-08-09 Mailbox Capacity And Soft-Credit Boundary

- `graph.max_neighbors` is a topology construction limit; `hardware.max_mailbox_neighbors` is the
  deployed fixed tensor capacity. They are not interchangeable. The environment, local observation
  adapter, QAT graph, integer reference and firmware must all expose the hardware capacity, with
  unused graph slots invalid. A smaller simulation mailbox changes slot normalization and
  degree/missing features even when no message is truncated.
- Results produced before commit `c83c7b1` used a four-slot CTDE environment while the frozen parent
  declared six deployment slots. Retain those results as explicitly labeled mechanism exploration;
  do not cite them as deployment-aligned quality or energy evidence and do not reuse their paired
  labels for a six-slot surrogate.
- Exact-forward equality is necessary but not sufficient for useful gradients. The mailbox-6
  runtime graph matched the exact environment for eight QAT steps, yet soft gradients had near-zero
  rank correlation with persistent exact interventions. Detached slot replacement, hard sender/
  valid state and integer payload counts remain material approximation boundaries.
- Both tested credit routes are now rejected by external-intervention gates: action-Q Spearman
  `0.0352`, soft-gradient Spearman `0.0157`. More epochs, coefficients, temperature values or seeds
  would not repair that observed mechanism mismatch. The next decision must first separate whether
  a better exact schedule exists and whether it is predictable from allowed local observations.
- No multimeter is required for the present node-3 experiment fixture. The staged limited-current
  preflight plus contiguous PPK2 samples, expected UART boot and DPIDR read establish functional
  readiness. They do not establish the SB40 cut resistance or calibrated absolute energy.
- Resetting environment observations and recurrent hidden tensors is not a complete episode reset.
  `AutoRoleCell` also owns conditional-head schedule credit/cache/validity, so every independent
  evaluation episode must call `ReconstructionRolePolicy.reset()`. Cross-episode carry-over would
  invalidate train-rate calibration and paired 6/8 wins even if every arm shared the same error.

## 2026-08-09 Replacement-DK Power-Isolation Boundary

- Moving PPK leads does not itself transfer the SB40-open measurement contract. The replacement DK
  must have its own SB40 opened; otherwise J2/board power can remain connected to the same P22 target
  rail that PPK2 Source Meter would drive.
- Five USB probes and five writable UARTs prove interface enumeration, not P22 isolation. With PPK
  output forced off, four targets still read SWD DPIDR while the original node-0 target retains its
  pre-DPIDR failure. The replacement is now bound to node 3/probe `001050299869`, and the user
  confirmed its SB40 was opened.
- Without a multimeter, do not claim a measured open-circuit resistance. The safe substitute is a
  staged functional check: output-off control, short current-limited Source Meter preflight, then a
  bounded concurrent PPK2/UART/SWD window. Node 3 passed that contract at both 3.3 V and 3.0 V, with
  continuous current samples, a valid firmware boot and DPIDR `0x2ba01477`; that is enough to use
  the fixture provisionally while preserving the electrical-calibration limitation.
- DPIDR remaining readable while PPK output is off does not prove the target rail is normally
  powered; interface/SWD-domain backfeed can preserve a debug response. The discriminating
  observation was silent UART while off versus a complete BOOT/STEP/TX stream under bounded PPK
  power. Likewise, all-zero D0--D7 under the currently installed image means no marker firmware is
  present, not that the current capture is invalid.
- A host `No J-Link device found` on all probes was a `/dev/bus/usb` permission result. The same
  exact read-only command in the bounded privileged container separated that host failure from the
  physical result. Neither attempt changed firmware or reset a target.

## 2026-08-09 Reconstruction Counterfactual Identifiability Boundary

- A measurable sender externality and a Pareto-improving actor do not by themselves calibrate an
  action-Q critic. The frozen alignment finds 80/80 nonzero exact persistent interventions and good
  coarse sign agreement, yet Q ranking correlation is only `0.035`. The seed-7 actor improvement is
  therefore an optimization observation, not evidence that COMA-style credit modeled effect size.
- The current Q predicts every tested high-vs-low communication/message change as harmful, while
  exact closed-loop returns contain both signs. Additional seeds, epochs or relaxed thresholds
  would conceal rather than repair that misspecification. Reject this action-Q route and advance to
  the pre-ranked exact-forward/soft-backward scheduler parity probe.
- Exact-forward straight-through scheduling is feasible without changing deployment semantics: use
  the hard threshold in the forward value and substitute only a smooth threshold derivative in the
  backward graph. The first 8,960 active-bit comparisons are exact. This does not yet validate a
  differentiable network/task surrogate; parity must next cover cache validity, mailbox delivery,
  payload/hops and task outputs before any gradient-ranking claim.
- The zero-loss/zero-delay cache/mailbox/payload/task slice now has exact differential parity. A
  naive `hard + smooth - smooth.detach()` is not bitwise exact in floating point: it introduced
  roughly one-ULP payload/cache differences. A custom autograd function whose forward returns the
  hard branch verbatim and whose backward supplies the smooth derivative removes that defect.
- This parity is intentionally scoped to the deterministic training backend. Seeded drop, delayed
  pending queues, disconnect/recovery and mailbox collision under faults are not yet tensorized and
  cannot be claimed from the current test. The next decisive experiment is surrogate-gradient
  ranking versus the already frozen exact persistent interventions on the no-fault UCI task.
- The exact duty scheduler does expose sender externality under the frozen warm actor. Persistent
  high/low message interventions change other nodes' received content and later task outputs on the
  same source/mask/topology seed, with ten coordinates exceeding the frozen delivery and other-node
  MAE thresholds. A counterfactual action critic is therefore identifiable in principle.
- Passing this probe does not validate COMA training. It only rejects the cheaper fatal flaw that
  message/communication gates have no measurable downstream effect. The next seed-7 arm must still
  use an explicit `Q(s, joint_action)`, coordinate-level baselines and the unchanged local actor API,
  and must Pareto-dominate its own warm initialization before expanding to other seeds.
- Persistent interventions isolate one exogenously controlled node/gate coordinate; later changes
  in other actions are closed-loop mediators. Calling every later action held fixed would be wrong,
  while open-loop replay would suppress the mailbox-to-policy pathway the probe is intended to test.
- The executable seed-7 action-Q arm is a feasibility test, not COMA convergence evidence. Its Q
  critic is trained primarily on factual rollout returns and queries counterfactual quadrature
  points; therefore a Pareto win only admits a subsequent Q-ranking versus real paired-intervention
  alignment test. It must not directly trigger seed-13/23 expansion.
- Runtime evidence gates are part of the experiment rather than comments in YAML: paired-probe
  artifact/inner/outer hashes and decision, validation-only schedules, exact local actor fields,
  permutation invariance and the frozen five-point quadrature error all fail closed before or after
  training. The current mailbox mean summary is intentionally minimal; if Q/intervention alignment
  fails, a critic-only equivariant edge/message aggregation is the next model change to test.

## 2026-08-09 Provider Exploration Isolation Boundary

- Provider/model×effort exploration is background infrastructure work. A missing credential,
  endpoint failure, schema-adapter defect, registry capability mismatch or suite-lock mismatch may
  update endpoint/tooling health only; it must not update model competence and must never block the
  AutoRole experiment graph.
- The bounded v3 anchor makes no warm-cache, TTFT or cost claim. Those fields remain `unknown`
  unless a real response exposes explicit cache disposition, streaming first-token timing or a
  receipt/frozen pricing rule. Historical DeepSeek connectivity is endpoint-health evidence only.
- Do not create a Dashboard human action merely to obtain optional third-party credentials. The
  route stays parked and can resume with one low-risk independently graded call when a credential
  is already available.

## 2026-08-09 Reconstruction CTDE Interface Boundary

- The deployable QAT reconstruction cell can be reused without pretending its role scheduler is
  already learned. Freeze cell/task/message content and train a separate stochastic gate path;
  this isolates scheduling credit and keeps the resulting actor explicitly host-exploratory until
  its winning gate/latent decoder is exported and integer-tested.
- CTDE global information belongs only to the training critic. The reconstruction actor signature
  is fixed to local sensor, local mask, recurrent hidden state and received mailbox tensors. The
  critic may consume the full masked target and score mask, but neither is serialized into actor
  observations or the deployable checkpoint.
- Reconstruction reward must score only deliberately hidden values. Charging unmasked nodes would
  reward identity copying and dilute the communication mechanism; omitting their task loss while
  still charging realized node energy preserves the intended quality/resource tradeoff.
- The current reconnect still executes the frozen cell every host step before applying compute/task
  gates. It is valid for gate-credit feasibility, not proof of MCU conditional kernel skipping or
  energy savings. Deployment claims still require the previously planned true kernel-skip and PPK2
  gates.
- A final policy beating all-on does not prove PPO learned a useful schedule when the warm-start
  actor already beats all-on. The v1 matrix passes its deployment comparison but fails mechanism
  attribution: neither coefficient produces a final actor that dominates initialization in any of
  three seeds, and initialization dominates two final actors per coefficient.
- The provisional energy coefficient has no consistent causal effect under the current PPO credit.
  Paired coefficient-0.15 minus coefficient-0 energy deltas are positive in two seeds and negative
  in one; their mean is only `-0.000185`. Do not respond by increasing epochs or choosing another
  coefficient after seeing the matrix. Preserve the warm start and change the credit mechanism in a
  separately frozen experiment.
- The present centralized critic is `V(s)`, not `Q(s,a)`: it receives global target/mask features
  but no joint action. Expanding one team advantage across node log-probabilities therefore cannot
  be relabeled as COMA. COMA's known counterfactual baseline marginalizes one agent's action while
  holding the others fixed; adapting it to continuous Beta gates needs an explicit action critic
  and a validated integration rule ([Foerster et al., 2018](https://ojs.aaai.org/index.php/AAAI/article/view/11794)).
- Do not build that critic before proving the exact scheduler exposes a learnable causal signal.
  The first gate is a paired persistent intervention on one node/gate coordinate with common source, mask,
  topology and environment seed. Later action differences are downstream mediators and must be
  recorded, not falsely described as held fixed. No message/mailbox and other-node task effect means
  the continuous counterfactual route is rejected for this frozen content/scheduler.
- A primal-dual energy budget is useful only after action credit works. Constrained policy methods
  separate reward from a resource constraint, but changing the multiplier alone does not repair
  shared team credit ([Achiam et al., 2017](https://proceedings.mlr.press/v70/achiam17a.html)). A
  straight-through/soft scheduler remains a second route and must match exact forward execution
  before its gradients are trusted ([Jang et al., 2017](https://arxiv.org/abs/1611.01144)).

## 2026-08-09 Follow-Up Branch And Evidence-Retention Boundary

- Remote branch presence is not an instruction to merge every blob.  @yuanhao-bai's `713f59f`
  follow-up was reviewed file by file: it contains useful historical marker observations but no
  active firmware change, and its single processed-current session cannot satisfy the current
  raw-integrity, firmware-binding or continuous-role contracts.
- Do not cherry-pick a large raw measurement merely to preserve ancestry.  A compact commit SHA,
  raw SHA and explicit classification preserve the decision, while copying a 30.3 MB archive and
  several duplicate raster/vector plots would make cleanup and future evidence selection worse.
- Dividing a marked 256-repeat burst's total processed energy by 256 is only a provisional estimate.
  A deployable coefficient additionally needs an idle reference, a capture-bound build/image hash,
  validated conversion and intact raw counter/range/marker evidence.  The current raw32 analyzer
  provides those gates; the old official-session script is superseded rather than silently merged.
- Model/provider failures remain off the AutoRole critical path.  Authentication, endpoint health,
  response-schema adaptation, cache observability and model competence are distinct outcomes; only
  independently accepted task results may update a model-effort profile.
- `cached_tokens=0` is not a cache disposition.  Until a provider or adapter supplies an explicit
  hit/miss field, the normalized value must remain `unknown`; aggregating zero as a miss would
  contaminate routing evidence.  The v2 worker correctly made no new external call after finding
  this local telemetry defect.

## 2026-08-09 Semi-Automated Capture And Energy-Aware CTDE Boundary

- Unattended reflashing and automated measurement are separable. The project no longer requires
  repeatable automatic flashing before capture: try the current onboard J-Link once, move to a
  known-good DK once, then use one human flash plus agent-side hash verification and automatic
  PPK2 collection. Two failed read-only attaches or one failed manual verify end the route safely;
  they do not block host training.
- A host permission failure is not a target attach observation. The first OpenOCD command returned
  `LIBUSB_ERROR_ACCESS`; the privileged retry is the single counted hardware attempt. It reproduced
  3.300 V plus pre-DPIDR failure, so the current DK route is exhausted without destructive debug
  operations. Do not silently reinterpret enumeration or an unprivileged failure as another retry.
- The continuous-role trajectory is now a real validation artifact rather than a synthetic fixture
  or five discrete role repetitions. It binds 256 inputs and expected outputs in a fixed binary
  contract with independent input/output SHA-256 and device-oriented CRC32. Host verification
  cannot be promoted to firmware verification until an MCU replays it and returns the matching
  digest.
- A normalized action-energy penalty can move the continuous policy even with a short CTDE smoke:
  the matched `0.15` arm used 23.71% less normalized action energy than `0.0`. The coefficient uses
  a provisional profile whose compute term is measured but sensing/communication/message terms are
  proxies. Therefore the direction is useful for plumbing and optimization design, while its scale
  and ranking are not paper-grade energy evidence.
- The three-seed coordination smoke remains a failed convergence gate: seeds 7 and 23 do not beat
  fixed-half at coefficient zero, and neither matched arm passes all seeds. Do not add epochs or
  tune thresholds after seeing this result. The next algorithmic work is the source-safe UCI
  reconstruction CTDE reconnect, not expansion of this toy smoke.
- External provider exploration is a background routing task. A four-call anchor batch produced no
  accepted competence event: Sol hit a local schema boundary, Terra/Luna/DeepSeek returned JSON
  that failed the frozen exact-label grader. Cached-token zero is not proof of a cache miss when the
  provider does not declare cache status. Correct the local contract before spending more calls;
  none of these failures blocks AutoRole implementation or training.

## 2026-08-09 Capture, Calibration, And Routing Boundaries

- Repeatable sampling and paper-grade absolute energy are different gates. Counter-continuous PPK2
  samples can support provisional, same-fixture paired comparisons before an official-App export.
  `Calibrated=0` still forbids an absolute-energy paper claim until an independent conversion check,
  controls and exact artifact/marker provenance pass.
- An official Nordic export compares the third-party decoder with Nordic's decoder on the same
  instrument; it is useful but not independent electrical calibration. A precision known load
  directly bounds conversion/linearity error and is an accepted alternative. Neither should be a
  Dashboard human action until the experiment reaches the paper-evidence gate.
- The rejected external-debug route must not remain an active blocker. Use the onboard J-Link in
  the fixed J2/P22 topology, and migrate the measurement image to another known-good DK if the
  node-0 target/interface reconnect defect persists.
- Five independent power cycles are statistical repeats, while the millions of samples inside each
  cycle are within-cycle observations. The completed five-role series exercises discrete schedules;
  it cannot establish a dynamic continuous latent trajectory. That requires a hash-bound sequence,
  byte-exact direct-action/latent-decoder controls and per-cycle paired differences.
- A declared arm registry, endpoint health and competence evidence are separate. The project now
  has 29 registered model-effort arms, but only eight native GPT-5.6 arms and two explicitly enabled
  DeepSeek arms currently have a usable route. ZAI balance failure and MiMo/MiniMax authentication
  failures show those configured secrets are not presently usable; they are not model-quality
  judgments. Probe calls never update competence.
- Provider reasoning modes must be measured as distinct arms. On the same bounded survey, DeepSeek
  high effort spent 900 then 2,336/2,400 output tokens on reasoning and failed to return a complete
  answer, while non-thinking returned a complete response in 9.80 s. One task is only a routing
  observation; it cannot establish a general winner.

## 2026-08-09 Energy-Feedback And Concurrent-Debug Boundary

- SB40-open P22 wiring does permit current sampling while the J2-powered interface MCU/J-Link is
  alive. A complete 24 s sample stream and simultaneous probe open establish concurrency; the
  repeated pre-DPIDR failure is a target/interface attach defect, not evidence that profiling and
  debug are fundamentally mutually exclusive.
- A current trace without firmware markers or SWD/UART semantics cannot be promoted to model-energy
  evidence. The new 846.93 uA powered mean is only a diagnostic operating regime; it must not update
  the measured role/operator coefficients.
- Energy-event extensibility requires a stable denominator. Schema v2 therefore freezes an explicit
  normalization reference while adding received traffic, role update/switch and recovery terms.
  Otherwise enabling one newly measured term would silently rescale every existing reward even at
  an unchanged coefficient.
- Counted activity and priced activity are separate. The environment now records all five event
  classes, but coefficients without isolated PPK2 evidence remain exactly zero and are labeled
  `unmeasured_disabled`. This supports later calibration without presenting guessed values as
  energy measurements.
- Role-transition regularization remains an algorithmic penalty separate from physical energy.
  Charging the existing hold/switch penalty again as a measured event would double count it. A
  future nonzero role-update energy coefficient requires an actor/kernel-skipping measurement, not
  just a gate change in the Python policy.
- Fault recovery is an edge-triggered event: it is emitted once after a node that was actually
  disconnected recovers. Repeated `recover()` calls or later steady-state steps do not incur the
  event again.
- The Chinese dashboard is an operational view over compact generated state, not a source-code or
  raw-artifact server. Its `0.0.0.0` binding has no authentication, so only non-secret summaries may
  enter the published directory and the service should be stopped when remote access is unnecessary.

## 2026-08-09 Host-Control And Monitoring Boundary

- J2 and PPK2 enumeration can be checked without serial permissions, but PPK control and UART log
  collection cannot. `/dev/ttyACM*` is `root:dialout` mode `0660`; normal membership plus a new
  login session is the durable fix. Do not use a failed serial open as evidence about P22 wiring,
  target current or SWD.
- The SB40-open topology is specifically intended to allow simultaneous operations: J2 powers the
  interface/J-Link domain while PPK2 Source Meter powers and samples P22 `VDD_nRF`. The remaining
  question is repeatable target attach under that concurrent power state, not a fundamental
  prohibition on profiling while J-Link is connected.
- The project dashboard serves only its generated dashboard directory, not the repository root.
  Binding it to all interfaces makes LAN/Tailscale access possible but provides no authentication;
  it must contain no secrets or raw logs and should be stopped when remote visibility is not
  needed.
- The session-start failure was a ResearchOps packaging defect, not an AutoRole hook: the source
  marketplace installed `hooks/hooks.json` with `python` and Gemini event vocabulary. The host has
  only `python3`. Source installs now use the same Python 3/auto-detected Codex hook as packaged
  Codex artifacts, with a regression assertion preventing the two files from diverging.

## 2026-08-09 Fixed-P22 Reconnect Boundary

- USB enumeration is not target connectivity. After physical J2 cycles, the nRF5340 interface MCU
  still exposes the expected SEGGER/VCOM/mass-storage functions and reports a 3.300 V probe-side
  `VTarget`, while SWD fails before DPIDR and the target UART is silent.
- One successful attach/program/verify after a J2 replug is not an unattended flashing contract.
  The next attach failed, and repeating the physical cycle did not restore either read-only SWD or
  cold-start UART. Do not erase or program again until a read-only attach passes.
- A stable provisional current around 0.84 mA shows that the P22 target rail is drawing power; it
  does not establish which firmware is executing or that reset/clock/interface routing is valid.
  Semantic execution still requires UART/markers or a successful debug read.
- The current Genesys Logic `05e3:0610` hub does not advertise compatible per-port power switching
  to privileged `uhubctl` 2.6.0. Automating this fault therefore needs an independently powered
  external probe/interface path or purpose-built switching hardware; unsupported hub commands are
  not a safe substitute.
- Failed reconnect captures are diagnostic only: they have complete raw streams but no artifact
  binding, marker framing or calibrated PPK metadata. Retain compact hashes and observations, not
  the multi-megabyte raw files.

## 2026-08-09 Fleet Rollback And Simulation Boundary

- A filename or manifest declaration is not a rollback path. The host must bind and freshly rehash
  the exact prior confirmed image, and its SHA must match the device hash expected before the
  rollout starts. This closes artifact availability only, not the target's ability to restore it.
- Pre-confirmation and post-confirmation failures need different policies. A node known to be
  unconfirmed can use the bound rollback image; a node whose confirmation may have persisted must
  be quarantined for reconciliation rather than falsely labeled rolled back.
- Canary/batch orchestration is now executable only as an in-memory state machine. Deterministic
  30-node success and fault reports validate ordering and policy, but they do not attest transport
  availability, hardware UID, running hash, self-test, Flash atomicity or MCUboot behavior.
- OTA consumes a different capacity envelope from maximum single-image inference. The fresh BLE
  SMP application has 275,824 B of margin-aware slot headroom, whereas the no-OTA image has
  985,992 B in the single-image profile. A near-Flash-limit model therefore cannot silently inherit
  the OTA slot layout.
- Zephyr commands must use the cached paths emitted by `scripts/setup_zephyr.sh`. The older
  `$HOME/zephyrproject-3.7` example prevented west from loading the `build` extension and has been
  corrected in `PLAN.md`.

## 2026-08-01 Graph-Propagation And Reconstruction-Q7 Boundaries

- Integer parity and quantization quality are separate gates. The fixed-Q0.7 seed-23 model was
  perfectly reproducible yet placed `40.80%` of task outputs at an int8 boundary. No parameter
  array touched an int8 boundary, so enlarging task semantic range is better targeted than a
  blanket weight-scale change for this defect.
- Output semantic scale is part of deployment identity, not evaluation post-processing.
  `continuous_q7_task_scale_v3` keeps internal Q0.7 arithmetic and changes only task-byte meaning;
  its log2 scale participates in checkpoint initialization evidence, exported macros, deployment
  hash, static graph and quality/resource compatibility. A consumer that ignores the macro is
  incompatible even though the raw C++ kernel returns the same int8 type.
- The scale-2 candidate is a bounded improvement, not a final quantizer. It wins all three matched
  seeds, reduces mean RMSE by `9.82%` relative to v2 QAT and recovers `82.04%` of the PTQ loss, but
  remains `9.33%` behind matched float. Wider scale, learned clipping and affine per-layer methods
  remain alternatives only if another validation-bounded screen justifies them.
- Learning-rate adjustment did not explain the Q7 gap. Under the same seed/budget, the existing
  `2e-4` beat `5e-5`, `1e-4`, `4e-4` and `8e-4`; spending more optimizer search before repairing
  the visibly saturated output contract would have been lower-value.
- A virtual adjacency swap is not an information-learning experiment. A defensible synthetic
  entry task must jointly define how values propagate and which directed messages are available,
  preserve split/reset causality, and label the graph nonphysical. The new graph-distance mode
  supplies that constructed task; its near-exact neighbor-regression recovery proves incremental
  information exists by construction, not that a real deployment has that propagation law.
- A host auxiliary decoder cannot support a firmware accuracy claim. Reconstruction selection now
  uses the exported `model.task_head`, and every comparison pairs the same masked validation target
  with messages enabled and forced local-only. The three-seed gain permits quantization work and a
  bounded CTDE reconnect; it is not convergence, physical-topology fidelity or a global optimum.
- Direct PTQ creates a material accuracy loss on the current reconstruction endpoint. Four epochs
  of fixed-Q0.7 QAT recover 59.39% of that mean RMSE loss across all three seeds, but the remaining
  mean gap is 0.08999 RMSE, or 21.09% relative to the matched float control. “Integer exact” means
  the deployed arithmetic matches the QAT graph; it does not mean QAT has recovered float quality.
- Quantization comparisons must include an equally trained float endpoint. Comparing a freshly
  fine-tuned QAT branch only with its earlier float parent would mix training budget and precision.
  The strict report now binds the common parent plus 4 epochs, 4096 steps/epoch, `2e-4` learning
  rate, task construction and objective weights for float/PTQ/QAT.
- Header dimension guards are useful acceptance failures. The first C++ harness rejected its own
  stale 3/2 sensor/task defaults against the selected 1/1 header; supplying all dimensions from the
  header then yielded exact three-step parity. Never disable that guard to make a generated model
  compile.
- CMSIS availability and CMSIS selection are separate. Zephyr needs the CMSIS-NN extra Kconfig
  fragment in addition to the CMake kernel flag. For this small selected cell, CMSIS costs 2,520 B
  Flash and 192 B static SRAM over scalar; only matched board latency and PPK2 energy can decide
  whether that overhead is useful.
- Sequence resets include model-internal duty credit and retained head-output caches, not only
  hidden tensors and mailboxes. Reconstruction evaluation now resets all of them on both ablation
  paths. Integer routing also compacts valid neighbors after dropped-slot holes exactly like the
  tensor/firmware mailbox path.
- Generated experiment evidence should retain the smallest reproducible endpoint: three matched
  seed checkpoints/reports while selection is active, one representative exported header, one
  scalar/CMSIS ELF+HEX pair, and compact summaries. Superseded epoch probes and temporary build
  trees are disposable after their aggregate is recorded.

## 2026-08-01 Neighbor Information And Topology-Domain Boundaries

- A local critic and a team return are not an IPPO implementation. Per-node actor/critic samples
  require per-node rewards and values in GAE; team aggregation belongs to centralized-team-value
  variants such as the current RMAPPO path. Correcting this contract did not rescue the current
  Intel task, but prevents every later IPPO comparison from learning against the wrong target.
- A neighbor-dependent task must pass a cheap validation-only information gate before CTDE budget is
  spent. Absolute AUPRC alone is misleading under imbalance, so report AP lift over prevalence and
  normalized lift. UCI PS1's negative lift rejects the current label/channel pairing; KAIST's
  positive lift survives that gate but its 93.33% prevalence still requires imbalance-aware
  evaluation and cannot serve as the sole main result.
- Training on a real correlation graph and evaluating on episode-random communication graphs is a
  topology domain shift, not a clean test of role credit. Intel real-graph content gains collapse
  from `+0.01617` to `+0.00302` when schedules are paired. Replacing only adjacency during training
  is worse: event propagation still follows the physical data, so arbitrary neighbors are often
  statistically irrelevant. Virtual tasks must synthesize signal propagation, missingness and graph
  provenance together.
- Edge orientation is a data contract. AutoRole uses `edge_index[0]=source`,
  `edge_index[1]=destination`, and receiver-centric incoming mailboxes. Reversing the virtual kNN
  pairs silently produced a zero-indegree node even though the undirected-looking graph appeared
  connected. Every generated directed view now needs an exact edge golden plus post-build indegree
  validation.
- Adding required mask-channel or topology-schedule provenance changes checkpoint compatibility.
  The multi-task parent schema is therefore v3 rather than silently tightening v2. Existing v2
  smoke checkpoints must not be presented as initialization-eligible under the new contract.
- Tuning gates cannot create missing message content. A 48-update RMAPPO gate run, a supervised
  content fine-tune, a bounded CTDE reconnect and corrected-IPPO diagnostic isolate distinct layers.
  Only the real-graph content stage improves; neither reconnect transfers the gain. The next useful
  task change is neighbor-dependent reconstruction/prediction/localization with paired topology,
  not more PPO epochs on the same injected event objective.
- Replay schedules are generated evidence, not raw sensor data. Once the exact schedule SHA-256,
  episode count, seeds, topology/fault contract and source revision are retained, embedding every
  episode in every report is redundant. Compact reports retain metrics and curves while materially
  reducing stale-output accumulation.

## 2026-08-01 Corrected Float-To-QAT And Checkpoint-Selection Boundary

- A deployment-facing config may enter with QAT enabled, but stage names alone do not reset nested
  configuration. The previous resolver leaked Q7 fake quantization into student and AutoRole, so
  the old `0.937205/0.955060` comparison did not contain a float actor at all. All conclusions based
  on that comparison, including robust `0.666607`, are invalid. Non-QAT stages now force
  `enabled=false, mode=float` and remove the sensor-input QAT contract; only the QAT stage enables
  fixed Q7 and binds the train-fitted front end.
- Host FP32 or AMP FP16 is optimization machinery, not the deployment dtype. The bridge is a
  genuinely float parent, firmware-aligned QAT, an exported schema-versioned raw-channel affine
  front end, and bit-exact Python/C++ integer parity. The selected 99,799-parameter wide cell has
  float/QAT validation AUPRC `0.999968 +/- 0.000031` / `0.997828 +/- 0.002112` across three folds
  and three seeds under the common 24-epoch cap, so the remaining mean Q7 gap is about 0.00214 on
  this task.
- “Train for 24 epochs and save the last state” is not a convergence protocol. Wide final-state
  QAT degrades from eight-epoch `0.953695 +/- 0.073841` to 24-epoch
  `0.880830 +/- 0.153417`, including one 0.52076 validation run, even though per-epoch validation
  contains states above 0.99. Validation-only earliest-best selection raises the same nine-run
  result to `0.997088 +/- 0.002168`. Test remains excluded from selection.
- Resume is accepted only when the full stage contract still matches. A current-source rerun of
  fold-2 wide reused all 12 stage/seed checkpoints in 1.7 s and reproduced mean validation AUPRC
  `0.998394`; it did not silently restart training or select from test.
- Selecting only the final QAT state was not the only optimizer hazard. Under final upstream
  parents plus validation-selected QAT, deep-3/deep-4 reach `0.977895 +/- 0.046386` /
  `0.975470 +/- 0.050033` across three folds by three seeds and are both dominated by compact
  baseline. Deep-3 fold-0/seed-7 collapses at float AutoRole (`0.212663`) before QAT recovers only
  to `0.847176`; deep-4 fold-1/seed-13 has float `0.999148` but QAT only `0.836679`. These are two
  different failure locations and do not support a blanket depth verdict.
- A staged parent is also a model-selection decision, but its own best validation checkpoint need
  not produce the best downstream QAT model. Upstream `best_val` hurts compact and helps wide and
  deep-4. The official scheduler therefore defaults upstream stages to `final`, records an explicit
  override, and always selects the policy from downstream QAT validation rather than test.
- Compact, deep-4 and wide form the current three-point resource-quality Pareto set, not competing
  claims of one global optimum. Their common-cap QAT validation AUPRC is
  `0.986483 +/- 0.012140`, `0.992912 +/- 0.011184` and `0.997828 +/- 0.002112`; exact CMSIS images
  use 35,236/130,788/131,268 B Flash and 14,092/14,412/14,540 B static SRAM. Deep-3 reaches
  `0.986147 +/- 0.007982` only after targeted cap extension, still slightly below compact with much
  larger resources, so it is rejected for this task rather than rejected as a general depth claim.
- Extending only cap-hitting QAT runs to 48 epochs is a sensitivity diagnostic. It changes wide to
  `0.998047 +/- 0.001572` but does not alter architecture membership or the validation-median wide
  checkpoint. The comparable headline remains the uniform 24-epoch cap; adaptive extension must be
  declared in advance before it can become a locked training protocol.
- Reducing clipping is insufficient. Corrected robust-symmetric preprocessing lowers fold-0 Q7
  out-of-range values to 0.0570%, but float AutoRole itself falls to
  `0.884486 +/- 0.004863` versus standard `0.996725 +/- 0.002176`. It is rejected before spending
  further QAT budget; the interface remains reversible.
- Tiling and row batching change scratch, weight traffic and code overhead, not physical Flash
  capacity. At roughly 985k parameters every sampled scalar/direct shape satisfies a 32 KiB
  release reserve, while CMSIS tile-16/message-batch-2 needs a smaller sampled boundary:
  984,095 parameters fit with 244 B release headroom, and a different 984,263-parameter shape is
  four bytes over. Shape-dependent code/alignment means parameter count is necessary but not a
  sufficient capacity oracle.
- Fixed Q0.7 stays selected because it is bit-exact and corrected QAT nearly preserves quality,
  not because it is a mathematical optimum. If a later retained architecture exposes a material
  validation gap, learned clipping/step-size methods such as
  [PACT](https://arxiv.org/abs/1805.06085) or [LSQ](https://arxiv.org/abs/1902.08153), or the
  integer-only affine multiplier/shift contract of
  [Jacob et al.](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html),
  are replaceable candidates and must receive matching Python/C++ goldens.

## 2026-08-01 Causal Evaluation And Evidence Invalidation

- A recurrent model cannot be evaluated by selecting widely spaced class-balanced timestamps and
  resetting state at every index gap while calling the result sequence performance. The old capped
  evaluator did exactly that. `causal_recurrent_evaluation_v2` instead selects one contiguous
  window containing both classes and resets only at a true sequence boundary.
- Evaluation protocol, checkpoint SHA-256 and evaluation SHA-256 are part of training/deployment
  lineage. Re-evaluation may replace only derived metrics, never checkpoint weights, and it must
  fail closed on config, split, chain, parent or processed-data mismatch. Eight stale official
  stage trees were removed after such a data-fingerprint mismatch; assigning them new metrics would
  have fabricated provenance.
- The earlier approximately 0.998 PM single-point conclusion was invalid. The subsequent
  one-epoch/final-only causal screen measured QAT AUPRC 0.63505 baseline, 0.92577 wide-2, 0.52160
  deep-3 and 0.52895 deep-4; it is retained only as an undertraining/checkpoint-selection
  diagnostic. The corrected float-stage and validation-selected results at the top supersede it
  for current model selection.
- The original one-epoch cross-fold causal results exposed an apparent QAT bottleneck, not an
  export-arithmetic defect:
  full-channel Fire test AUPRC changes 0.83849 AutoRole -> 0.44711 QAT, and PM-only changes
  0.87914 -> 0.44755. Integer export still matches the Python reference exactly, so the next
  experiment had to improve the learned quantized model rather than relaxing parity. The
  corrected validation-selected section above records the completed diagnosis and supersedes this
  as a current bottleneck claim.
- Conditional head scheduling is now measured with coverage-adjusted metrics. Reporting only the
  active subset is optimistic selective evaluation; skipped task outputs must incur an explicit
  abstention penalty. The current scheduled candidate saves head work but reduces calibrated F1,
  so it remains a tradeoff rather than a winner.

## 2026-08-01 MetroPT-3 Online Virtual-View Boundary

- One physical APU with fifteen local channels must stay one physical node. Seeded lag/gain/noise
  views and their connected policy graph are augmentation/domain randomization, not sensors,
  geometry or physical topology.
- Full eight-view MetroPT-3 `x+mask` would use 1,456,270,080 B. Compact reset-safe intervals plus
  on-demand generation use 61,440 B for a 64-step `x+mask` window, 63,488 B with event targets and
  252,416 B for all current temporal multitask arrays. Absolute time/node/channel keyed noise makes
  overlapping windows order-independent and exactly repeatable.
- Online virtual views solve the `time x virtual-node` expansion only. The processed source NPZ is
  still loaded as a whole; observed peak RSS is roughly 305 MiB unnormalized and 521 MiB normalized.
  A later disk-backed source adapter is justified only if source residency becomes the next actual
  bottleneck.

## 2026-08-01 Intel Graph And Exploratory-Training Boundaries

- Long topology/RL comparisons need a hashed experiment contract, not only a copied shell command.
  Replay PPO now consumes schema-checked YAML defaults and appends the actual CLI afterward, so a
  deliberate override is visible and deterministic. Mutation controls remain command-line-only;
  an experiment file cannot silently choose output paths, save policies or disable dry-run safety.
- A larger resource coefficient is not a substitute for causal credit. In the 12-update hybrid
  validation pass, coefficient one raises mean direct energy from 4.326 to 4.474 uJ and leaves
  latent energy effectively unchanged at 3.133 uJ while slightly lowering both AUPRC values.
  Wider coefficient sweeps are rejected until the decoder/action path changes.
- Holding a sampled role is also not yet conditional inference. The checkpoint-only schedule sweep
  still runs the actor every step, then reuses gates. Direct periodic-8 reduces the action-energy
  proxy by 2.23% but loses 0.167 AUPRC; event triggers at roughly one-third update rate beat the
  closest periodic-4 quality but do not beat every-step. MCU compute savings require a cheap trigger
  that bypasses actor/head kernels and has integer/C++ parity.
- Locked test must be mechanically downstream of a valid validation metric. The first locked Intel
  report used an invalid selective-only AUPRC because task-off nodes were represented as NaN and
  discarded. Its 0.5635 validation / 0.2760 test AUPRC and threshold calibration remain historical
  defect evidence, not system-quality or model-selection evidence. The corrected protocol treats
  task-off as the environment's actual zero output and reports selective quality separately. Do not
  reopen test after repairing this contract; a future task/policy needs a fresh preregistered lock.
- The Intel train/validation split is a defensible chronological stress test, but not an
  identically distributed split. Validation missingness rises from 36.54% to 42.17%, and its
  temperature/humidity/voltage means shift by 0.84/0.99/1.41 train standard deviations. Injected
  event prevalence changes by only 0.44 percentage points. The first remedy to test is therefore
  deployable local temporal centering and mask-aware robustness, not validation-fitted global
  normalization or another test-set calibration. Split audits default closed against test.
- A baseline name is part of the CTDE contract. The historical `local_event_score` standardized
  across all nodes at the same timestep and therefore was centralized despite its name. It is now
  a strictly local monotonic score, while the cross-node variant is named
  `centralized_spatial_event_score`. Graph baselines must aggregate incoming sources for the
  repository's source-to-destination edge convention. Historical smoke baseline values using the
  old implementations must not be cited as decentralized comparisons.
- Distribution drift does not by itself select an invariant front end. On the injected Intel task,
  task provenance names temperature as the signal channel. Its local current value ranks events
  better on validation than train (AUPRC 0.288 versus 0.275), while causal EMA, last-delta and
  one-hop residual scores all degrade. The locked-test collapse is therefore not reproduced by
  train/validation feature ranking. Do not add temporal centering to Python or firmware for this
  task; next isolate short-episode and topology-schedule variance using validation only.
- Short replay windows materially inflate selective interpretations but are not the whole problem.
  Across three paired 64-episode validation blocks, direct and latent system AUPRC stabilize at
  0.237/0.207, while a schedule-matched local-current score reaches 0.280. The existing gate-only
  PPO is therefore dominated in task quality on this injected task (energy is not assigned to the
  local probe yet). Run one longer-budget coordinate; if it remains below the local baseline, stop
  tuning this task and move role learning to a neighbor-dependent missing-information objective.
- AutoRole mailbox rows are receiver-centric: `edge_index[0]` is source and `edge_index[1]` is
  destination. Any real-data adapter must cap indegree, not outdegree. The earlier Intel kNN graph
  violated this and could be silently truncated downstream; corrected preprocessing refuses such a
  mismatch and regenerated all dependent exploratory checkpoints.
- Registered coordinates support a real-geometry-derived policy graph, not a measured RF-link
  claim. Intel's published connectivity is an all-period average and also is not a packet trace.
- Connectivity must be checked after applying the mailbox degree bound. A mathematical star or
  mesh that is connected before per-receiver truncation is not valid deployment evidence when the
  realized mailbox graph is disconnected. Exact families now fail when impossible; a requested
  random-connected graph is constructed from a bounded connected backbone before extra edges.
- The first Intel virtual/hybrid probe is rejected evidence because it included these disconnected
  realized graphs. Only the rerun rooted at `intel_event_connected_v2_20260801`, with held-out
  `line` and zero disconnected manifests, may be cited. Its graph/source windows remain paired
  across methods, seeds and energy coefficients.
- Dataset splits require one global validation pass. Per-split bounds and uniqueness checks do not
  prevent train/validation or validation/test overlap; processed save/load and replay now reject
  any cross-split intersection before writing or evaluating an artifact.
- Synthetic event labels must be generated independently per split and injection must not turn
  missing source values into observed inputs. Full labels may still supervise missing-information
  recovery when the input mask stays untouched.
- The three-regime Intel probe changes hop and payload accounting as intended, but its task-score
  differences overlap three-seed variation. A four-update resource penalty that does not move
  realized energy is evidence of insufficient optimization/credit, not evidence that energy is
  irrelevant or that coefficient zero is optimal.

## 2026-08-01 Train-Time Dynamic Role Holds

- A held role gate is not a newly sampled action. PPO must retain held-step rewards in the return
  but mask those steps out of the likelihood and entropy objective. Normalizing advantages over
  all timesteps would also let held entries distort the accepted-action scale; normalization now
  uses accepted updates only.
- The batched controller preserves one reset-safe state machine per replay environment and applies
  periodic/event decisions independently per node. Transition penalties are subtracted before GAE;
  default `every_step` plus zero penalties remains behavior-compatible with prior runs.
- A paired one-seed/eight-update PM probe measured update rates 1.0000, 0.2500 and 0.2357 for
  every-step, periodic-4 and event hold. Final AUPRC was 0.6104/0.6586/0.6338 and the energy proxy
  3.3718/3.3806/3.3790 uJ. Every variant lost AUPRC from its own initialization, so this proves the
  action/likelihood interface only; it does not select a schedule or establish energy savings.
- The recurrent actor still runs and proposes gates every step. A hold can reduce role transitions,
  but it saves MCU compute only after a cheap trigger can bypass actor/head kernels and that path is
  covered by the integer/C++ contract.

## 2026-08-01 Capacity, Tiling And Fleet Boundaries

- Dense output tiling bounds accumulator/scratch SRAM; it neither stores more than physical Flash
  nor automatically lowers energy. Tile 16 is a better static-memory point than tile 64 in the
  current CMSIS build, but only board energy x latency can decide between it, scalar and direct DSP.
- Whole-graph lifetime reuse and architecture depth/width are separate search axes. Deep-narrow can
  lower live activation while increasing host latency, so neither parameter count nor width alone
  defines a maximum deployable model.
- The old width-289 result was only a coupled-width boundary. The final source-bound multi-axis
  brackets use shape `(320,16,128,m,3)`: scalar `m=8` exports 1,019,575 parameter/bias bytes and
  links at 1,048,496 B Flash while `m=9` overflows; direct-SMLAD `m=7` links at 1,048,128 B while
  `m=8` overflows; CMSIS tile-16 `m=2` exports 1,016,851 bytes and links at 1,048,244 B while `m=3`
  overflows. These are clean build-only physical-Flash observations with zero reserve, not release
  candidates, boot/run proofs, quality results or global optima. Bootloader, settings, radio,
  instrumentation, stack and future code need explicit margin.
- Parameter count alone cannot rank equal-capacity shapes. Around 1.019 M parameters, successful
  direct-DSP links span 15,804--17,108 B static SRAM, 1,540--3,140 B inference workspace and
  1.02--1.55 M full-mailbox MACs. Capacity search must therefore keep shape, linked sections,
  liveness scratch, MACs, latency, energy and task quality as separate axes.
- For the same 99,895-parameter deep-3 graph, scalar/direct kernels link at 128,824/128,912 B Flash
  with 14,412 B static SRAM and 572 B workspace. CMSIS tiles 4--128 all link at 131,312 B, while
  total workspace grows monotonically from 588 to 1,084 B. Tile 4 is the static-resource minimum,
  not an energy or latency optimum; only a released-board PPK2 comparison can choose a kernel/tile.
- Capacity rows now bind the generated header, Zephyr ELF and HEX by exact path, byte size and
  SHA-256. A report whose artifact changed or whose identity-scoped path is wrong is rejected,
  preventing an old build directory from being silently joined to new quality evidence.
- The first source-bound three-seed QAT/resource join used one continuous-role
  `continuous_q7_v2` deployment hash on both sides, but its one-epoch parents and final-only QAT
  selection make its 0.63505/0.92577 baseline/wide values diagnostic only. The corrected
  float-stage, validation-selected comparison at the top supersedes it for model selection; the
  completed matched rerun admits deep-4 and rejects deep-3 on the current PM objective.
- Training resume is evidence only when checkpoint hash, data fingerprint/split, stage chain,
  stage-resolved config, parent checkpoint, epochs, requested step budget, device and seed all
  match. The stricter gate rejected the older stage set, completed one fresh 48-stage run, then
  reused all 48 stages with zero retraining. Silent reuse would have preserved materially different
  older numbers, so the rejection was decision-relevant.
- Shape-only deterministic weights may establish linked size, but cannot close training-to-firmware
  provenance. The retained Pareto report instead exports the validation-median QAT seed for every
  candidate, checks Python integer parity, links it and records checkpoint/manifest/evaluation,
  source/toolchain snapshot, quantized header and flashable Intel HEX hashes. ELF is explicitly a
  non-reproducible diagnostic artifact because build paths can change its debug sections while the
  actual HEX image remains identical.
- A fleet plan is not OTA. Identity- and hash-checked canary batches are useful now, but a deployable
  updater additionally needs production signing, an authenticated transport executor, test-boot
  confirmation, health policy and interruption-tested rollback.

## 2026-08-01 Role And Mailbox Numeric Contract Audit

- Green Python/C++ tests are insufficient when both oracles encode the same wrong semantics. The
  legacy reference and firmware previously decoded every role logit as a continuous gate even
  though Python selected a soft mixture of discrete role behaviors. Legacy now uses one exported
  unsigned-Q8 action table, hard argmax forward selection and a soft straight-through gradient.
- Continuous Q7 gates are not exactly `(latent + 1) / 2`: signed Q7 integer `q` maps to unsigned
  gate `q + 128`, hence normalized Python gates divide by 255. The difference is small but affects
  traceability and action parity.
- Slot position must use the firmware integer formula. Floating `(slot + 1) / slots` rounded the
  six-slot sequence to `21,43,64,85,107,127`; firmware floors it to
  `21,42,63,84,105,127`. QAT export now exercises three non-empty slots and fails on an action or
  tensor mismatch. Deployable training also uses firmware's constant link quality; dataset edge
  weights remain an explicitly nondeployable host option until measured link quality enters the
  MCU input contract.

## Skill Failures

- 2026-08-11: Rechecked the `AGENTS.md` paths before AR-P0-005 evidence-registry work; both
  `superpowers` and `planning-with-files` are unavailable. Continued with the repository's ordinary
  test-first workflow and planning files.
- 2026-08-11: Rechecked the `AGENTS.md` paths before AR-P0-003 documentation alignment; both
  `superpowers` and `planning-with-files` are unavailable. Continued with the repository planning
  workflow and no implementation/research execution.
- 2026-08-09: Required `superpowers` and `planning-with-files` skill paths remain unavailable at
  their `AGENTS.md` locations; continued with the repository planning files and the installed
  `research-engineering` evidence workflow.
- 2026-08-10: Rechecked both required paths before the node-3 reward-feedback phase; both remain
  unavailable. Continued with repository planning files plus installed `research-engineering` and
  `experimental-research`. The latter's capture helper exists only inside the installed skill, not
  at repository path `scripts/capture_run.py`, so captured smoke manifests use the installed path.

## 2026-08-10 Residual Selector v2 Pending-Plan Boundary

- A self-consistent residual-selector YAML is not sufficient evidence. The pending plan externally
  pins the YAML file and canonical hashes, upstream positive task result, v1 negative result,
  S1/S2 artifact/manifest/trace, official archive bytes, numerical source files and `uv.lock`.
- The plan is deliberately non-executable: it opens no archive member, authorizes only subjects
  S1/S2, keeps S3/S4/test false and emits `ready_to_execute=false`. Its independent GO permits only
  a subsequent source/contract freeze. It must not be reused as authorization for a formal run.
- Reloaded seed, route claim, dataset/classes, nested group count, forbidden-source list, payload
  budget, failure scope and output-path attacks all fail. Some fields are protected by the external
  canonical pin rather than duplicate semantic checks; this is acceptable for the immutable plan,
  but the executor must still rederive decisions and protect plan keys from unbound-result
  collisions.

## 2026-08-10 Release Frontier Source-Binding Boundary

> The source-binding rule remains current; the numerical `28/48` and `208 B` values below are a
> historical pre-G0 observation. The latest source-bound rebuild supersedes them with `24/48`,
> zero release-fit CMSIS rows and `428 B` minimum release headroom.

- A fixed report SHA does not establish a current-firmware resource result. The report's own
  `build_source_snapshot` must be compared to every current source file it lists; otherwise later
  inference changes can consume a sub-kilobyte Flash margin without invalidating the certificate.
- The current-source rebuild preserves the old 28/48 release-fit count but reduces the tightest
  CMSIS headroom from 244 B to 208 B. This confirms that even a small deployment-contract change
  matters near the 32 KiB reserve and that historical linked sizes cannot be carried forward.
- Linked `static_used_bytes` is the whole RAM span and already contains required thread stacks,
  activation workspace and CMSIS accumulator. A certificate may check symbol containment and
  planner parity, but must not add these quantities to linked static SRAM again.
- A caller-provided table of zero LSB differences is not execution evidence. Only a source-bound
  certifier that compiles the kernel, executes the complete case matrix and independently verifies
  the resulting artifacts may emit release qualification; a pure numeric-table validator remains
  explicitly non-qualifying.
- Replaying only a sentinel is also insufficient: a substituted library can implement that single
  case and forge the remaining hashes. The consumer must replay the entire declared matrix and
  check the kernel scratch and real CMSIS symbol contract.
- An independent compile is not independent if it consumes producer-controlled wrapper or shim
  bytes. Canonical compiler commands, firmware/CMSIS sources, wrapper and non-CMSIS shim bytes must
  be checked on disk before and after compilation; CMSIS build directories must reject a shadowing
  `arm_nnsupportfunctions.h`.
- The resulting certificate proves current target-build resource evidence and host functional Q7
  equivalence. Temporary libraries are destroyed after in-window verification and are not durable
  artifacts; the certificate does not prove Cortex-M4 instruction behavior, boot, latency, energy
  or long-run stability.

## 2026-08-10 Residual Selector v2 Valid-Negative Boundary

- Adding a train-only static pair bias repairs part of the v1 representation defect but is not
  sufficient: v2 improves the additive-v1 relative gain by 1.2922 percentage points yet remains
  2.2565% worse than train-static, with no run/fold wins. Pair-change frequency alone is not useful
  role evidence when the resulting schedule increases task loss.
- The 16.12% target-aware oracle gain continues to establish counterfactual task headroom; it
  cannot rescue an allowed-local selector that fails every primary gain and coverage threshold.
  The negative conclusion therefore attaches to this frozen shared linear additive residual
  family, not to OPPORTUNITY, dynamic selection or pair interactions in general.
- S3 was already consumed for upstream task-route selection and S4 remains the only pristine
  subject. A failed S1/S2 mechanism gate cannot spend either namespace to debug itself. Any future
  pair-interaction route needs a new budget and pre-registration; it cannot be called a v2 retry.

- 2026-08-02: Required `superpowers` and `planning-with-files` skill paths remain unavailable at
  their `AGENTS.md` locations; continued with the repository's ordinary test-first workflow and
  planning files.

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

## 2026-08-02 P22/SB40 Measurement And Debug Boundary

- Reconfirming the open-SB40 wiring did not change the failure boundary. Fresh 3.0 V PPK2 windows
  passed raw continuity and sustained-current protection, and the exact onboard J-Link reported a
  3.300 V probe-side `VTarget` indication, yet SWD still failed before DPIDR. This rules out absent
  PPK output and absent J-Link enumeration; it does not prove signal integrity at
  SWDIO/SWDCLK/RESET. Do not erase
  or program until a read-only attach succeeds. The smallest next isolation is a node-0 J2 USB
  power-cycle while PPK2 is off, with switches and P22 wiring unchanged.

- Nordic's verified P22 arrangement is physically valid on this PCA10056 3.0.0: opening SB40 lets
  J2 power only the interface/J-Link domain while PPK2 Source Meter VOUT powers P22 `VDD_nRF` on
  the target side. PPK2 measures only the nRF52840 domain in this arrangement; it is not a separate
  voltage meter, and Source Meter evidence records the configured VOUT setpoint plus measured
  current. VIN remains disconnected.
- USB enumeration is not target-access evidence. The exact node-0 J-Link enumerated throughout,
  while SWD-DP access depended on the target power/debug state. A first powered window proved SWD,
  one-time recover, program, verify and reset. UART cold boot independently proved that the flashed
  v3 model ran from PPK power.
- Hardened nRF52840 debug needs UICR APPROTECT `0x5A`, not merely an erased `0xFFFFFFFF`. The
  production ELF's `SystemInit` reads UICR address `0x10001208` and writes it to the software
  APPROTECT disable register; the programmed value and FICR identity were read back after reset.
  This fixed reset-time relocking inside one power window but did not fix SWD-DP reconnect after a
  later PPK power cycle.
- The remaining failure is therefore narrower than “J-Link cannot coexist with PPK2”: coexistence,
  flashing and execution were all observed. It is specifically repeatable SWD reconnect after the
  measured target domain is removed and restored while J2 stays live. USB reset, serial-control
  toggles, connect-under-reset and 3.3 V did not fix it. Do not paper over this with unconditional
  mass erase or call the fixture fully unattended until the electrical/reset sequence is isolated.
- Firmware profile provenance must follow the build, not a caller label. The profiler now resolves
  the actual `weights_autorole.h` from the CMake cache, archives it, and rejects a trained header
  unless its embedded checkpoint SHA matches the supplied checkpoint. This prevents a valid ELF
  resource table from being accidentally attributed to different weights.
- Task-scale comparisons must normalize exactly the intended scale fields and nothing else. The
  refreshed reports bind topology, quantization contract, storage scale and a deployment hash that
  omits only the v2/v3 task-scale delta; unrelated deployment changes now fail the paired summary.
- Raw PPK2 current is intentionally unfiltered. Brief range-switch/inrush excursions up to
  410 mA appeared for at most 20 consecutive samples/0.20 ms, while steady model current was about
  1.5--1.8 mA in the telemetry-enabled exploratory image. The established 20 mA for 100 samples
  protection correctly distinguishes these impulses from a sustained fault. Current remains
  provisional while metadata reports `Calibrated=0`.

## 2026-08-01 Automation, Repetition And Raw-Retention Boundary

- “Unattended” must be scoped. The 2026-08-01 P21 fixture supported unattended power-cycle/capture/
  verify/analyze runs with unchanged node-0 firmware, but not replacement because
  `SW6=nRF ONLY` isolated onboard SWD. That route is now historical; the SB40-open P22 fixture
  keeps SW6 at `DEFAULT` and has a different, narrower post-power-cycle SWD reconnect blocker.
- A dedicated nRF52-capable probe on P18 was the proposed P21 switch-free reflash path. It remains
  an independently powered fallback, not a current prerequisite. Any debugger process must close
  before accepted energy regardless of which probe provides SWD.
- OTA preparation and OTA deployment are separate. Current work should preserve signed-image,
  identity, transport and rollback interfaces for future Dongles, but maximum-model and PPK2
  experiments remain OTA-free. A functional radio updater is retained only after authenticated
  upload, test boot, confirm, interrupted-update recovery and measured dormant/update costs pass.
- Three independent long power cycles are the default. Extend to five only when key CV exceeds 5%,
  the candidate gap is comparable to measurement variation, an integrity anomaly needs isolation,
  or a paper protocol requires it. The completed five-cycle marker series has only 0.11--2.17% CV
  on reported key metrics, so more repetitions would be low-value.
- Raw capture words are primary evidence until integrity, marker, calibration and derived-analysis
  gates pass. After a provisional series is aggregated, retain three reprocessable raw replicates
  plus every small manifest/analysis/hash; extra raw files may be deleted with an explicit
  hash-matched tombstone. Paper-eligible raw files require retention or a named external archive.
  Aborted and superseded traces are deleted after their durable finding is recorded.

## 2026-08-01 SW6, J2 And PPK2 Measurement Boundary

- `SW6 = nRF ONLY` intentionally disconnects the interface MCU, external memory, LEDs and the
  analog switch paths carrying UART/SWD/RESET to the nRF52840. LEDs going dark and node 0's onboard
  J-Link disappearing are therefore expected measurement-mode behavior, not evidence that the DUT
  firmware stopped. D0--D7 activity in the valid capture proves the target executed.
- J2 is the interface-MCU/J-Link USB connector. J3 is the target nRF USB peripheral connector and
  cannot replace J2 for onboard J-Link programming. The known-good J2 cable still exposes no probe
  while SW6 is in nRF-only; this excludes the cable without diagnosing a target fault.
- SW10 is the target-source selector. With SW10=`ON`, J2 does not replace P21 target power. The
  observed PPK-output-OFF + SW10=`ON` + SW6=`DEFAULT` state caused weak rapid LED flicker and no
  probe; it is now forbidden. A no-rewire flash keeps monitored PPK 3.0 V active while both domains
  are connected. A powered-off manual flash instead isolates PPK, selects SW10=`OFF`, and uses the
  standard J2 supply. PPK2's visible LED is not accepted as VOUT-state evidence; host commands and
  measured state are authoritative.
- A fixed node can remove the mechanical switch by staying in nRF-only and using an external
  nRF52-capable debugger on P18. It still needs a released SWD session and PPK power cycle before
  accepted energy. One PPK2 measures one board sequentially; rotating across five requires a
  break-before-make power/SWD/marker fixture rather than software alone.
- A host-side current cutoff must be calibrated against normal inrush. The initial five-sample
  threshold was too short: known-good P21 captures reach 186--230 mA but exceed 20 mA for only 42
  samples / 0.42 ms. A 100-sample / 1 ms persistence gate passes the normal surge and still bounds a
  sustained fault. With separated breadboard rails, that gate completed the 3.0 V trial at a 3.88 uA
  stable median. Instantaneous peak current alone must not be used to diagnose a short on this
  autoranging startup path.

## 2026-08-01 Energy-Credit And Multistage Training Boundary

- The first measured-compute feedback loop proves that direct gate actions can respond to a large
  penalty: five-seed mean realized energy falls 7.21% at coefficient 1.0. It does not prove an
  energy-optimal policy because sensing/communication/message terms remain placeholders, the task
  head is not physically skipped and the PPK profile is provisional.
- The latent-d2 actor changes measured compute energy by only 0.22% at the same coefficient, while
  shuffling its latent is nearly neutral. The next intervention is decoder credit and true
  conditional computation, not an unbounded coefficient sweep or a claim that latent roles work.
- More tasks do not automatically require a larger model. Scale should increase only when held-out
  learning curves show under-capacity after data/curriculum and optimization controls. Candidate
  axes include deeper/narrower temporal trunks, state/message dimensions, adapters/heads and
  conditional depth; every increase must re-enter QAT, Flash/SRAM/stack, latency and energy Pareto
  gates.
- Physical, virtual and hybrid topology are distinct provenance modes. Virtual views can teach
  masking, completion and invariance, and multi-hop teacher context can be distilled into local
  execution, but this is domain randomization—not a probabilistic guarantee of convergence to an
  unknown real topology. Each forwarded hop/byte must be charged and held-out graph/fault tests are
  required.

## 2026-08-01 Marker And Memory-Planner Boundary

- D0/D7 and D5 are capture framing; D1--D4 now bracket exact work. A fast D1--D4 interval shorter
  than 100 us is not corrupt framing. Such energy cannot be estimated reliably from one or two
  100 ksample/s points, so a microbenchmark must execute a marked batch and divide by its count.
- Static compute-graph lifetime analysis can predict activation/scratch aliases and help choose
  in-place, tile and chunk schedules. It cannot see Zephyr stacks, allocator/library internals,
  interrupt tails, radio buffers or hardware energy, so linker maps, stack high-water and board/PPK
  calibration remain independent acceptance gates.
- The v1 lowerer is intentionally limited to the export-compatible dense cell. Its
  `firmware_compatible` plan keeps C++ primary, secondary and CMSIS accumulator banks separate and
  exactly reproduces the current 180/256/436 B and batch2-tile16 212/128/340 B contracts. Conv,
  recurrent, streaming chunk and unified-arena candidates remain unsupported until a kernel alias
  contract and generated/hand-written firmware schedule exist; a candidate flag alone cannot make
  in-place execution safe.
- The first physical restore sequence proves why wiring stages should be paired: power-only and
  power-plus-logic have the same 3.878 uA median, then D0/D7 independently reproduce the exact
  preamble/open-gate contract before D1--D6 are introduced. A visible LED is not needed to prove
  execution when the current sample stream and GPIO framing close the same boot event.
- Alias intent in NAS metadata has no authority. The memory planner now records every candidate
  input/output alias and applies it only when the code-owned kernel contract plus liveness, dtype,
  shape and bank checks pass. Current dense/CMSIS plans apply no aliases and retain the measured
  180 B activation + 256 B scratch contract; a tested saturating pointwise kernel can reduce a
  32 B two-tensor arena to 16 B.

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
- D0--D7 are sampled inputs, not a programming transport. A reversible development path either
  keeps monitored PPK target power active during onboard-J-Link service, or isolates PPK and sets
  SW10=`OFF` before J2-powered service; it must never connect powered DK signals to an unpowered
  P21-selected target. Nordic's P21 guidance recommends powering
  the isolated rest of the DK through J2 in this arrangement, while the general current guide warns
  that USB/virtual-terminal activity can contaminate measurements. Therefore both J2-connected and
  J2-disconnected controls are required on this board; neither active SWD nor an open serial terminal
  is accepted as normal application power.
- Debug-in P18 permits an external programmer while the board is in nRF-only mode, but an active
  SWD session puts the SoC into Debug Interface mode and changes its consumption. External SWD can
  remove repeated cable/switch handling, not make simultaneous debugging an unbiased power trace.
- Wireless OTA is not a zero-cost replacement for SWD. The Zephyr 3.7 DK default reserves 48 KiB
  for MCUboot, 472 KiB each for primary/secondary images and 32 KiB for storage; an internal dual-slot
  release therefore cannot use the near-1 MiB model boundary. MCUboot RAM is boot-time rather than
  additive to application RAM, but BLE/mcumgr buffers and workqueue are resident, and radio plus
  Flash erase/write/verify consume update energy. Model-only, dormant-OTA and active-update power
  are separate measurement configurations.
- The historical `prj_ota.conf` did not enable a working updater. A clean build showed MCUMGR forced
  off because ZCBOR was missing; Bluetooth alone linked at 121,324 B Flash and 27,828 B static SRAM.
  The footprint-only repair linked at 160,492 B / 34,928 B but did not start Bluetooth. The retained
  explicit startup prototype calls `bt_enable()`, advertises the standard MCUmgr UUID and exposes
  only image management; it links at 166,176 B Flash / 36,336 B static SRAM versus the matched
  no-OTA application's 29,780 B / 13,516 B, an added 136,396 B Flash and 22,820 B SRAM. MCUboot is
  a separate 32,642 B / 22,592 B boot image whose RAM is reused after handoff. Sysbuild uses the
  bundled RSA test key. This closes default/OTA isolation plus build/startup plumbing, not
  authentication, upload, confirmation, rollback, interruption recovery or OTA power.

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

## 2026-07-31 Architecture, Tiling And Capacity Boundary (Historical Screen)

- This short-budget screen once suggested that the 3,799-parameter baseline saturated PM and that
  larger roughly 100k candidates were only capacity/operator probes. The later corrected
  float-stage, validation-selected run overturns that ranking: wide improves mean QAT validation
  AUPRC by about 0.0106 and is retained beside baseline on the resource-quality Pareto set.
- The historical depth-3/depth-4 ranking used final-only QAT and cannot establish that deep-narrow
  dominates wide. Those shapes remain valid resource probes, but architecture quality must be
  rerun under the same validation-selection protocol before choosing depth versus width.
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

- The current longest hand-written implementation is `src/autorole/train/replay_ppo.py` at 547
  lines; `scripts/hardware/search_capacity.py` is 539. The former 648-line deployment resource
  module and 617-line capacity script were split into responsibility-focused contract/layout/build
  modules. No hand-written file exceeds the enforced 600-line review ceiling.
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

## 2026-08-11 Mailbox/Schema Parity Boundary (AR-P0-004)

- The deployed dense Q7 mailbox encoder consumes fixed slot position, valid flag, age,
  constant link feature, payload width, and `max_neighbors`; changing a slot count changes
  the degree/position metadata and is therefore a model-input contract change, not merely a
  capacity setting. Exported headers and board-farm builds now bind the slot count.
- AR1 is the current USB-relay telemetry/wire version. `mailbox_schema=1` describes its
  fixed-slot Q7 mailbox and is intentionally not evidence that the planned bounded
  query/bid/evidence v1 protocol is implemented.
- Sequence admission is now fail-closed for active sender slots: equal, old, and ambiguous
  half-range uint16 values do not overwrite current payloads; forward wrap is allowed. A stale
  or malformed reception must not be counted as `RX_OK`.
- The audit remains a **mixed result, not final full transport parity**. The current firmware
  uses a constant link metadata feature, while Python can deliberately run an `edge_weight`
  simulation mode. That mode is not firmware-compatible. Also, physical AR1 slot placement is
  arrival-order dependent whereas simulation and integer trajectories use declared incoming
  topology order. No real-radio or out-of-order-arrival equivalence claim is authorized until a
  separately frozen slot-order/link-lowering contract and differential test exist.

### Superseding G0 conclusion (2026-08-11)

- The preceding mixed-result paragraph is superseded for the **current AR1/Q7 mailbox
  schema**. The frozen slot contract is `sender_id_ascending_compact_v1`: valid slots are
  compact, ordered by sender ID, and invalid slots are zeroed/sentinel-filled. Python, C++,
  tensorized exact-forward state, routing, and trajectory replay implement that same rule.
- The frozen deployable link contract is `firmware_constant_q7_127`; `edge_weight` can only be
  requested with explicit simulation-only intent and cannot enter export, capacity/resource, or
  runtime evidence contracts. This does not claim a physical link-quality estimator exists.
- Role/action identity is bound by `role_mode`, the Q7 quantization contract, and the explicit
  action-decoder ID (`continuous_q7_role_decoder_v1` or `legacy_q8_role_table_v1`). BOOT and
  resource joins fail closed on a mismatch.
- Scope boundary remains: this establishes software/schema parity and C++ golden evidence. It is
  not a five-board/radio/energy result and does not implement future query/bid/evidence transport.

- Independent revision: `quant` and `task_scale_log2` are mandatory parts of canonical BOOT
  evidence, not informational text. Their valid tuples are
  `(legacy_q7_v1, legacy_discrete, 0)`, `(continuous_q7_v2, continuous, 0)`, and
  `(continuous_q7_task_scale_v3, continuous, 1..7)`. Raw trace, declared runtime report, and
  resource quantization metadata must agree exactly.

## 2026-08-11 OPPORTUNITY v3 access and approval boundary

- A G1 dry plan must not establish source binding by hashing the full OPPORTUNITY archive: that
  reads bytes from a sealed namespace before execution authority exists. G1 binds frozen expected
  archive/member/upstream hashes as declarations; only a later authorized path may revalidate
  files and call the `train_design` loader.
- Expected member names are not an access audit. The loader records exactly which members were
  opened and their hashes, retains one no-follow descriptor across validation/parsing, hashes that
  descriptor again after reads, and rejects duplicate ZIP names. The lifecycle accepts only two
  metadata files plus twelve S1/S2 data files.
- Putting an approval artifact hash inside the plan being approved is self-referential. An
  authorized future plan instead declares `required_external_artifact`; execution receives the
  independently created artifact path/hash separately and verifies its exact approved-plan
  payload. Independent review accepted G1 lifecycle/code plumbing under the frozen
  `single_writer_linkat_linearization_v1` threat model; G2 execution remains separately
  unauthorized.
- A source hash alone is insufficient for deterministic float64 fitting. The dry plan also binds
  the Python executable, NumPy distribution RECORD, exercised NumPy module closure, linked
  BLAS/LAPACK files and NumPy build configuration.
- This is lifecycle/code-acceptance plumbing only. It does not open S1/S2, reuse S3, open S4, run
  the formal v3 optimizer, or support a local-selector/MARL/task-quality claim.
- Unbound output validation cannot reconstruct trained model parameters from their hashes, but it
  can and now does validate their complete fold/kind schema. Derived result fields are not trusted:
  metrics, wins, memberships, schedule/shift hashes, occupancy and pair-bias hashes are recomputed
  from the nested primitives before binding.
- A held writer descriptor is the publication authority. A random temporary pathname is only a
  cleanup name and may be renamed or replaced without redirecting the final hard link; inode/device
  equality is checked before the parent directory is synced. If the platform cannot link the held
  descriptor safely, publication fails closed rather than falling back to a path-based rename.
- The held parent descriptor is not by itself a canonical-path guarantee: a directory can be
  renamed while its descriptor remains valid. Publication therefore binds the full root-to-parent
  directory device/inode chain and reopens that canonical chain both before linking and after the
  directory sync. At those bounded validation points, the result must be present through the
  reopened canonical parent and match the held source inode; detected drift fails and removes only
  its own newly linked inode.
- The realizable threat model is `single_writer_linkat_linearization_v1`, not an unbounded
  same-permission namespace guarantee. No-replace `linkat` on a verified canonical-parent FD is the
  linearization point. A same-UID mutator can rename directories after any final check, so that is
  an external availability mutation. Formal operation requires no concurrent same-UID namespace
  mutator, and consumers must reopen the canonical result and verify the expected SHA-256.
- Plan identity has three independent expected values: plan SHA, source-snapshot SHA, and approval
  artifact SHA. All three precede any bound input or core access and are re-read/rechecked after the
  core. This is deliberately redundant with the plan payload so a self-consistent late drift cannot
  be published.

## 2026-08-11 Release Margin Is Sensitive To Contract Plumbing

- Current role/mailbox attestation and canonical slot/link contracts add 636--736 B of linked
  Flash across the frozen frontier without changing model parameters, shape, kernel flags or
  static SRAM. A source-contract repair can therefore invalidate a previously fitting model even
  when its weights and architecture are unchanged.
- The four prior CMSIS release-fit rows now exceed the unchanged 1,015,808-byte release budget by
  164--444 B. Record the current frontier as 24 fitting scalar/direct rows and zero fitting CMSIS
  rows; do not continue to cite the old 28-fit/4-CMSIS boundary as current-source evidence.
- Resource-fit membership and numeric kernel coverage answer different questions. A fit regression
  must not silently shrink the Q7 parity matrix. The certificate now requires every one of the 48
  retained rows to build, reports fit independently, and retains the frozen 16-shape/76-dimension,
  1,976-case zero-LSB matrix.

## 2026-08-11 A Minimum BOOT Trace Can Close Contract Identity Without Expanding Hardware Scope

- One serial-targeted no-recover program/verify/reset on node 0 is sufficient to attest the
  current generated continuous contract when the post-reset trace is gated on a new BOOT and that
  BOOT binds quantization, task scale, role mode/decoder, mailbox schema/order/link and dimensions.
- An existing STEP or MEM read before programming is stale runtime evidence even after clearing a
  UART buffer. The accepted listener ignored all runtime lines until it observed the post-program
  BOOT, then retained only the first RELAY/STEP/MEM records.
- OpenOCD's `Adding extra erase range` for the final partial firmware sector is normal scoped
  programming behavior. It is distinct from forbidden `nrf52_recover`, mass erase or chip erase;
  evidence must retain both the reviewed command and service transcript to make that distinction.
- This closes current node-0 identity plumbing only. A single sequence-0 STEP and MEM snapshot do
  not establish latency distribution, long-run stability, five-board equivalence, physical radio,
  task benefit or energy.

## 2026-08-11 AR-P0-002C Artifact Identity Boundary

- A fresh deterministic software rebuild from exact commit
  `ffe3375a0d79d8b543285952432f66d7af3fd598` reproduced the flashed HEX exactly and reproduced
  Flash/RAM resource numbers (`33468/13900` B). The generated header SHA and 3,799-byte parameter
  count also match.
- The original acceptance ELF SHA is retained only as historical metadata. Fresh ELF bytes differ
  across isolated build paths, so ELF identity is explicitly `path_dependent_not_identity` and
  `original_elf_retained=false`; no ELF byte-reproducibility claim is allowed.
- The accepted artifact identity is therefore HEX. The ignored private join manifest binds source
  commit, generated header SHA, HEX SHA, canonical BOOT fields, runtime build fields and resource
  numbers, with the rebuilt ELF/map recorded as provenance rather than flashed identity.
- This evidence remains one-board build/program/verify/BOOT contract attestation only. It does not
  support latency, stability, five-board, radio, task-quality or energy claims.

## 2026-08-11 G0 And G1 Are Accepted, But Do Not Imply G2 Authority

- Independent review accepted the clean repository/evidence state and the data-free v3 lifecycle
  after one documentation-only status correction. This closes G0 and G1.
- Lifecycle acceptance is not execution approval. An immutable external approval must bind the
  exact plan, source/runtime closure, allowed S1/S2 members, one-shot policy and frozen science
  fields before the formal gate may run.
- S3 is already route-selection evidence and is not pristine; S4 remains the final unopened
  subject. Neither may be accessed by the G2 S1/S2 execution.

## 2026-08-11 A Temporary Lease Is Not A One-Shot Experiment Contract

- Releasing a mutex lease in `finally` after a data access failure makes a nominally one-shot gate
  rerunnable. Formal one-shot semantics require a separate permanent started receipt created before
  the first sealed input access. A crash or validation failure consumes the attempt even when no
  result exists.
- Scientific PASS and FAIL are both successful executions and therefore terminal-success states;
  they differ only in the frozen decision. Infrastructure failure is a terminal-failure with a
  controlled stage/type. Consumers must inspect the terminal receipt and its result binding rather
  than trusting an orphan result file.
- The honest threat model remains single-writer `linkat` linearization. Same-UID mutation after the
  linearization point is an external availability attack; formal operation forbids concurrent
  same-UID namespace, repository and approval mutators.

## 2026-08-11 Authorization Is A Pinned Successor, Not A Mutation Of The Design Contract

- The accepted design YAML remains the default and must stay non-executable. G2 authority is a
  second exact-path artifact with independent file/canonical pins. Copying identical bytes to an
  arbitrary path is not authority.
- Authorization may change only five leaf paths representing four decisions: purpose, claim scope,
  training authority state, and binding state plus its execute boolean. In particular, claims must
  not be rewritten to say the selector passed before the one-shot result exists.
- A valid approval binds an exact clean-commit plan and the fixed capture runner; a reviewer name
  alone is not sufficient. The ordinary planning CLI is deliberately unable to execute, and the
  capture runner records its command and both permanent one-shot receipts.
- This is lifecycle authority plumbing, not approval and not a result. Until the successor is
  independently reviewed, committed, re-planned from a clean tree and externally approved, S1/S2
  remains unopened and S3/S4 remains forbidden.

## 2026-08-11 G2 Uses The New Convergence Thresholds, Not Legacy V1/V2 Checks

- The convergence gate is authoritative: train-static is the fixed reference and the primary
  conjunction is 3% gain, 9/12 run wins, 5/6 fold wins, 20% headroom recovery and at most 30%
  temporal-null retention. Legacy identity/clock/change/cell checks remain diagnostics.
- Additive v1 and residual v2 are immutable historical negative context, not recomputed v3 arms.
  Their report hashes remain bound so later prose cannot silently relabel them as current ablations.
- A temporal-null scalar is not sufficient evidence for a primary gate. Per-cell shifted losses,
  canonical order, seeded offsets and schedule hashes must all be retained and independently
  re-derived before the null can affect PASS/FAIL.

## 2026-08-11 A Return Value Is Not Formal-Capture Success

- The formal capture may report rc 0 only when the permanent attempt reopens as terminal success,
  both receipt files reopen with the hashes held by that state, and the result file matches the
  terminal `ResultBinding` by path, file SHA-256 and canonical result SHA-256. The executor's
  returned mapping must also equal the reopened result document.
- A patched or defective internal executor that merely returns a plausible object is therefore a
  controlled capture failure, not a completed experiment. This closes evidence consistency; it
  does not make Python module privacy a security boundary.
- The supported uniqueness claim is operational and evidentiary: public API and ordinary CLI
  execution are disabled, and an accepted formal run requires the fixed capture command plus its
  intent/terminal evidence. Arbitrary trusted-source Python can import private names, so `_execute_gate`
  is an internal implementation boundary rather than an unforgeable capability.
## 2026-08-11 A Successful Capture Requires Durable Result And Attempt Evidence

- Process return code is not experiment evidence. A formal capture is successful only when the
  canonical result, permanent started receipt and terminal-success receipt all exist, reopen
  successfully and agree on raw and canonical hashes.
- The authorized contract is a pinned successor rather than a mutation of the accepted design
  contract, but it still has no authority until an independent private approval binds the exact
  clean commit, plan, source snapshot and fixed runner.
- Therefore G2 remains scientifically unexecuted after commit `035ba0b`; dry-plan hashes and a
  passing software suite cannot be reported as local-selector performance.

## 2026-08-11 Runtime/NAS Evidence-Binding Closure

- Ordinary evidence-bearing quality/resource comparisons previously accepted a same-shape
  resource built from a different QAT checkpoint. This was reproduced as a precise RED before
  implementation; the defect was in join identity, not model shape or resource thresholds.
- A QAT resource source is first canonicalized from its complete source object: schema/kind,
  checkpoint, stage, data/split/chain/config fingerprints; deterministic sources bind only
  schema/kind/seed. The reconstructed identity must equal both the row summary and the signed
  artifact identity before the checkpoint SHA may join quality evidence. This is enforced while
  loading reports, at summary construction and during Pareto revalidation, including direct API
  calls. Contract-only historical joins are explicitly unbound through
  `validate_structural_resource_join` and are marked `unbound_structural_only`; they are not
  eligible for evidence-bearing Pareto selection.
- This closure does not recalibrate or relabel energy, latency, memory, Flash, NAS, or historical
  artifacts; it only prevents cross-checkpoint joins and inconsistent source/identity replacement.

## 2026-08-11 Initial Multistage Boundaries (Superseded By 2026-08-12 Revision)

- The selected route is bounded NAS → isolated cross-data pretraining → same-checkpoint Pareto →
  MARL. Exact-G reuse remains a required pivot/baseline; joint NAS+MARL is rejected because it
  confounds architecture, representation, and credit assignment in an unbounded high-variance
  outer loop. This route ranking supports experiment design only, not a novelty claim.
- The child experiment is invalid unless the current one-shot G2 ends in PASS. A G2 failure stops
  this contract and follows the existing persistent-fault G2b route; NAS or pretraining cannot
  rescue G2, and S3/S4 remain forbidden.
- Physical topology is fixed before search. Hop count is a reporting stratum, while optimization
  and Lagrangian constraints use realized byte-hop TX/RX, listen, retry, latency, compute, sensing,
  and role-switch traces. Quality, Flash, whole static SRAM, activation, scratch, stack, runtime,
  provisional energy, and measured energy retain distinct evidence classes; provisional energy is
  diagnostic and measured energy remains null pending calibrated post-G6 evidence.

## 2026-08-11 Skill Failures (Post-G2 Multistage Design)

- The repository-requested `superpowers` and `planning-with-files` skill files were unavailable at
  `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`
  and
  `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/skills/planning-with-files/SKILL.md`.
  Per `AGENTS.md`, work continued with the available research-route-evaluator and
  experimental-research design protocols plus ordinary file-backed planning.

## 2026-08-12 A Strict Experiment Contract Needs Recursive Shape And Semantic Pins

- Top-level exact keys plus a few semantic checks are insufficient: unknown or removed fields in
  routing, retry accounting, Lagrangian, topology, and pretraining can silently relax the intended
  experiment. Every mapping, including mappings nested inside lists, must have an exact registered
  shape; frozen lists and scalar semantics also need validation. A code-side canonical semantic
  digest closes remaining unenumerated value drift while the raw file hash closes byte drift.
- “Fixed topology” means a preregistered static graph and graph hash per experiment, shared across
  every method/seed/budget in that experiment. An Intel coordinate graph is an Intel anchor only;
  it cannot be projected onto OPPORTUNITY and described as physical body-radio topology.
- Pre-G2 work is limited to pure structural registration and separately approved UCI/Indoor/Intel
  anchor pretraining. OPPORTUNITY transfer and any selector/role-policy/MARL claim stay behind the
  current G2 PASS and a distinct post-G2 child approval.

## 2026-08-12 Skill Failures (Multistage Strict-Schema Revision)

- The repository-requested `superpowers` and `planning-with-files` paths remained unavailable.
  The revision therefore followed the available research-engineering attack/RED/GREEN protocol
  and experimental-research design protocol without blocking.

## 2026-08-12 A One-Shot Infrastructure Failure Is Neither A Scientific RED Nor Retriable

- The frozen G2 attempt completed core execution but failed before result publication at strict
  result validation. Its permanent started and terminal-failure receipts are the authoritative
  record; there is no G2 metric result to interpret.
- The defect was test-fixture leakage into production validation: constants for 18 windows per
  synthetic group (`5,400` pair rows and `16` Adam updates) were treated as scientific invariants.
  Formal groups have unequal window counts, so both checks were guaranteed to reject a correct
  core result.
- Production validators must derive shape-dependent diagnostics from independently validated
  evidence plus the frozen protocol. Here, per-fold rows are `30 * sum(non-held group windows)` and
  updates are `epochs * ceil(rows / batch_size)`. Retaining the checks is important; replacing one
  toy constant with one formal constant would merely create a second fixture.
- Fixing the validator is future infrastructure hardening. It does not erase the started receipt,
  authorize a retry, prove the bilinear method good or bad, or allow S3/S4 access. The honest route
  is a new scientific question and namespace: actor-observable persistent-fault G2b.

## 2026-08-12 Static Topology And Dynamic Roles Are Separate Axes

- The physical/policy graph is preregistered and fixed for every method, seed and budget within an
  experiment. Node failure changes availability evidence, not the graph definition; policies may
  stop using an unavailable endpoint but may not add/remove edges or rewrite route tables.
- Role, sensing, query, response, relay and fusion actions may change. Multi-hop is allowed through
  the deterministic fixed-graph path up to the frozen cap; hop count is reported, not blindly
  penalized. Reward/cost uses realized TX/RX byte-hops, listen time, retries, latency, compute,
  sensing and role-switch events.
- Cross-dataset pretraining shares only the sensor/mailbox/recurrent/message core. Raw adapters,
  normalization, task heads and label mappings remain dataset-specific; transfer must be compared
  against scratch under matched updates before any foundation-model claim is considered.

## 2026-08-12 A Frozen Shape Registry Needs An Independent Exact Roster

- Raw and semantic config digests prevent accidental drift but do not, by themselves, preserve a
  scientific choice if a reviewer edits both the config and its code-side pins. Tier membership and
  a self-consistent parameter formula likewise cannot distinguish the selected `h=32/count=8019`
  from a different valid micro candidate such as `h=33/count=8500`.
- N0 therefore retains a second, independently expressed exact 12-entry roster and compares every
  family, tier, shape and count to it. This is deliberate duplication at a consequential selection
  boundary, not generated-source redundancy. Config digests, formula checks and the exact roster
  answer different questions and all must agree.
- Python booleans compare equal to integers. Scientific schema validators must use type-exact,
  bool-rejecting integer checks for versions, counts, seeds, dimensions and byte totals rather than
  relying on `value == 1` or `isinstance(value, int)` alone.

## 2026-08-12 A Reproducible Procedural Task Must Freeze Random-Stream Semantics

- A seed list and RNG algorithm name do not uniquely define a procedural experiment. The contract
  must also define the exact seed payload bytes, digest-to-integer conversion, named stream domains,
  draw/index order and state-update equations. Otherwise two reasonable implementations can share
  one YAML and still produce different faults, scenes and link traces.
- G2b uses keyed disjoint `scene/noise/mask/fault/link/policy` streams. Preflight and formal phases
  have separate allowlisted seeds and episode ranges; crossing phase boundaries fails closed.
  Motion order, angular wrap, repeated overshoot reflection and corner behavior are also fixed and
  checked by known vectors.
- This determinism establishes future schedule reproducibility only. It does not show that the task
  has actor-observable headroom or that a learned policy improves quality or recovery; those remain
  outcomes of separately approved simulator and training children.

## 2026-08-12 Cross-Dataset Pretraining Needs Explicit Non-Shared Boundaries

- A shared-core or foundation-model claim cannot be obtained by loading one existing single-dataset
  checkpoint into another dataset. Current checkpoint safety correctly binds one data fingerprint
  and split, so N1 needs a distinct cross-dataset parent-lineage contract rather than bypassing that
  check.
- Only the sensor/mailbox/recurrent/message core may transfer. UCI, Indoor and Intel have different
  raw dimensions, group/reset evidence, labels and graph provenance; their adapters, train-only
  normalization, heads and label mappings must remain separate. A virtual policy graph over native
  sensor channels is not a native or measured radio topology.
- Local availability is not execution readiness. The existing three prepared artifacts are useful
  for audit and interface smoke tests, but the joint group-balanced AdamW runner, causal received-
  context objective, fold-local Q7-aware manifests and Intel streaming masker must exist before an
  N1 run can be authorized.

## 2026-08-12 Read-Only NumPy Flags And Self-Declared Lineage Are Not Evidence

- `array.setflags(write=False)` on an owning NumPy allocation is advisory: a caller can often set
  it back to writable. Evidence-facing adapter parameters, message payloads and context outputs now
  use immutable bytes-backed float32 buffers and are revalidated at the consumer boundary.
- A checkpoint cannot prove that it is a cross-dataset parent by embedding its own label and
  recomputing a hash. The consumer must receive independently frozen expected parent and child
  bindings, including source, split, graph and normalization manifests. Create-once consumption is
  a separate lifecycle property and must not be implied by a pure in-memory reservation check.
- Python `Final` is a typing hint, not an immutable scientific constant. Optimizer defaults need
  an independent canonical payload/digest and exact consumer checks, just like experiment configs.

## 2026-08-12 A Cost Ledger Must Be Issued By The Runtime It Measures

- Valid-looking event dataclasses are not execution evidence. If a public caller can construct an
  action/frame/delivery row and submit it to a public ledger, it can also submit an all-idle row for
  a proposal that should communicate and obtain a forged zero-cost result.
- G2b therefore keeps projection, frame construction and ledger mutation inside one authoritative
  episode runtime. Events are bound to one runtime and schedule, sealed for integrity, and checked
  by independently recomputing frames, exact executed actions, previous-role state and step order.
  Copy, mutation, replay and cross-runtime reuse are rejected.
- Retry and hop semantics need explicit scopes. The frozen retry bound applies to the whole
  end-to-end frame, not independently to every hop. Planned path length, attempted hops and
  successful hops are distinct; a first-edge failure on an h3 path cannot be reported as three
  realized hops.

## 2026-08-12 A Feasibility Baseline Cannot Be An Arbitrarily Chosen Static Route

- Hardcoding one static route without a preregistered selection rule can manufacture apparent
  headroom if another legal static route is stronger. Introducing a new train split after the
  parent contract is frozen would create a different problem rather than repair fairness.
- The minimal conservative G2b preflight therefore retains both eligible fixed h1 routes and
  requires every candidate conjunct to pass against each route separately. This is stricter than
  selecting a weak reference and does not use preflight outcomes to choose a baseline.
- Multi-hop remains part of the full system scope, but one experiment must have internally
  consistent action and cost semantics. The h1 preflight has zero relay; h2/h3 belongs in a later
  contract with explicit intermediate actions, fallback and budget accounting.

## 2026-08-12 Dataset Discovery And Graph Manifests Must Be Independently Recomputable

- A read-only audit that searches the wrong root can confidently report that existing data is
  absent. N1 distinguishes the canonical project prepared root from the configured external raw
  root and reports raw, prepared and provenance readiness separately.
- Accepting an arbitrary 64-hex source or coordinate digest is self-attestation. Official/raw file
  rosters, relative paths and hashes are externally fixed; source walks reject traversal, symlinks
  and non-regular files. Streaming readers must echo the exact group/range identity they served.
- A coordinate-derived graph needs more than a claimed coordinate SHA. Intel fixes the complete
  node/coordinate roster, k, direction, distance precision, tie-break and edge order; the consumer
  recomputes all 216 edges and compares an independent roster digest. A virtual policy graph still
  does not become measured radio topology merely because its source sensors are real.

## 2026-08-12 Readiness Audits Must Respect Sealed-Test Boundaries

- Computing a seemingly harmless test saturation statistic still reads test outcomes and can guide
  normalization or architecture decisions. A design contract that forbids test access applies to
  audits as well as optimizers.
- N1 therefore binds test split membership without selecting test tensor values. Fold-local Q7
  statistics and saturation/value hashes use train, with validation diagnostics explicitly
  non-selective; a poison sentinel makes accidental test indexing a deterministic failure.

## 2026-08-12 Matched Counterfactuals Must Share The Same Truth, Not Just A Schedule Label

- Sensor/link faults in G2b do not alter the latent scene or source position. A matched no-fault
  counterfactual must therefore contain byte-identical truth coordinates. Matching only seed,
  episode, scene and policy identifiers still lets a caller substitute healthy truth and manipulate
  excess-loss AUC, recovery time and tail metrics.
- The headroom consumer checks truth equality before decoding healthy estimates or computing any
  recovery metric. Schedule, binding and result hashes remain necessary but cannot replace this
  semantic invariant.

## 2026-08-12 Simulator Accounting Units Are Not MCU Measurements

- A sealed runtime event can support deterministic logical operation and communication counts, but
  it cannot turn caller timestamps or Python execution time into measured MCU cycles. A synthetic
  integer unit table and virtual critical-path clock are useful for a preregistered simulator
  budget only when their evidence class is explicit and their values are frozen before outcomes.
- Communication accounting must follow actual frame chains and attempts: headers and payloads on
  every TX attempt, RX only on delivered attempts, retries and listen on the actual event, and no
  phantom response after a failed query. Candidate EWMA work and the common task head must also be
  charged, including missing-input and fallback steps, or the comparison silently favors one arm.
- These units may gate a software headroom preflight but cannot be relabelled as board runtime,
  calibrated energy or paper-eligible hardware evidence. The later QAT/board/PPK2 gates remain
  independent measurements.

## 2026-08-12 Prospective Dataset Preparation Must Not Use Outcome Labels

- Raw-to-prepared grouping, resets and split assignment must be fixed from source/acquisition/time
  identity before scenario, progress or target labels are inspected. Filtering on a phase label or
  using label transitions to define segments makes the split outcome-dependent even if the final
  train/validation/test files are disjoint.
- Multi-node time series need a precise aggregation level. Intel rows first aggregate by integer
  epoch, all rows in an epoch must share one timestamp, and only the distinct-epoch sequence drives
  order, gap, block, reset, tail and window rules. Applying non-increasing checks row by row would
  incorrectly reject legitimate multiple motes at one epoch.
- A prepared contract must also freeze missing-cell value and mask, duplicate policy, node roster,
  header bytes, graph recomputation, group-ID byte encoding and tail handling. These details are
  scientific provenance, not loader implementation trivia.

## 2026-08-12 Small Host Screens Separate Training Throughput From Deployment Cost

- A GPU is not automatically the faster inference target for tiny recurrent swarm models. In the
  frozen N0 batch-8, five-node, eight-step workload, CPU inference was faster for every candidate
  because CUDA launch and synchronization overhead dominated. CUDA was comparatively more useful
  for full-loss backward passes as model size increased. Training-device choice and MCU deployment
  choice therefore require separate measurements.
- Static parameter/MAC counts and host fp32 timings are useful feasibility axes, but they cannot
  select a scientific winner. The next screen must compare task quality under matched data splits,
  optimizer updates and seeds, retain family balance, and join quality with resource evidence only
  afterwards. A resource-only global winner would collapse architecture diversity before the
  intended cross-dataset and MARL tests.
- Reproducible profiling needs output isolation and source identity as much as benchmark loops.
  Canonical config loading, a before/after transitive source closure, actual device identity,
  finite-only JSON and root-anchored create-once publication prevent a fast exploratory result from
  being mistaken for a portable or silently mutated measurement.

## 2026-08-12 Real Acquisition Semantics Override Convenient Prepared-Time Assumptions

- A synthetic preparation contract can be internally rigorous and still be incompatible with real
  source organization. Indoor Fire legitimately records different acquisitions at the same UTC
  timestamp, so acquisition identity must define the group before within-acquisition chronology.
  Treating timestamp as a global unique key rejects valid source rows.
- Intel integer epochs are source metadata, not a synchronized fleet clock: one epoch can contain
  multiple exact timestamps. The next version must canonicalize by parsed UTC timestamp and mote,
  define tolerance/missing-cell/reset rules before values are inspected, and use bounded external
  sort/merge plus ring-buffer windows. It must not fabricate timestamps or weaken the accepted old
  validator after seeing this incompatibility.
- Sealing a test file is not proved by merely avoiding reads. A publication receipt must bind the
  exact tree and per-path inode/stat/content identity, and an audit must recheck those bindings on
  both sides of visible-file inspection. This is a bounded two-instant identity claim, not a promise
  that a same-UID mutator cannot change the namespace after the final check.

## 2026-08-12 Architecture Quality Screens Need Separate Dataset And Role Boundaries

- An executable shared core is not a complete dataset model. A fair cross-architecture screen must
  report dataset-specific adapter/head parameters separately, freeze the shared role/action heads,
  and optimize only the shared sensing/message/recurrent path plus task heads. Otherwise a proxy
  task can accidentally become an unreported role-policy training experiment.
- Architecture selection cannot use a single global resource winner. The first quality screen keeps
  one provisional candidate per family under a predeclared tolerance, preserving mechanism diversity
  for later UCI/Indoor/Intel and MARL evaluation. It is a pruning signal, not final NAS evidence.
- "No test metric" is weaker than "no test semantic access." A compressed array loader can silently
  decode the entire tensor even when later indexing only train/validation. The bounded loader now
  consumes test x/mask bytes only to complete archive integrity checks and never passes them through
  the numeric decoder; label members remain unopened.
- Exact validation must replay the arithmetic domain, not merely the formula text. A scalar loss
  computed as torch float32 can differ from the same expression over Python float64 after its two
  components are serialized. The validator must explicitly reproduce float32 add/divide semantics;
  otherwise a valid full training campaign can fail before publication despite unchanged science.

## 2026-08-12 The First UCI Quality Curve Has Not Reached The Architecture Decision Point

- All three families improve monotonically through the largest frozen tier, and their retained
  models are still improving late in the 128-update budget. The correct conclusion is not "large is
  final"; it is that this short proxy has not separated capacity from optimization convergence.
  Longer matched learning curves are required before extending or pruning the size roster.
- Set-message-GRU-large has the best proxy primary and the largest message-ablation effect, but its
  modest quality edge over GRU-large comes with a much larger MAC premium. GRU-large is therefore
  the current conservative quality/resource anchor; set-large remains the mechanism-rich candidate;
  TCN-large stays as a family control until other datasets show whether temporal convolution helps.
- Zeroing a trained mailbox is an intervention on one checkpoint, not a matched no-communication
  training control. It demonstrates reliance on received context but cannot distinguish useful
  communication learning from a model that simply adapted to the availability of that input. Later
  cross-dataset and MARL experiments need separately trained local-only/fixed-communication arms.

## 2026-08-12 Caller-Supplied Metadata Is Not Real-Source Evidence

- A deterministic grouping function and a self-consistent manifest do not prove that metadata came
  from the canonical raw dataset. If a public builder accepts arbitrary tuples, the caller can
  fabricate a complete time series and recompute every internal digest without opening the pinned
  source. Embedding the design contract hash in that object makes the provenance claim worse, not
  stronger.
- Fixture APIs must state their evidence class at the type and schema boundary. N1 caller-metadata
  fixtures are intentionally source-unbound, non-materializable and non-trainable, and carry no
  contract raw/semantic or raw-source identity. A future materializer must reject them even when
  their grouping/window arithmetic is valid.
- Real-source evidence needs an independent capability: a canonical path roster, no-follow regular
  file opens, held descriptors, frozen whole-file hashes and a consumer-side audit receipt. A
  descriptor-bound metadata audit may establish source/timebase compatibility without thereby
  authorizing plan emission, payload decoding, materialization or training.

## 2026-08-12 Self-Consistent Training Reports Are Not Training Evidence

- Re-deriving losses, aggregates, family decisions and a result SHA proves only internal
  consistency. A caller can invent an entire finite training history, validation table and model
  state identities, then recompute every derived field unless the consumer independently reruns the
  frozen deterministic training computation or verifies an equally strong externally bound trace.
- Long deterministic exploratory screens should use the same rule as their producer: reload the
  canonical data/config/resource/source closure, restore the exact thread and deterministic settings,
  replay every candidate/seed, compare complete rows, and recheck source identity after replay.
- When a follow-up claims to extend an earlier run, matching seed and schedule hashes is insufficient.
  The overlapping prefix history, checkpoint state and validation evidence must exactly match the
  pinned parent result before the later segment can be interpreted as additional optimization.
