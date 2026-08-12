# Progress

## 2026-08-12 Executable N0 Candidate Families

- Implemented the exact frozen N0 roster as twelve real fp32 PyTorch shared cores: GRU+MLP,
  temporal-convolution+GRU and set-message+GRU, each at micro/small/base/large. Actual shared
  parameter counts exactly match the independent roster (`6,059`--`233,723`); dataset adapters,
  normalization and task heads remain outside this count.
- The first implementation was rejected because the set-message family contained unreachable or
  exactly cancelling padded key columns, arbitrary direct construction could bypass the roster,
  mailbox sender identity was incomplete and extreme finite inputs could create non-finite output.
  The final implementation uses a bounded parameter-free Chebyshev lift, strict exact-roster
  construction, int64 sender IDs with `-1` invalid-slot sentinel, a frozen safe input magnitude and
  fail-closed output/state checks.
- Independent review recomputed lift ranks `24/64/112/160`, replayed all former `+delta/-delta`
  cancellation attacks, and found no missing, zero or non-finite parameter gradients across all
  twelve models. Mask poison, empty/all-invalid mailbox, sender duplication/type attacks, TCN
  causal replay, set permutation, state/temporal shape and numeric boundary attacks all passed.
- Fresh lead-side no-cache validation passed `179` tests. The implementation/test files are
  `595/599` lines, below the 600-line hard review threshold, with SHA-256
  `231b3329...c65312` / `c5884ab0...cd30df`. This establishes executable interface and gradient
  semantics only; resource screening, task training, int8 lowering, MCU runtime and quality remain
  separate gates.

## 2026-08-12 Server-First Software Campaign Authorization And Ordering

- User direction clarified that reversible software work should not wait for an interactive human.
  Safe exploratory NAS, training, simulator and MARL runs may execute unattended with isolated
  create-once outputs and honest exploratory labels. One-shot sealed-data access and unsafe or
  irreversible hardware operations retain their stronger gates.
- The active order is exact N0 executable families -> bounded forward/resource screen -> UCI
  pilot -> multi-anchor scratch/frozen/fine-tune comparisons -> fixed-topology constrained MARL ->
  QAT/int8/runtime -> five-board/radio/calibrated-power acceptance. Architecture and representation
  selection stay separate from high-variance MARL so a later outcome remains attributable.
- Transfer evidence will use leave-one-dataset-out parents for the primary inheritance claim. A
  parent trained on all three anchors may still test multi-domain curriculum, but cannot establish
  held-out cross-dataset generalization. Directional source-to-target transfer remains an explicit
  secondary matrix with matched update budgets.
- Existing readiness review confirmed an important execution gap: the twelve N0 entries are exact
  structural rosters, not yet PyTorch models; current N1 adapters/scheduler/lineage are fixture
  prerequisites, not a joint AdamW trainer; and the current replay PPO task interface is binary,
  so it cannot be relabelled as reconstruction/localization MARL.

## 2026-08-12 N1 Parsed-Row Preparation Engine And G2b Episode Replayer

- Added a pure parsed-row N1 engine for the frozen Indoor/Intel prepared-v2 design. It validates
  outcome-free grouping/splits, sealed-test isolation, canonical row/time order, missing-value
  masks, reset/window boundaries, exact static graphs, train-only Q7 normalization and complete
  recomputable manifests. Intel epochs may be non-consecutive but must be nonnegative and strictly
  increasing; per-segment rows, blocks and tails are conserved exactly.
- Independent review closed label and tail self-resealing, bool/nonfinite node IDs, reversed or
  overlapping chronology, fabricated all-missing timesteps, hard-coded emitted splits, segment-row
  transfers and an accidental consecutive-epoch assumption. Fresh focused tests passed `34`; all
  N1 tests passed `155`. Lead-side combined focused replay with the G2b child passed `44`.
- Added a G2b single-episode canonical rederivation child. It rejects mixed-runtime chimeras and
  replays policy/accounting from actor-legal prior observations, but a whole value-identical trace
  and snapshot from different runtime instances are observationally indistinguishable. The output
  therefore states `runtime_ownership_bound=false` and `evidence_admissible=false`; independent
  review passed dedicated `10` and all-G2b `204` tests under that narrow boundary.
- Neither child creates a real prepared dataset, executes training, authorizes the 96-episode G2b
  gate, measures MCU cycles/energy or establishes paper evidence. Raw readers/publication and an
  ownership-bound formal runner remain separate work.

## 2026-08-12 Intel Gate-Only IPPO And MAPPO-Like Diagnostic

- Executed one preregistered exploratory matrix on the legacy Intel binary-event warm start:
  direct/latent IPPO and direct/latent centralized-critic MAPPO-like, resource coefficients
  `0/.15`, seeds `7/13/23`, 24 updates and validation-only static-ring replay. The complete matrix
  contains `24/24` runs and 24 policy checkpoints; each seed uses one exact paired train/validation
  schedule across every method and coefficient. No test schedule appears in the manifest.
- Config SHA-256 is `7752653cea16ba8481053d60922768232026a9b5a94f30c554b1de13b7e05725`;
  result SHA-256 is `a320b108453dc71f0696b98ccc95ffb76237230e68c67ede13c8192dc1fd31bc`.
  The result remains ignored under `runs/`; only its reproducible exploratory config is public.
  Independent analysis reloaded all 24 policies and matched their final actor fingerprints.
- Mean initial held AUPRC was `0.0940632` for every arm. The best final group was IPPO-latent/cost0
  at `0.1001657`, followed closely by MAPPO-like-direct/cost0 at `0.0993973`; directions changed by
  seed, role mode and cost, so neither latent roles nor centralized-critic MAPPO-like is superior.
- The `.15` penalty reduced provisional resource/energy by `29.24%` for IPPO-direct and `34.53%`
  for IPPO-latent, but reduced held AUPRC by `3.52%` and `8.42%`. MAPPO-like resource changes were
  only `-2.57%` and `-0.22%`; all four mean held-quality effects were non-positive. Energy equals
  resource times one provisional normalization constant, so it is not an independent measurement.
- The decisive mechanism diagnostic is negative: forcing all gates on raised held AUPRC and reward
  for all eight method/coefficient groups, with `3/3` seed wins per group and held improvements of
  about `0.0595--0.0679`. Latent shuffle changed reward by at most about `7.5e-4` in group mean,
  while held effects were inconsistent. Current gate-only credit and continuous latent grounding
  therefore do not pass a role-value gate.
- Claim boundary: this is a complete short-budget exploratory validation diagnostic, not canonical
  RMAPPO, test quality, line-topology generalization, convergence, robustness or paper-eligible
  energy. The next MARL implementation must align reward with held task quality, use explicit
  Lagrangian costs and compare against all-on/no-role controls before expanding training budgets.

## 2026-08-11 Read-Only BLE SMP Attestation Prerequisite (Software-Only)

- Froze a high-risk research-engineering spec and observed RED first: focused pytest collection
  failed because no read-only BLE SMP attestation module existed. The new slice is separate from
  the existing injected mutating fleet contract and exposes only strict attestation plus an
  unconditional mutation rejection seam.
- Added a strict JSON manifest for stable controller and peer identity addresses, hardware UID,
  expected active MCUboot digest, minimum boot epoch, credential reference, timeout and exact
  external-tool path/hash/protocol. Inline secrets and unknown/duplicate fields are rejected.
- Added strict external-mcumgr JSON parsing for challenge, controller/peer security, UID, active
  slot, confirmation, digest, boot epoch and explicit no-mutation state. Evidence binds manifest,
  response, tool and host source hashes. Replay, injected parser and injected subprocess paths are
  always fake/non-HIL.
- The CLI is dry by default and its optional output is create-once. Live mode fails before any
  subprocess or Bluetooth I/O because the current non-production firmware has neither BLE SMP
  authentication nor the required UID/boot-epoch endpoint. No upload/reset/test-boot/confirm,
  hardware, network or formal OTA action was performed.
- Focused GREEN is `27 passed in 0.21s`; the adjacent BLE SMP/fleet/OTA suite is `108 passed,
  1 skipped in 1.41s`, where the skip is the existing opt-in Zephyr build. Compileall and
  `git diff --check` pass. The Python sources are 546/83 lines and the test is 337 lines, all below
  600. Ruff is not installed in the frozen environment. Evidence is captured in
  `docs/planning/ble_smp_attestation_evidence.json`.
- Independent REVISE added bounded-at-read replay/live paths, descriptor-bound `/proc/self/fd/N`
  execution with pre/post FD and named-path stat/hash checks, and opaque credential key IDs. The
  revision RED was `30 failed, 11 passed`; focused GREEN is now `44 passed`, including separate
  controller, peer, authenticated, encrypted, digest, slot-zero, confirmed, duplicate-digest,
  replay/live oversize and executable-swap attacks. Adjacent BLE SMP/fleet/OTA validation is
  `125 passed, 1 skipped in 2.55s`. No Bluetooth, network or hardware I/O occurred.

## 2026-08-11 Five-Node Wired-Service Orchestrator (Software-Only)

- Wrote a medium-risk compact specification and observed RED first: the current-contract
  five-node wired-service orchestrator module did not exist. The new pure module binds exactly
  nodes 0--4, their probe serials and HEX identities, reserves node 3 as the sole PPK DUT, and
  requires a parsed matching post-service BOOT contract for every node.
- The public CLI only renders a hash/identity-bound dry plan; it has no `--execute` route and makes
  no device discovery, serial, OpenOCD, PPK2, power, network or hardware call. Injected tests cover
  successful order, node/probe/HEX relabelling, any non-DUT or exact node-3 failure, BOOT mismatch,
  thrown action exceptions and a shutdown exception. All paths attempt node-3 output-off in
  `finally`; reports remain `not_physical_acceptance=true`, `one_ppk_one_dut=true` and
  `calibrated=false`.
- Fresh validation without hardware: the new and adjacent exact-session/unattended-lab/board-farm/
  BOOT-parser/service-power tests pass `83 passed in 1.67s`; compileall and `git diff --check` pass.
  New source, CLI and test files are 283/44/225 lines. No calibration, RF, OTA/DFU, five-way PPK or
  physical five-board acceptance claim is created.
- Independent REVISE found that the original BOOT parser discarded base cadence, state depth,
  identity signalling and scratch/workspace fields, so their tampering could pass the new join; it
  also found that injected execution reported `hardware_mutated=false` without an attestation.
  The canonical parser now returns every declared BOOT field and nine field-specific attacks fail
  closed. Injected reports now use `hardware_mutated=null`,
  `observed_hardware_mutation=null` and `hardware_mutation_attestation=not_attested`. Fresh
  wired-service/BOOT/exact-session/unattended-lab/board-farm/service-power tests pass
  `92 passed in 0.98s`; no hardware action occurred.

## 2026-08-11 G0 Fresh Full-Suite Closure

- The first current-worktree full run exposed exactly one fail-closed lineage mismatch:
  `test_soft_ranking_cli_dry_run_is_write_free`; it finished `1012 passed, 2 skipped, 1 failed`.
  The failure was not skipped or weakened. The historical v2 contract/result stayed immutable and
  the current entry point was separated into a strict, data-free, non-executable dry plan.
- After the independently reviewed repair, reran the complete repository with bytecode and pytest
  cache writes disabled:
  `PYTHONDONTWRITEBYTECODE=1 uv run --frozen pytest -q -p no:cacheprovider`.
  Fresh result: `1021 passed, 2 skipped in 191.01s`; no failure or unexpected skip remained.
- This closes the software regression requirement for G0. It does not authorize the OPPORTUNITY
  G2 execution, S3/S4 access, a new task result, or any new hardware/power claim.

## 2026-08-11 G0 Soft-Ranking Historical-Lineage Closure

- Approved scope: repair the one full-suite dry-run failure without changing the frozen v2
  contract/result, rerunning the closed experiment, opening held-out data, or weakening lineage
  checks. RED reproduced as exit 2 on stale `src/autorole/sim/parallel_env.py`; audit also found
  `src/autorole/train/soft_role_transition.py` had changed. Historical contract/result SHA-256
  remain `a0186502...dfd7` and `52adc63f...d5`.
- Added a separately versioned current-tree dry-plan contract. It binds current source hashes,
  retains the historical negative result, marks its source lineage invalid for current-tree reuse,
  and has `execute_authorized=false`. Its CLI path returns before reading processed validation
  data, checkpoint, provisional energy profile, historical result or runtime parity state; an
  in-process test replaces every artifact reader/parity entry point with a failing sentinel.
- The old v2 contract remains byte-identical. Explicit v2 dry-run fails closed on stale lineage,
  and any non-dry current-plan invocation fails before artifact access. Neither path creates the
  requested output. No formal experiment, held-out test, hardware, network or artifact write ran.
- Independent REVISE found that the first draft accepted changed processed/checkpoint/profile
  hashes and unknown top-level fields. All four attacks reproduced RED. The final validator checks
  exact keys for the complete top-level and every nested section, then compares a code-pinned
  canonical semantic digest. Canonicalization replaces only the CLI's self-source hash with one
  named sentinel; every other semantic field remains covered, and every source hash is still
  checked against its file. Raw contract SHA is `6d23f5f...05f7e`; canonical SHA is
  `785555c7...f188`.
- Fresh GREEN: focused CLI tests pass `8 passed in 8.54s`; adjacent soft-ranking, transition,
  mailbox and reconstruction replay tests pass `39 passed in 9.04s`. Compileall, YAML parsing,
  targeted `diff --check`, old contract/result hash checks and the 468-line CLI size audit pass.

## 2026-08-11 AR-P0-005 Compact Evidence Registry

- Independent attack RED showed that the first validator accepted deletion of all negative/invalid
  records, in-place status downgrade, arbitrary broad claim tokens, random paper authority, schema
  self-relaxation, private/bulky tracked paths, oversized/control-character paths and incoherent
  retention. The committed test form produced `15 failed, 4 passed` before repair.
- The six seed records and the complete schema semantics are now pinned by code-side canonical
  digests. Seeds must remain an exact registry prefix; additions are append-only, duplicate artifact
  identities require explicit supersession, and allowed status transitions remain monotonic.
- Claim allow/deny tokens now use separate explicit vocabularies. Schema v1 permits only
  `paper_eligibility=not_assessed` with null authority. Because no compact verified source snapshot
  was available without opening source reports, every seed records a null
  `source_report_snapshot_sha256` and explicitly denies `source_report_snapshot_bound`.
- Corrected AR-EV-0002 from `local_ignored/local_only` to its actual tracked/fresh-clone state.
  Metadata-only local audit verified all four artifact paths by stat/SHA-256 and Git state: AR-EV-
  0002/0006 are tracked, AR-EV-0003/0004 are ignored, and all four hashes match. No artifact content
  was interpreted or copied.
- GREEN verification: focused plus adjacent registry/provenance tests pass `28 passed in 1.48s`;
  `validate --check-local` passes all six records; per-file no-index `diff --check` passes. Hand-
  written files are below 600 lines (validator 574, Git helper 43, policy 88, CLI 93, tests 434).
  Ruff was unavailable in `.venv`; pytest import/execution and diff checks were used instead. No
  hardware, network, formal experiment, sealed/raw read, commit or current-task rewrite occurred.

## 2026-08-11 AR-P0-003 Stable Documentation Alignment

- Corrected stable documentation against the current implementation without accessing S1--S4,
  hardware, runs, artifacts, or data and without modifying source or configuration. Replay IPPO now explicitly uses
  per-node realized rewards, local values, and per-node GAE; RMAPPO retains team-mean reward/return
  GAE with the team advantage broadcast to shared actors.
- Replaced the invented Stage-3 energy/communication/smoothness/damage supervised terms with the
  official `autorole` objective: task + optional frozen-teacher distillation + continuous-action
  budget. Realized energy is documented only as the replay-PPO realized-cost interface.
- Distinguished deterministic capacity `G` from checkpoint-bound exact trained `G`, and made the
  `p95 < 20 ms` runtime gate explicitly per inference call and strict in both mailbox phases;
  `inference_stride` affects cadence, never deadline relief. The focused replay-credit test suite
  passes `17 passed in 3.49s`; local Markdown-link checks pass for all four edited stable docs, and
  `git diff --check` is clean.

## 2026-08-10 Pair-Interaction Fit Protocol Frozen Before Data Access

- Added a pure, file-free deterministic fit layer for the final OPPORTUNITY pair-interaction
  route. It consumes already cross-fitted actor-legal reporter endpoint features, privileged
  train-only residual utilities and positive teacher-specific sample weights. Exact target and
  reporter one-hot identities plus canonical unordered pairs fail closed at construction.
- Froze one protocol before reading S1/S2: weighted endpoint-RMS preconditioning folded back into
  the runtime weights, supervised per-target moment matrices, a joint two-dimensional eigenspace,
  exact three-parameter target-interaction ridge, then eight CPU/float64 Adam epochs with seed 83,
  batch 4096, learning rate 0.005 and fixed regularization/clipping. Checkpoint selection sees only
  train weighted MSE and takes the earliest strict improvement among zero, spectral and each fixed
  epoch. Seed, dimension and optimizer sweeps are forbidden.
- RED first failed because the fit module was absent. GREEN analytic gradients match centered
  finite differences. On a 2,400-row non-additive synthetic problem, weighted MSE falls from
  `0.909999` at zero to `0.030550` after spectral initialization and `0.005200` after the fixed
  eighth epoch. Repeated fits are array-exact; a zero residual returns zero embedding/interaction
  and exactly reproduces the frozen static bias.
- Focused fit/model tests pass `13 passed`; both hand-written modules remain within the 500-line
  target (`307` and `498` lines). The v3 YAML now binds protocol SHA
  `ee2d0d19...b498d` and the nested-weight/row-order semantics, but remains
  `execute_authorized: false`. No OPPORTUNITY member, S3/S4 artifact or hardware was accessed.

## 2026-08-10 Final-Goal Alignment Audit And CMSIS Tile Screen

- Audited the project against three end claims rather than implementation milestones: automatic
  continuous roles, a MARL-trained group policy that beats matched individual/static behavior, and
  learned fault tolerance. The continuous execution substrate is closed, but learned dynamic-role
  utility and learned task recovery are not. The current framework claim is retained; superiority,
  direct-radio autonomy and task-level robustness claims remain gated.
- Strong current evidence includes the five-dimensional local recurrent role/action path, exact
  QAT/Python/C++ contracts, five-board uniform program/verify/runtime, seven host-relayed topology
  and fault scenarios, source-bound training/checkpoints, linked Flash/static-SRAM/stack/latency
  evidence and unattended PPK2 sessions. The fresh read-only fixture preflight sees nodes 0--4 and
  PPK2 `D9BCD57B39C3`, and reports `automation_ready`, `reflash_automation_ready` and
  `measurement_automation_ready` with no blocker.
- The central scientific gap is local realizability. The OPPORTUNITY target-aware oracle improves
  train-static by 16.12%, but additive v1 loses by 3.55% and static-anchored additive residual v2
  loses by 2.26%, with no run/fold wins. Earlier Indoor Fire, MetroPT, LWSNDR, KAIST and controlled
  reliability gates likewise reject dynamicity, suitability or learned recovery under their frozen
  claims. Frequent role changes, oracle target access, toy-RMAPPO optimization and transport-level
  recovery are explicitly not substitutes for learned group benefit.
- Ranked no more than three continuations: one final S1/S2-only explicit pair-interaction selector
  feasibility design; a separately versioned controlled causal information/fault benchmark if that
  fails; and the QAT/engine/OTA systems route in parallel. The pair route may receive design/test
  budget only until a fresh contract/lifecycle review, cannot read S3/S4 and must stop the whole
  OPPORTUNITY selector route if its unchanged gate fails.
- Added the design-only v3 contract and a 307-line pure pair-interaction module without reading any
  OPPORTUNITY archive member. Each reporter maps the existing allowed 62-value local feature to a
  two-scalar embedding; the target enumerates all six unordered pairs as frozen pair bias plus a
  target-specific symmetric bilinear form. This spends eight bid scalars rather than four, stores
  15 interaction constants and makes no communication/compute/energy-equality claim.
- RED first failed on the absent module. GREEN tests prove exact static degeneration at zero
  interaction, exact expression of a six-pair utility vector that no four-scalar additive score can
  fit, symmetric pair ordering, lexicographic K=2 ties, node-permutation equivariance, identity
  binding, forbidden actor inputs and a design contract with no execute/S3/S4 authority. The
  focused test has 9 passes; the adjacent OPPORTUNITY suite has 60 passes in 44.52 s, and the full
  repository passes 845 tests with 2 intentional skips in 150.67 s. No fit protocol, formal gate,
  S1/S2 load, S3/S4 access or hardware action is authorized by this result.
- Completed the exact-G CMSIS tile screen on node 3 with identical checkpoint, weights and message
  batch 2. Tile 4/16/64 sentinel/scout/relay mean energy is
  `384.332621/292.572122/269.552896 uJ/op`, active duration is
  `24.245615/17.683039/16.154782 ms`, and incremental active power is
  `15.8516/16.5454/16.6856 mW`. Tile 64 saves 7.8679% energy versus tile 16 and 29.8647% versus
  tile 4, while using 512 B accumulator versus 128/32 B. Full-runtime Flash is effectively equal
  (`300,416/300,416/300,432 B`) and static SRAM is `14,868/14,932/15,316 B`.
- Tile-4 raw/service/analysis SHAs are `55374d37...3ffe` / `beb761cf...b96` /
  `60b00ef2...7435`; all four role batches are complete. Tile-64 SHAs are
  `60f978c0...2c0` / `74d3b6af...619` / `03ca2987...4a13`; its reporter inference is clipped and
  excluded. Both sessions programmed, verified and reset exact probe `001050299869`, captured
  17,100,032 samples and returned PPK2 output off. Their two hash-verified raw files were deleted,
  reclaiming 136,800,256 B; compact manifests, analyses, service evidence and tombstones remain.

## 2026-08-10 Exact-G Cross-Kernel Build And Host Parity

- Built scalar-Q7 and direct-SMLAD power-marker images from the same validation-median QAT G
  checkpoint and weight header already used by the CMSIS tile-16/message-batch-2 image. The three
  exported weight identities are identical. Full-runtime resource totals are scalar 297,912 B
  Flash/14,804 B static SRAM, direct 297,996 B/14,804 B, and CMSIS 300,416 B/14,932 B. Thus CMSIS
  currently costs 2,420--2,504 B Flash and 128 B linked SRAM; build size alone does not establish
  its energy benefit.
- Corrected the resource-bound power builder so canonical `direct_smlad_q7` and `scalar_q7`
  preserve a null CMSIS tile. Direct SMLAD still includes the CMSIS support header configuration
  required by its Cortex-M packed-int helpers. The scalar/direct marker HEX SHAs are
  `2aba0c68...b98b` and `220df011...ef7e`; neither was flashed during the build phase.
- Re-ran the source/artifact-bound host certificate: all 1,976 scalar/direct/CMSIS tile/batch Q7
  cases across 76 dense dimensions remain exactly 0 LSB from the Python integer reference. Focused
  tests pass 52/52 and the complete repository passes 834 tests with 2 intentional skips.
- The first scalar service capture programmed and verified the correct image and recorded
  16,100,032 continuous samples, but the 160 s contract exposed two pre-analysis defects: recover
  produced one complete old-firmware prefix gate before the bound scalar gate, and scalar execution
  reached only four of five D5 role boundaries. The run is invalid for role analysis. Its raw/
  manifest/service SHAs are `313e7b3c...6871` / `1b88b094...604b` / `be4ce355...7c84`; it was not
  used for energy and its 64.4 MB directory was removed after diagnosis.
- The marker parser now selects only the last fully framed gate, records how many earlier fully
  framed service gates were ignored, and requires a matching successful `service_session.json`
  before role analysis may accept that prefix. Failed/relabelled flash evidence is rejected.
  Scalar/direct v2 contracts use a 170 s powered window to cover the observed scalar schedule;
  dry plans still bind all five probes, node 3 and the same PPK2. These contracts remain one-cycle,
  provisional and uncalibrated.
- Executed scalar and direct v2 exactly once. Both exact-probe service windows recovered,
  programmed, verified and reset node 3; each captured 17,100,032 samples with zero counter gap,
  invalid range or saturation, and each ignored exactly one service-prefix gate under the new
  binding. Scalar/direct raw SHAs are `e1373b0e...e308` / `3db24211...4bac`; analysis SHAs are
  `64aeaa66...70f` / `4b2b19b0...a37`.
- Across complete sentinel/scout/relay inference batches, role-matched mean energy is scalar
  `713.311924 uJ/op`, direct `510.786169 uJ/op`, and CMSIS `292.572122 uJ/op`; active durations are
  about 50.9/33.8/17.7 ms. Incremental active power rises from about 14.01 to 15.13 to 16.55 mW,
  but shorter execution dominates: direct saves 28.39% versus scalar, and CMSIS saves 42.72%
  versus direct / 58.98% versus scalar. Retain CMSIS tile-16/message-batch-2 for exact G.
- Reporter end batches in scalar/direct are boundary-clipped and remain invalid, exactly like the
  earlier CMSIS reporter boundary; no clipped value enters the comparison. After hash-matched
  analysis, pruned both new raw files and reclaimed 136,800,256 bytes. Manifests, analyses,
  service records and deletion tombstones remain; PPK2 was explicitly shut down.
- Froze the minimal CMSIS follow-up at fixed exact-G weights and message-batch 2: tile 4 and tile 64
  flank the measured tile-16 anchor. Full-runtime links use 300,416/300,416/300,432 B Flash and
  14,868/14,932/15,316 B static SRAM for tile 4/16/64; accumulator scratch is 32/128/512 B. Host
  parity already covers all three at exact 0 LSB. No message-batch power sweep is authorized:
  existing four-neighbor board timing shows batch 2 is 5.60% faster, while this marker's one-neighbor
  workload cannot expose its full-mailbox reuse. Tile 4/64 each receive only one 170 s provisional
  node-3 capture.

## 2026-08-10 Exact-G Power-Profile Build Binding

- Extended the power-profile build path so an optional exact model must be selected by a unique
  resource-report artifact identity. The builder rehashes the resource report, QAT checkpoint and
  weights header, derives kernel/tile/batch from the deployment contract, and copies the report and
  header beside the HEX. Manifest schema v2 revalidates those copied bytes and rejects tampered
  weights; the legacy unbound marker builder remains schema v1 compatible.
- Built, but did not flash, the validation-median G checkpoint through this path. The manifest
  binds checkpoint `8b762c40...4de5`, artifact `c5b0abad...8611`, resource report
  `0553ac17...175b8`, weights `39be91b2...15c85`, CMSIS tile-16/message-batch-2 and marker-batch
  contract `operator_batch_v1` with 256 repeats. Exact power HEX SHA-256 is
  `4722824ae2c48b7e6a47d705a4f2bd4f788e3643db1c08103887c49b6e7b982d` and manifest SHA-256 is
  `fd80f80c...fc67`.
- The linked marker image contains exactly 268,863 exported parameter bytes, uses 290,214 B Flash
  and 8,832 B whole static SRAM, including 924 B activation workspace and 128 B CMSIS accumulator.
  These are build-only facts. No board, PPK2 or radio action occurred, and no energy value has yet
  been assigned to exact G.
- Verification after restoring the retained frontier's source-bound standalone CMake file:
  `uv run --frozen pytest -q` completed with 826 passed and 2 skipped in 151.70 s. The resource-
  bound power-profile files remain below the 500-line target, and `git diff --check` is clean.
- Froze one node-3 exact-G session that binds probe `001050299869`, PPK2 `D9BCD57B39C3`, the exact
  manifest/HEX hashes, 3.0 V Source Meter limits and a single 160 s powered window. Added a bounded
  concurrent executor: PPK2 continuously drains samples while serial-targeted OpenOCD performs one
  recover/program/verify/reset, and a `finally` path always forces PPK2 output off. A simulated
  OpenOCD failure terminates the capture and observes two output-off calls. Live preflight sees all
  five probes and the PPK2 with no human or reflash blocker; paper readiness stays false because
  the official conversion golden is absent. Focused hardware tests pass `38 passed`; the complete
  suite passes `829 passed, 2 skipped in 153.30 s`.
- The first physical invocation stopped safely before programming because host OpenOCD lacked
  libusb access to the root-owned J-Link node. PPK2 was explicitly shut down again and the 270,336
  byte incomplete raw fragment was moved to the system trash; it is not an experiment repeat or
  retained evidence. Bound the retry to the already-present PyTorch container used only as a
  privileged OpenOCD host, with the OpenOCD tree and exact HEX mounted read-only.
- The containerized retry completed one exact serial-targeted recover/program/verify and one
  16,100,032-sample capture. Raw SHA is `6208d7c9...ca5f`; there are zero counter gaps, invalid
  ranges or saturated samples, and D7/D0 framing passes. Factory calibration remains false.
  The capture window ended during reporter inference, so the strengthened batch analyzer marks
  `all_role_operators_complete=false` and suppresses that clipped derivation. Fourteen complete
  sentinel/scout batches give exact-G non-relay inference `292.331265 uJ/op`; seven relay batches
  give `293.053835 uJ/op`, with mailbox `0.044045 uJ/op`. The exact-G provisional profile therefore
  uses compute `292.331265`, communication `0.766615`, sensing `0.004362` and message `0.042613 uJ`,
  never the clipped reporter value and never as calibrated/paper evidence. Focused energy tests
  pass `34 passed`; the complete suite passes `831 passed, 2 skipped in 148.88 s`.
- Ran only the frozen same-seed exact-G reward smoke arms (coefficient 0 and 0.2, 64 updates each,
  CUDA). Both bind profile SHA `82c97986...0fd3` and exit zero. Final normalized action energy falls
  from `0.7322569` to `0.5035605` (31.23%); final task return is `0.7211002` versus `0.7576663`.
  Result SHAs are `fb71b994...34e0` and `eb1c0f8d...8646`. This remains an algorithm/interface
  smoke, not convergence or policy-superiority evidence.
- After the exact-G profile, tests and paired smoke were complete, the retention validator
  rehashed raw `6208d7c9...ca5f` against its accepted marker analysis and deleted exactly
  64,400,128 bytes. The capture directory is now 52 KiB and retains manifest, derived analysis,
  service log and `raw_retention.json`; PPK2 output/sampling were explicitly stopped again.

## 2026-08-10 Node-3 Complete Marker Capture And Provisional Reward Feedback

- Reflashed exact node 3/probe `001050299869` inside one bounded PPK2 window and captured one clean
  161.00032 s trace. The 150.00797 s trial has exactly one D0 rise/fall, a valid four-pulse D7
  preamble and no counter gaps, invalid ranges or ADC saturation. Raw SHA-256 is
  `862416e8d3ed0b7951edb8a5c8c7914035b53844a0852354c62857e5169bfc91`; firmware/build-manifest
  SHAs are `d4ad9628...c5c0` / `d493f2c2...5cc8`. PPK2 remains `Calibrated=0`, so the analysis is
  explicitly non-paper/provisional.
- Derived per-operation idle-subtracted values from 256-operation marker batches. The profile uses
  sensing mean `0.006951 uJ`, non-relay inference mean `9.759001 uJ`, relay full-message prepare
  `0.017892 uJ`, and communication `1.730037 uJ` as mailbox update plus the one-neighbor inference
  increment. Event coefficients stay disabled to avoid double counting. The configuration is
  `configs/hardware/energy_node3_marker_provisional.yaml` and fails closed unless
  `allow_provisional` is explicit.
- Ran a same-seed, 64-update CUDA algorithm smoke under captured manifests. With coefficient zero,
  final normalized action energy is `0.708222`; with coefficient `0.2`, it is `0.541831` (23.49%
  lower). Both runs exit zero and bind profile SHA `63bf38ff...f574`. This proves only that the
  reward term changes optimization direction; it is not a convergence, task-quality, trained-G or
  calibrated-energy result.
- The valid 64,400,128-byte raw was deleted only after the retention validator recomputed its hash
  and accepted the complete analysis; `raw_retention.json`, manifest and derived role analysis
  remain. Three invalid or superseded node-3 capture directories were moved to the system trash.
  Focused energy/RMAPPO tests pass `10 passed`; the final repository suite passes
  `823 passed, 2 skipped in 160.99s`.

## 2026-08-10 Node-3 End-To-End Marker Preflight

- Split the unattended-lab state into explicit `marker_wiring_confirmed` and
  `marker_capture_verified` booleans. The default fixture now records the user's physical wiring
  confirmation while still failing closed on missing end-to-end activity. Focused power/PPK2/
  unattended tests pass `100 passed in 1.88s`.
- All five configured J-Links and PPK2 `D9BCD57B39C3` enumerate with normal-user serial access.
  PPK2 metadata remains `Calibrated=0`; output/sampling shutdown succeeds. A 3 s no-reset probe is
  raw-valid but all-low digitally; powered-after-100-ms mean/median are provisionally
  `1398.05/1418.59 uA`. Node-3 SWD remains readable at 3.300 V while PPK2 is off, so VOUT cannot
  restart the already sleeping one-shot image.
- Ran one exact node-3 service reflash during a 12 s bounded capture. OpenOCD recovered only probe
  `001050299869`, programmed/verifed marker HEX `d4ad9628...c5c0` and reset it. The resulting raw
  SHA is `5e6e7ca2...2323`; 1,300,032 samples have no gaps, invalid ranges or saturation. The
  independent marker verifier returns `valid_probe`: four D7 preamble highs are each 99 samples,
  D0 rises once, D5 pulses once for 99 samples, and the gate remains open as expected at 12 s.
  PPK2 output and sampling are off after the capture.

## 2026-08-10 Bounded G Cross-Fold QAT Stability Result

- From clean pushed main, ran only the two pre-registered additions with the same G shape,
  external-event task, 4/4/4/24 epochs, upstream-final/QAT-best-validation selection and 512-step
  budget on the RTX 3050: fold-1/seed-13 and fold-2/seed-23. No extra seed or candidate was run.
- File-bound quality validation reloads all three checkpoints/evaluations/manifests. Fold-0/seed-7
  QAT validation is `0.9988689436` (checkpoint `8b762c40...4de5`, epoch 7); fold-1/seed-13 is
  `0.9958884326` (`222af2c5...53e2`, epoch 0); fold-2/seed-23 is `0.9999676678`
  (`68ca5584...6eab`, epoch 5). Report SHAs are `a56f7261...241e`, `d98eeb0f...3351` and
  `237cb886...4691`.
- The pre-registered conjunction passes: minimum QAT validation AUPRC is `0.995888` and mean
  float-to-QAT gap is `0.00171388`. Validation-only ordering makes fold-0/seed-7 the median; it is
  already the exact artifact with node-4 empty/four-neighbor p95 `17.974/18.070 ms`, so no new
  resource build, flash or board run was performed.
- The profiler automatically produced test diagnostics under its existing schema. They were not
  consulted for the frozen thresholds, median selection or action. Record this as an output-scope
  limitation; do not claim that test files were never read.

## 2026-08-10 Node-Identity-Aware Release Frontier Refresh

> Historical snapshot, superseded by `2026-08-11 Current-Contract Release Frontier Refresh`
> below. The `28` fitting rows and `208 B` minimum headroom in this section describe the
> pre-G0 firmware contract and are not current-source release evidence.

- The first post-node-ID full run correctly failed 8 release-certificate tests because all four
  retained resource reports bound an older `search_capacity.py`; the two planned quality runs were
  kept unopened while this was diagnosed.
- Rebuilt the exact same two frozen 12-shape sets under current source for scalar, direct DSP and
  CMSIS tile-16/batch-2. All 48 link; release-fit counts remain 12/12 scalar, 12/12 direct, 0/12
  broad CMSIS and 4/12 CMSIS-fit. The fitting frontier still has 32,976 B minimum free Flash,
  208 B minimum margin above the reserved 32 KiB, and 18,140 B maximum whole static SRAM.
- Replaced only the reproducible JSON fixtures and their external SHA pins. Their shared source
  snapshot binds current `search_capacity.py` SHA `9460c373...e8a8`; shape ordering is byte-for-byte
  unchanged. The certificate/adjacent suite passes `48 passed in 22.92s`, including the full
  1,976-case zero-LSB host kernel matrix and adversarial source/artifact checks. The complete suite
  passes `821 passed, 2 skipped in 143.14s`.
- Deleted the four exact `/tmp/autorole_release_v3_*` build roots after extracting and validating
  the retained reports, recovering about 1.27 GB. `/tmp` deletion is permanent; tracked JSON and
  their Git history remain the reproducible evidence.

## 2026-08-10 Exact-QAT G Resource And Real-Board Closure

- Rebuilt G from clean commit `6590354` with explicit firmware node 4 and exact QAT checkpoint
  `8b762c40...4de5`. The source-bound resource report SHA is `0553ac177c338813fbe76e110ca6d6e5d66800f0738e1ce76214fd8942e175b8`;
  artifact identity is `c5b0abad0c90a40895d768dc2954942f84bbe268fd0724895f545e8b88128611`.
  It has 268,863 exported parameters, 300,416 B Flash, 14,932 B whole static SRAM, 924 B activation
  workspace plus 128 B CMSIS accumulator, and 268,660 estimated full-mailbox MACs. The linked
  quality/resource summary reloads all checkpoint/evaluation/manifest/artifact evidence and returns
  G as its one-row Pareto set; its report SHA is `0642da999241952f65f4c35208caea5e1beda54cd0429c0f21a76ce3a7381a40`.
- Programmed and verified exact firmware SHA `1bd742d807ce16db75b8fb70c2c0bc752f1a6864d436d617e5aefcd704d2af5a`
  on node 4/probe `001050272594`, then captured one same-BOOT empty-to-exact-four-neighbor trace.
  Empty/full p95 is `17.97358594/18.06987500 ms`; both minima are 16 STEP/two MEM or more and stack
  free is 432/432 B. The strict 20 ms and 256 B gates pass. Raw SHA-256 is
  `0b731abd77db63d66dec38d9649469d25c98aa446ec55ca561b674dbe907e858`.
- An independent raw parser reproduced empty/full counts (16/16 STEP, 22/30 MEM), p95 cycles
  `1150309.5/1156472.0` and both stack minima exactly. The trace proves mailbox compute/parser
  behavior under host relay, not radio airtime, contention or energy. The node ID is now bound in
  the resource identity and BOOT, while probe-to-flash timing is operator-controlled rather than a
  cryptographic device attestation.
- Removed the temporary flash symlink and the rejected 452-byte node-mismatch trace. Retained only
  the accepted 28 KB raw trace, compact JSON reports, exact QAT checkpoint and report-referenced
  header/ELF/HEX plus their build tree; total exploratory tree is about 32 MB.
- Froze the bounded stability decision before opening any additional data: run only fold 1/seed 13
  and fold 2/seed 23 with the same protocol; require all three diagonal QAT validation AUPRC values
  to be at least 0.99 and the mean float-to-QAT validation gap to be at most 0.01. Failure stops the
  route without more seeds; success selects the validation-median checkpoint only. Test remains
  unopened for this selection.

## 2026-08-10 Capacity Firmware Node-Identity Binding

- The first exact-QAT G image programmed and verified on physical node 4, but its BOOT correctly
  caused the same-boot profiler to fail closed: the capacity builder had compiled logical node 0.
  The 452-byte rejected trace contains only that mismatched BOOT and is not latency evidence. No
  STEP or MEM result was accepted, and the trace plus temporary flash symlink are removed.
- Added `--node-id` to the capacity tool and threaded it through the exact Zephyr command. New
  reports bind the uint16 node ID at report level and in both row and artifact-identity schedules;
  readable candidate IDs also include it. Resource validation checks row/identity agreement, and
  artifact-bound runtime joins reject a physical/logical node mismatch. Historical reports without
  this new optional field remain readable but cannot retroactively claim node-bound identity.
- RED tests observed the missing build argument/report field and a runtime join that accepted node
  0 resource firmware as node 3. The focused capacity/runtime/deployable-Pareto suite now passes
  58/58; compileall and `git diff --check` pass.

## 2026-08-10 Runtime-To-QAT Screen Result And Message-12 Export Fix

- Completed the frozen one-seed three-candidate CUDA screen on clean commit `998841d`. Compact/G/H
  QAT validation AUPRC is `0.98264585/0.99886894/0.99808521`; float AutoRole validation AUPRC is
  `0.99910667/0.99995223/0.99997987`. Compact passes the 0.95 sanity gate, G advances over compact,
  and H stops because it does not beat G. This is a promotion screen only, not a stable mean or
  global Pareto result. The report SHA-256 is `a56f726153e55b80c52726f9b99cbf9122f9e63cefb45a0da242b9d6dbed241e`.
- Validation-only QAT selected epochs 16/7/8 for compact/G/H. Exact checkpoint SHA-256 values are
  `6dc94b20...02ef`, `8b762c40...4de5`, and `197287b0...a989`. G's QAT gap from its float AutoRole
  parent is only `0.00108329`; H's is `0.00189466`. Test metrics were emitted by the existing
  exploratory evaluator but were not consulted by the frozen promotion decisions.
- The first exact G resource export failed before an accepted build because its parity stimulus
  generated 128 at message dimension 12 and NumPy 2.5 rejects out-of-range scalar-to-int8 casts.
  A new RED regression reproduced the exact `OverflowError`. The fixed generator maps wide integer
  stimuli into int8 using explicit two's-complement modulo semantics; the C++ golden harness uses
  the same defined mapping instead of an implementation-dependent narrowing cast. Message
  dimensions 4 and 12 now cross Python integer, C++ and trained QAT export paths. Focused export/QAT
  tests pass 26/26 and `git diff --check` passes. The partial header/report were deleted and cannot
  be mistaken for accepted resource evidence.

## 2026-08-10 Runtime-To-QAT Screen Contract

- Froze a one-seed current-source screen before training: compact
  `h16,se16,me16,m8,d2`, G `h136,se224,me8,m12,d3`, and H
  `h152,se192,me8,m12,d3` on `indoor_fire_pm_fold_0`, seed 7 and
  `external_event_validation`. All use four epochs each for float teacher/student/AutoRole,
  explicit upstream `final`, a 24-epoch QAT-Q7 upper bound and validation-only `best_val` selection.
- This is a cheap promotion gate, not a new final architecture study. Compact validation AUPRC must
  be at least 0.95 for pipeline sanity. G advances to exact trained-checkpoint export/resource
  evidence only if it beats compact; H advances only if it beats G. Any advance still requires
  integer parity and exact QAT-bound resource evidence before a board write. Stop after seed 7 and
  do not tune shape, epoch count, learning rate or selection rule from this screen. Test output is
  excluded from all decisions.
- The write-free dry plan on clean commit `81621e4` reports PyTorch `2.13.0+cu130`, one available
  `NVIDIA GeForce RTX 3050 OEM`, the exact three shapes/protocol above, and no resource, runtime or
  energy report joins.

## 2026-08-10 Upward Joint-Mailbox Boundary Result

- Built all three predeclared shapes with the current CMSIS tile-16/message-batch-2 firmware and
  profiled them on node 4/probe `001050272594` using the same-BOOT empty-to-exact-four-neighbor
  contract. H (291,007 parameters, 322,500 B Flash, 15,000 B static SRAM) passes with empty/full
  p95 `18.9141/19.0259 ms` and 432/432 B minimum stack free. I (314,303, 345,796 B, 15,064 B)
  fails at `20.3974/20.9656 ms` with 448/448 B free. J (331,231, 362,724 B, 15,128 B) fails at
  `21.4009/21.9789 ms` with 432/400 B free. All segments exceed the frozen 16 STEP/two MEM minima.
- Independent raw-row parsing reproduced each STEP count, linear p95 and stack minimum exactly.
  Raw SHA-256 values are H `2a9ce8adf1ada8ab12aec1c2287a5fdaae1338ccf8572897f24dd0cbd670df0f`,
  I `845c95bd6ebb2618f9fcfcc08a8e5baa47c76a234a50a0227e0756b2bba0de5a`, and
  J `1a730a882663f57066031a3441ff14f5b4c348861124696b650b5d93ca2e4660`.
  Exact HEX hashes are H `a25a4887aca2ac7e312e695bc2f5662a02be333c556f180ca59c2c5006d14c9c`,
  I `2f7478fb385193fea1bb292bd22d5239ada5be0f043e4bfc857a5a54cbd346d8`, and
  J `b85cda4cfd181d5a9ace413eb67fd52eb705a35dd1c5a4d3339f75f8deb1e933`.
- H is the largest passing point in this frozen three-shape sample and I is the first sampled
  failure. The failure is latency, not Flash capacity or stack high-water. Stop the upward search;
  no fourth point is authorized and neither H nor its parameter count is a global optimum.
- The privileged hardware wrapper previously mounted only the repository, so an explicitly chosen
  `/tmp/autorole_*` build root was invisible inside the programming container. It now resolves and
  validates one exact `AUTOROLE_HARDWARE_TMP_ROOT` below `/tmp/autorole_*` and mounts only that path.
  A regression checks the scoped mount contract. One J collector opened before the delayed flash
  timed out waiting for BOOT and left a zero-byte scratch file; it was deleted and the accepted J
  capture began before an immediate verified reflash. No partial measurements were reused.
- After recording all compact metrics and raw/HEX hashes, permanently deleted the exact 119 MB
  `/tmp/autorole_upward_joint_mailbox` build/capture tree; it is not recoverable and contained no
  tracked source or paper-eligible dataset. Focused hardware/profile/hygiene tests pass 24/24, the
  fresh full suite passes `817 passed, 2 skipped in 143.18s`, compileall and `git diff --check` pass.

## 2026-08-10 Upward Joint-Mailbox Boundary Contract

- Froze one final three-point upward bracket before build or board access. All candidates retain
  `msg_embed_dim=8`, `message_dim=12`, depth 3, CMSIS tile 16/message batch 2 and stride 4, while
  jointly varying hidden and sensor-embedding width: H=`h152,se192` has 291,007 parameters and
  `289636/290788` no/full-mailbox analytical MACs; I=`h152,se224` has 314,303 and
  `312868/314020`; J=`h176,se144` has 331,231 and `329836/330988`.
- An E/F/G-only placement regression, `p95_cycles ~= 259113.6 + 3.22053 * full_mailbox_MACs`,
  projects approximately `18.68/19.85/20.70 ms`. It chooses the bracket only and cannot pass or
  fail a candidate. Each image must independently pass the same-BOOT empty and exact-four-neighbor
  segments with at least 16 STEP, two MEM, p95 strictly below 20 ms and stack at least 256 B.
- Stop after H/I/J regardless of the outcome. If one or more pass, report the largest sampled pass;
  if J fails, report the local pass/fail bracket. Do not alter pacing, shapes, sample minimums or
  threshold after observing any board result, and do not call this a global NAS optimum.

## 2026-08-10 Joint Empty/Full-Mailbox Boundary Result

- Fixed a board-farm path bug exposed by this run: a relative `--build-root` was passed to `west`
  after changing into the Zephyr workspace, then analyzed relative to the project. The build could
  succeed outside the repository while the analyzer reported a missing ELF. Build and analysis
  paths now resolve before the cwd change, with a focused regression test.
- Added a 299-line phase profiler plus a six-line CLI wrapper instead of expanding the already
  504-line board-farm command. It opens UART before flashing, discards stale pre-BOOT backlog,
  validates node/kernel/tile/batch/stride, and captures empty and exact-four-neighbor segments from
  one BOOT. RED tests covered pre-BOOT contamination and refresh during partial mailbox fill.
- Rejected operational attempts rather than treating them as results: the first expected a generic
  CMSIS label instead of firmware's `cmsis_s8_s32_tile`; 100 ms per source then exceeded the four-
  inference mailbox TTL; and F reached only 15/16 STEP at the original 180 s collection timeout.
  The accepted path uses 25 ms per source, refreshes after every STEP and allows 360 s collection.
  Shapes, sample minima, stack threshold and the strict 20 ms latency gate did not change.
- The frozen E/F/G bracket passed both phases on node 4/probe `001050272594`:
  E (235,087 parameters, 266,612 B Flash, 14,744 B static SRAM) has empty/full p95
  `15.3866/15.9260 ms` and minimum stack `432/400 B`; F (255,151, 286,676 B, 14,808 B)
  has `16.6224/16.7295 ms` and `432/432 B`; G (269,311, 300,804 B, 14,936 B) has
  `17.5610/17.6753 ms` and `432/416 B`. Every segment has at least 16 exact-neighbor STEP and two
  MEM rows, one BOOT, no reset, p95 strictly below 20 ms and stack at least 256 B.
- Independent raw-row recomputation reproduced every count, p95 and stack minimum. Raw SHA-256 is
  E `64e2f41dc60aaa0d16cef7207b61ca4d23d51bea3a28f57257587c7de9116ee0`,
  F `b9ab8dbc1d57fc60480bb23b0451e1601644eac5a437269a2ef93dc3bc0e92f5`, and
  G `32a70656c95e67438069817ed9f1ad02b69a1dbf55c17c3fe4c9626fb58e65cc`; HEX hashes are
  `aad9671b...a653`, `7327571a...aee4`, and `f92eb60a...e7d`. G is the largest passing point in
  this frozen three-shape sample, not a global optimum or maximum-Flash model.
- After the compact metrics and hashes were recorded, permanently removed the 63 MB project build/
  raw scratch, the 63 MB wrong-cwd Zephyr duplicate and the 60 MB `/tmp` generation tree. These
  disposable artifacts are not recoverable; the exact build/capture commands, source and HEX/raw
  hashes remain in this log. The fresh full suite passes `817 passed, 2 skipped in 194.93s`; the
  focused hardware/profile/hygiene suite passes 24/24, compileall and `git diff --check` pass.

## 2026-08-10 Joint Empty/Full-Mailbox Boundary Contract

- Used the four completed A--D board points only to place, not judge, a three-point bracket around
  the 20 ms four-neighbor boundary. The placement diagnostic is
  `cycles ~= 638246 + 2.5024 * full_mailbox_MACs`; residuals on A--D are within about 15k cycles.
- Froze E=`h104,se224,me8,m12,d4` (235,087 parameters, 234,836 full MACs),
  F=`h120,se176,me8,m12,d4` (255,151, 254,884), and G=`h136,se224,me8,m12,d3`
  (269,311, 269,108). All retain a 12-dimensional message but shrink the per-neighbor embedding to
  8. No candidate had been built or measured when these values and the stop rule were recorded.
- Each node-4 stride-4 image must provide same-boot empty and exact-four-neighbor segments with at
  least 16 STEP and two MEM rows each, p95 under 20 ms and every reported stack at least 256 B.
  Results cannot change the three candidates, threshold or sample minimum.

## 2026-08-10 Node-3 PPK2 Power-Domain Isolation Diagnosis

- Kept the user-confirmed D0--D7 harness unchanged and ran one 5.5 s and two 10 s bounded Source
  Meter probes with automatic output-off cleanup. All sample streams had zero counter gaps,
  invalid ranges and ADC saturation, but all eight digital channels stayed low and UART emitted no
  BOOT. Powered means were `2.529/2.522/2.515 uA`; raw hashes were `baa83317...0dfc`,
  `834f30a7...5ff5`, and `b8558ad9...576d`. These are invalid diagnostic traces, not energy data.
- During the third 3.0 V window, exact node-3 probe `001050299869` still reported
  `VTarget=3.300 V` and DPIDR `0x2ba01477`; with PPK2 explicitly OFF it again reported the same
  3.300 V. The MEM-AP is APPROTECT-locked, so a non-destructive OpenOCD reset could not be asserted.
  No erase, recover or program was attempted.
- The combined evidence means PPK2 is not the target's active supply: J2/board power still holds the
  target domain, so toggling VOUT cannot create a power-on reset and PPK2 sees only microamp-level
  leakage. This is distinct from the confirmed digital wiring. The next physical check is limited
  to the SB40 cut and P22 `VDD_nRF` target-side contact; no multimeter value or D0--D7 rewiring is
  requested. PPK2 output and sampling were explicitly stopped.
- Stopped after the bounded diagnosis instead of recovering/reflashing or producing long captures.
  The three invalid raw directories were removed after recording their hashes and summary; they are
  reproducible diagnostics and were never paper-eligible.

## 2026-08-10 Node-4 Real-Board Capacity And Multi-Axis Runtime Bracket

> Historical real-board result for the exact source/image named below. Its `208 B` release
> headroom remains valid for that flashed historical artifact, but it is not the current G0
> release-frontier boundary; the 2026-08-11 rebuild now reports `428 B` minimum headroom and no
> release-fit CMSIS row.

- Re-enumerated all five configured DKs and kept node 3/PPK2 untouched. Node 4 is probe
  `001050272594` on `/dev/ttyACM8`. The first no-recover write found APPROTECT; the user-authorized
  exact-probe recover then erased/unlocked only node 4, followed by program, verify and reset.
- The current-source release-edge probe (`h384,se64,me192,m4,d2`, CMSIS tile 16/message batch 2)
  links at 1,015,600 B Flash, leaving 208 B above the 32 KiB reserve, with 16,772 B whole static
  SRAM and 2,692 B activation-plus-kernel scratch. Two BOOTs, 49 isolated STEP and 10 MEM rows
  give p50/p95/max `61.484/61.502/69.914 ms` and 448 B minimum stack free. Raw trace SHA-256 is
  `aefcdaa6224da216a21163d6f42363d6753da42465ffe4385e50afcb6be4c81e`; exact HEX SHA-256 is
  `cce24756936e18ae22ffb23d4f5bf443dbff5febf4d51cce1c8920b88a0ed9d1`. This is a stable
  near-Flash capacity point, not a 20 ms, quality, continuous-role or energy result.
- Built and profiled four predeclared, roughly 320k-parameter shapes with the same CMSIS kernel.
  Their linked `(parameters, Flash, static SRAM, workspace)` are A
  `(319983,351476,15064,1028)`, B `(320023,351548,17712,3652)`, C
  `(319887,351348,16536,2532)`, and D `(320359,351900,15712,1636)` bytes. Isolated p95 is
  `20.715/13.705/18.271/19.446 ms`; A fails and B/C/D pass the frozen 20 ms and 256 B stack gates.
  Raw SHA-256 values are A `b07cac74...a33a`, B `c9f9f1b0...b767`, C
  `1b43aea6...ad4e`, and D `e9f36155...f855`.
- Exposed the existing positive `AUTOROLE_INFERENCE_STRIDE` as a board-farm build flag after a RED
  API test. Stride 4 changes measurement cadence only, not the measured per-call kernel cycles,
  and prevents the UART/control plane from fully starving the profile. With exactly four current-
  fleet neighbors, A/B/C/D p95 is `22.306/44.124/30.408/26.291 ms`; all four fail 20 ms while
  minimum stack free remains `400/384/416/392 B`. Raw SHA-256 values are A
  `c390f2dc...e46c7`, B `d89714ba...f9066`, C `12e46f72...faa9f`, and D
  `8db17e2c...957ce`.
- Rejected an initial capture that mixed pre-BOOT rows from the previous image. The accepted reader
  discards every line until the new `AR1 BOOT` and the four-neighbor summary includes only exact
  `neighbors=4` rows. A later C extension exposed one UART-interleaved malformed line; it was not
  parsed or counted. High-rate RX injection also produced measurement backpressure, so the final
  extension refreshed one four-message set per inference instead of flooding the parser.
- The main conclusion is structural: equal parameter count and almost equal linked Flash do not
  imply equal latency. B is fastest without neighbors but becomes slowest with four because its
  message encoder dominates. No sampled shape satisfies both the isolated and four-neighbor 20 ms
  gate, so a future schedule search must jointly constrain local and mailbox paths instead of
  widening one dimension.
- After recording the accepted raw/HEX hashes and compact metrics above, moved the three ignored
  workspace scratch trees (about 15 MB) to the desktop trash and permanently deleted four
  disposable `/tmp` build trees (about 288 MB). The workspace copies are recoverable from trash;
  `/tmp` builds are not. No tracked source, dataset or paper-eligible raw artifact was removed.

## 2026-08-10 OPPORTUNITY Residual Selector v2 Design And Pure Model

- Ranked three post-v1 routes under a fatal-flaw/lifecycle review. Approved only a static-anchored
  additive residual v2 for one S1/S2 train-only gate; the 2-D bilinear embedding remains unapproved
  because it doubles control payload, while MCU engine/resource Pareto continues as an orthogonal
  systems line rather than evidence for dynamic roles.
- Froze the v2 mechanism before running it: each outer fold derives 30 target/pair constants from
  ten-group nested-OOF losses, subtracts them from privileged utility targets and enumerates all six
  `bias + bid_left + bid_right` scores. It keeps four scalar bids and exact K=2, but explicitly adds
  six target-side edge evaluations and makes no compute/energy-equality claim. S3/S4 remain sealed.
- Added the pure no-I/O residual math and attacks for exact zero-residual-to-static degeneration,
  six-edge enumeration, bias-flipped selection, finite/shape/integer rejection, lexicographic ties,
  reporter permutation and actor API boundaries. The focused plus adjacent selector suite passes
  `29 passed in 24.53s`; the model is 263 lines and its test is 169 lines.
- Added the no-I/O nested v2 gate core. It uses ten-group outer macro pair bias, eight-group
  teacher-specific class weights, the same fold bias for local/identity/clock residual controls,
  all-six-pair argmax and an exact differential v1 ablation. It reports 60/12/6 aggregation,
  complete schedule/bias/model hashes, 256 temporal shifts and the full communication/compute
  boundary. The expanded related suite passes `42 passed in 38.98s`; gate/test files are 379/207
  lines. No formal gate ran and S3/S4 were not read.
- Added a write-free pending lifecycle plan that externally pins the task upper-bound result, v1
  negative, S1/S2 train artifact/manifest/trace, archive identity, all residual/selector numeric
  sources, CLI and `uv.lock`. It refuses changed thresholds/formula/actions/budgets, absolute/parent/
  symlink output escape and evidence resealing. Two plans are byte-identical with source snapshot
  `fdcdd09f...bfcd4`, report `ready_to_execute=false`, open no archive member and keep S3/S4/test
  false. Residual/selector contract/model/gate tests pass `30 passed in 23.90s`. An independent
  read-only review replayed ten contract re-sign/downgrade attacks and returned GO only for the
  next source/contract-freeze phase; it did not authorize execution.

## 2026-08-10 OPPORTUNITY Residual Selector v2 Formal Result

- Froze and independently reviewed the lifecycle wrapper, then ran its only authorized S1/S2
  `train_design` execution once from clean main commit `3ebc64a`. The capture records source
  snapshot `78842ae...ec09`, contract canonical SHA `55285a2...d7fe`, return code zero, empty stderr
  and no remaining lease. S3, S4 and held-out test data stayed unopened.
- Result and captured stdout are byte-identical with file SHA `94ae25a5...eceb`; the internal
  canonical result SHA independently recomputes to `58acd404...f8d3`. The two paths are hard links
  to the same immutable bytes, avoiding a redundant 4.56 MB copy while preserving the capture
  manifest and hash.
- Train-static remains the reference at loss `0.0425857464`. Residual v2 loss is `0.0435466729`
  (`-2.2565%` relative gain), versus frozen v1 ablation `0.0440969713`; the pair-bias correction
  recovers only 1.2922 percentage points and still loses to static. It wins 9/60 correlated cells,
  0/12 runs and 0/6 folds. Identity and clock controls both score `0.0425626978`, also better than
  learned residual v2.
- The learned schedule changes on `18600/35815` eligible transitions (`51.9335%`), while the
  target-aware oracle still gains `16.1198%`. Thus task headroom and switching exist, but the
  frozen local residual scorer does not recover them; oracle-headroom recovery is `-13.9980%`.
  All frozen checks are recomputed exactly and the decision is
  `reject_static_anchored_additive_residual_v2_family`.
- This is a valid exploratory negative. Do not tune or rerun v2, reuse S3, open S4 or launch Q7/
  hardware work from its failed pass action. It closes the static-anchored additive scalar residual
  family only; it does not prove all pair-interaction selectors or OPPORTUNITY task information are
  impossible.

## 2026-08-10 Current-Source Release Frontier Rebuild

> Historical pre-G0 snapshot, superseded by `2026-08-11 Current-Contract Release Frontier
> Refresh`. Subsequent role/mailbox contract plumbing changed linked Flash, so the `28` fitting
> rows, four fitting CMSIS rows and `208 B` minimum headroom below must not be cited as current.

- A release-certificate review rejected direct reuse of the retained v1 resource reports: their
  build snapshot predates task-scale-v3 and binds `int8_nn.cpp` SHA `90a450...`, while current
  firmware is `493634...`. Fourteen snapshot entries had changed or disappeared, so the old 244 B
  minimum headroom could not be relabelled as current-source evidence.
- Rebuilt the same four sets of twelve explicit multi-axis shapes into a new v2 evidence directory;
  the historical v1 JSON remains untouched. All 48 current-source builds pass. Scalar and direct
  retain 12/12 release-fit candidates; the original CMSIS set remains 0/12 and its tighter fit set
  remains 4/12. The shared source snapshot is `ef60634c...661c` and binds current `int8_nn.cpp`.
- Current minimum free Flash / 32 KiB release headroom is 34,000 / 1,232 B for scalar, 33,932 /
  1,164 B for direct and 32,976 / 208 B for the four fitting CMSIS candidates. The task-scale-v3
  change therefore consumes 36 B at these frontier points. Peak linked static RAM among fitting
  points remains 18,140 B. This is still build-only evidence, not boot, stack high-water, latency
  or energy evidence.
- Added a fail-closed release certificate over all 48 rows, 28 release-fit points, 16 unique shapes
  and 76 derived dense dimensions. It checks Flash fit, physical SRAM sections, 11,520 B of linked
  stack symbols, activation/workspace symbol containment and planner-to-linked byte parity without
  double-counting the already linked reservations.
- Compiled eight host variants (scalar, direct and CMSIS tile 4/16/64 x batch 1/2) and independently
  replayed 1,976 boundary/seeded Q7 cases against the Python integer reference at exactly 0 LSB.
  The consumer verifies compiler identity, canonical command/macros, current firmware and CMSIS
  source hashes, real CMSIS primitive symbols, scratch contracts, wrapper/shim bytes, unique temp
  libraries and an independently rebuilt artifact before qualification.
- Attack tests reject stale v1 reports, caller-supplied zero tables, missing/fake libraries,
  replaced libraries, substituted wrappers and CMSIS header shadowing. Fresh focused tests pass
  `12 passed in 20.48s`; the expanded resource/int8/planner suite passes `51 passed in 23.79s`,
  compileall and `git diff --check` pass, and an independent attack replay returned GO.
- Copied only the four current, SHA-bound v2 JSON reports into
  `tests/fixtures/release_frontier_v2/` so a clean GitHub checkout can reproduce the certificate;
  ignored build directories and temporary host libraries were deleted and are not committed.

## 2026-08-10 OPPORTUNITY Formal Local-Selector Result

- After the hardened lifecycle wrapper was committed, pushed and independently approved, executed
  the only frozen S1/S2 selector command once from clean main commit `7d98088`. It returned zero,
  emitted no stderr, left no lease and never opened S3, S4 or held-out test data. The result and
  captured stdout are byte-identical with SHA-256 `c468a28f...c127`; the internal canonical result
  SHA recomputes exactly to `cd50d82d...75e3`.
- The frozen train-static reference loss is `0.0425857464`; learned additive-bid loss is
  `0.0440969713`, giving `-3.5487%` relative gain rather than the required `+3%`. Learned wins only
  `4/60` correlated subject-run-target cells, `0/12` subject-runs and `0/6` outer folds. The
  target-aware oracle remains informative at `16.1198%` gain, while the learned pair changes on
  `18122/35815` eligible adjacent windows (`50.5989%`).
- The frozen decision is `reject_v1_shared_additive_scalar_bidder_only`. This is a valid negative:
  it closes this additive scalar decomposition without tuning or rerunning, keeps S4 sealed and
  does not reject pairwise/non-additive or prior-window local selectors in general. A separate
  external capture manifest records the command, clean commit, return code, empty stderr, result,
  contract and source-snapshot hashes without retaining a duplicate 3.8 MB stdout file.

## 2026-08-10 Node-3 Dashboard And Attribution Correction

- Recorded the user's confirmation that node-3 PPK2 D0--D7, logic-ground and 3.0 V reference wiring
  is correct. Closed the stale dashboard human-rewire action and removed the obsolete claim that
  hardware progress waits on the user.
- Retained the earlier 5.5-second negative preflight as an observation, not a wiring diagnosis:
  D0 was constant high, D1--D7 constant low and no D7 preamble was observed. The unresolved work is
  now agent-side marker GPIO/devicetree, board pin mapping, PPK2 channel/threshold and decoder audit.
- PPK2 remains off. No hardware command or new capture was run during this state correction.
- Rebuilt the marker firmware in a temporary Zephyr directory. The resulting HEX is byte-identical
  to the retained and flashed artifact (`d4ad9628...c5c0`), uses the expected eight P1 pins, enables
  GPIO markers and fixes batch repeats at 256. A retained historical valid raw trace independently
  confirms the PPK2 decoder bit order and framing logic.
- Narrowed the next diagnosis to whether VOUT OFF/ON actually creates a target reset in the J2 +
  open-SB40 topology, versus a held digital reference/input. No PPK2 output, target reset, debug
  attach or Flash write was issued during this software-only audit.
- Added a fail-closed offline probe classifier and CLI output. A full-trace D0 high pattern is now
  classified as `gate_open_before_capture_or_d0_held_high` with
  `wiring_error_proven=false`; all-low activity likewise cannot create a human rewiring action.
  The new classifier plus existing PPK2 suite passes 24 tests.

## 2026-08-10 OPPORTUNITY Local Selector Core

- Implemented the pure same-window reporter-local feature/bidder and the nested S1/S2 cross-fit gate
  core without reading S3 or S4. Six outer run-name folds, 30 doubly excluded inner decoders,
  train-static/round-robin/local controls, identity/clock/256 run-local schedule-shift controls and 60/12/6
  coverage aggregation are explicit. The implementation streams sufficient statistics rather than
  retaining a multi-gigabyte design matrix.
- Bound the utility direction as `local loss - pair loss`, added a semantic node-permutation test,
  and scoped any RED to additive scalar-bidder v1 because sums of individual bids cannot represent
  pair interactions. The logical budget includes four same-window bids, one pair-control field,
  exact K=2 payload and one decoder; it makes no actual-compute, airtime or energy equality claim.
- Fresh focused selector/information tests pass `30 passed in 68.77s`; adjacent model tests also
  pass `24 passed in 4.56s`. Both hand-written selector modules remain below 500 lines. Frozen
  lifecycle binding and its final independent audit remain required before any S1/S2 execution.
- Independent review returned GO after fixing inner per-teacher weighting, renaming the actual
  schedule temporal-shift null, rejecting fractional pair indices and making the budget unit
  explicitly per-target. A held-label/value mutation attack leaves outer/inner/bidder/static fit
  signatures unchanged. The revised selector/model focused suite passes 16 tests.
- Added a source-bound dry-plan contract and CLI. Two dry plans are byte-identical, open no archive
  member, authorize only subjects S1/S2 and report `S3 reused=false`, `S4 opened=false` and
  `ready_to_execute=false`. The plan binds the upstream result, train artifact/manifest/trace,
  selector/numeric sources and `uv.lock`; contract tests pass 5 tests. No data gate was executed.
- Froze the next lifecycle layer against pushed parent `87f5d64`, added a one-shot S1/S2-only
  unbound-to-bound wrapper and kept the output absent. The wrapper refuses overwrite, revalidates
  the complete plan after computation and preserves `S3 reused=false`, `S4 opened=false` and
  `held_out_test_consulted=false`. Contract/run/gate/model tests pass 23 tests. Formal execution is
  still unopened pending commit/push and final independent audit.
- The first lifecycle audit correctly returned REVISE before execution. Hardened the wrapper so it
  derives the decision from a strict boolean `checks.all`, rejects outcome/action inconsistency and
  any collision with bound plan evidence, and rechecks all S3/S4/test flags. Execute now requires
  an explicitly approved dry-plan source-snapshot SHA before loading S1/S2.
- Replaced the overwrite-prone final `replace()` with an exclusive execution lease plus atomic
  no-replace publication. Added attacks for arbitrary actions, non-boolean checks, plan collisions,
  S3 flag changes, source mismatch before loader, second-plan drift, existing writers, fractional
  pair indices and output traversal/symlink escape. The hardened contract/run/gate/model suite
  passes 31 tests; result and lease remain absent and no archive member was opened.

## 2026-08-09 OPPORTUNITY Formal Task-Information Result

- Executed the frozen S3 namespace exactly once from clean pushed main commit `efdbee8` under
  capture run `opportunity_information_gate_v1`. It completed with return code zero and empty
  stderr. The result file and captured stdout are byte-identical with SHA-256
  `67d6a4dc6acf20f261d48ca5452ba29f7426e9da4b599dbebbc09aee043a5f13`; the internal canonical
  result SHA-256 recomputes to `d380ad3206ee773f7e497d8be50b8e033bbc059940cf7002590555636f85a880`.
- Local/round-robin/train-static/target-aware-oracle group-macro weighted losses are
  `0.0511931/0.0468419/0.0455435/0.0375109`. Train-static is the best deployable-reference arm; the
  nondeployable oracle improves it by `17.6371%`, above the frozen `10%` threshold.
- The oracle strictly wins all `30/30` S3 run-target coverage cells and changes exact-K2 pair on
  `9696/16885` eligible adjacent windows (`57.4237%`). The 256 seeded run-local circular shifts have
  p95 gain `-7.2995%`; the true gain exceeds that diagnostic by `24.9366` percentage points. All
  four frozen conjuncts pass.
- Two independent read-only audits and a separate local arithmetic/hash reconstruction classify
  the result as a valid positive upper bound. Six bound validation members are all S3; S4 is absent
  and `held_out_test_consulted=false` throughout. The full per-step oracle schedule was not retained,
  so its SHA and aggregate change count are bound but cannot be reconstructed solely from the JSON.
- Frozen decision: `allow_one_local_observation_selector_feasibility_gate`. This does not establish
  a realizable local selector, CTDE, role learning, physical radio topology, int8 execution, latency
  or energy. Do not rerun or retune this gate; freeze the one downstream selector gate separately.

## 2026-08-09 OPPORTUNITY Frozen Train-Only Information Gate

- Added a split-gated official archive path. `train_design` admits only S1/S2; the future
  `validation_execute` phase admits S1/S2/S3; no gate phase can name or open S4. Dry planning hashes
  the archive and bound code but opens no member. The old 24-run processed artifact remains general
  data and cannot become this gate's formal source.
- Froze a window-end 32-history/64-dropout task over all five native IMUs. Local, train-OOF static,
  round-robin and target-aware oracle arms share one float64 ridge decoder; routed arms use exact
  K=2 and 1,664 reporter scalars plus 1,664 mask bits per window. The oracle is explicitly
  nondeployable and cannot establish local realizability, CTDE, radio, int8, compute or energy.
- Closed a held-label OOF leak: every fold now fits its class weights from only the ten S1/S2 fit
  groups. All-S1/S2 weights remain only for the final model and uniform OOF scoring. A held-label
  mutation leaves the corresponding fold weights and model bit-identical. The label-circular null
  was frozen at 256 run-local nonzero shifts shared across each run's five correlated targets.
- The first captured prepare (`opportunity_information_prepare_v1`) hit its frozen one-hour timeout
  and is retained as a failed run. It exposed repeated summary construction and a capture-tool
  process-tree cleanup defect; the explicit orphan PID was terminated and no staging/output file
  remained. A differential-tested cache computes each node/window summary once and reproduces the
  public 322-dimensional feature reference element-for-element.
- The second captured S1/S2-only prepare completed in about 30 seconds with empty stderr. It covers
  12 runs, 7,175 windows and 251,125 expanded rows. Train artifact SHA-256 is
  `0c5ab6efd94517caa0ac6b47a48088096a97f929bc231c6df191a9760ee07770`; manifest-file SHA-256 is
  `9b756f2317733b7d2a7df64ca80aff1dfba0c1d3f0e7f69d7ee8467077281fda`; trace SHA-256 is
  `c65c188b...e3f8`. It states `validation_or_test_opened=false`.
- A two-state contract now prevents artifact resealing: prepare contract `f93727bb...e0471` was
  pending; frozen execute contract `9801b465...50bc` externally pins both artifact and manifest-file
  hashes. Execute refuses pending state, verifies both hashes, train-source snapshot, normalization,
  arrays and paths, and then may open S3 once. Focused tests pass `28`; dry-run, compileall and
  `git diff --check` pass. S3 and S4 remain unopened; PPK2 and all boards were untouched.

## 2026-08-09 OPPORTUNITY Source-Bound Five-Node Ingestion

- Selected OPPORTUNITY as the next task-information route after screening at most three candidates.
  The publisher/UCI package supplies exactly five upper-body IMUs (`BACK`, `RUA`, `RLA`, `LUA`,
  `LLA`); Extended Tennessee Eastman was demoted because its 132.96-GiB release supports only a
  source-informed virtual five-unit graph, not MCU ownership or radio topology.
- Downloaded the official UCI 226 archive to the external data root. It is `306636009` bytes with
  SHA-256 `3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0`.
  The source config, loader and tests bind both size and hash plus the official column-schema and
  label-legend hashes. The archive remains outside git.
- Added an archive-direct loader for five homogeneous 13-channel IMUs from official columns
  38--102. Actor columns are explicitly disjoint from label columns 244--250. Raw NaN values become
  numeric zero with a separate binary observed mask; normalization is train-only Q7-aware robust
  symmetric and cannot be downgraded through the official API.
- Froze subject/run provenance: S1/S2 train, S3 validation, S4 test. The full artifact has shape
  `(869387, 5, 13)`, split counts `459844/216869/192674`, and 24 declared sequence resets. The
  generic replay API re-derives 12/6/6 train/validation/test segments, so windows and recurrent
  state cannot bridge runs.
- The official processed fingerprint is
  `047f0d90a0797be70d52c257b71daf802f69cf6751c748d0922656d818c76f73`; `data.npz`/`metadata.json`
  SHA-256 are `d4352cfb...2d89` / `ca1700e9...f0a0`. Train and validation have support for all five
  locomotion codes including null; no S4 metric was consulted.
- `validate_official_opportunity_data()` rejects saved unbound fixtures and source/profile/size
  downgrade. Any OPPORTUNITY experiment entrypoint must call it; the generic loader remains
  dataset-agnostic by design.
- Moved the redundant 860-MiB extracted copy to the system trash; it is recoverable. The canonical
  293-MiB ZIP, download manifest and 106-MiB processed artifact remain. Archive-only
  `--verify-only` passes.
- Fresh acceptance: focused source/replay suite `18 passed in 1.26s`, compileall and diff checks
  pass. Frozen environment full regression is `713 passed, 2 skipped in 72.87s`.
  Research-engineering evidence spec `624a22e4...1c587` is accepted. The new loader is 460 lines;
  no hand-written source crosses the 600-line review threshold (existing maximum remains 590).


## 2026-08-09 Switched-Reliability Formal Result

- Executed the frozen validation namespace exactly once from clean pushed main commit `c6afeb2`
  under immutable run `switched-reliability-gate-v1`. Design spec hash is `aab77f1b...`; contract
  canonical SHA-256 is `a55dbf98...`. Validation contains IDs `64..79`, 16 episodes and 1,024
  target steps; reserved test `80..95` was not instantiated. No hardware was accessed and PPK2
  remained off.
- The report is RED. Local/static/round-robin/causal-EWMA/learned/shuffle/clock/hidden-oracle macro
  RMSE is `1.152105/0.505761/0.517178/0.481803/0.481261/0.535343/0.519541/0.450691`.
  Hidden headroom is `10.8887% < 15%`; causal EWMA is `4.7371% < 10%`; learned is
  `4.8444% < 8%`; learned wins `10/16 < 12` episodes.
- The fixed first-eight-step switch-window gain is `0.4190%` for EWMA and `-0.0574%` for learned,
  both below 10%. State shuffle changes the learned gain from `+4.8444%` to `-5.8488%`, giving the
  frozen signed ratio `-1.20735`; this means zero positive gain retained plus reversal, not a
  physical negative fraction. Attribution passes but cannot override the six failed checks.
- Every routed/diagnostic schedule has 1,024 exact-K2 selections and 2,048 payload attempts;
  schedule and delivery hashes are separate. Train and validation target-conditioned occupancy are
  exactly zero. All 11 checks, per-channel macro arithmetic, episode wins and delivery identities
  were independently recomputed.
- Report SHA-256 is `72b084f1...fae22`; captured stdout is byte-identical. Internal result
  SHA-256 recomputes to `0fee05b5...9906e`; run-manifest SHA-256 is `f20cb06f...e1a`. The run is
  bound to eight source/numeric artifacts, NumPy 2.5.1 and a clean worktree. Three independent
  read-only reviews classify it `VALID NEGATIVE`, not implementation-invalid.
- Frozen decision: `stop_synthetic_route_and_diagnose_generator_or_bidder`. Since hidden oracle
  itself misses the headroom gate, the evidence cannot isolate a bidder defect. Do not rerun v1,
  change link probabilities/dwell/IDs/model/thresholds, add a seed, or enter Q7 parity/Indoor Fire.
  A future experiment must be a new version, task and claim. The capture manifest does not list the
  external report as a separate artifact, but captured stdout is exactly that report; future capture
  tooling should register external outputs explicitly.

## 2026-08-09 Frozen Switched-Reliability Mechanism Contract

- Implemented the pre-ranked controlled five-node diagnostic without opening formal validation.
  Train IDs are `0..31`, the rejected design-spike namespace is `32..47`, formal validation is
  `64..79`, and reserved test is `80..95`. Exact split allowlists reject a test-ID alias before
  offset search or any RNG stream is constructed.
- The initial train-only target-conditioned occupancy audit reproduced an 8.33% imbalance under a
  globally permuted offset pool. Replaced that confounded design with per-target minimax offset
  assignment; train global and all five target-conditioned spreads are now exactly zero. Train
  single-prior-ACK/causal-EWMA AUROC is `0.6141357/0.7947580`, satisfying the frozen
  unobservability/local-realizability prerequisite without reading validation.
- The shared bidder is trained from privileged train-only hidden-link logits but executes from only
  prior ACK history, local reporter history, target request and outage age. Results explicitly say
  the teacher is not deployable and make no task-credit/full-CTDE claim. Static-over-local remains
  a diagnostic because the composite reference already includes local, static and round robin.
- Every routed arm pays the same four heartbeat attempts/four delayed ACK bits, exact K=2 payload
  attempts, six payload scalars and one decoder forward. Actual selector compute differs by arm and
  is reported separately under a shared compute ceiling; local is a lower-budget information
  reference. Eight-step post-switch aggregate performance is called `switch_window_task_gain`, not
  recovery latency.
- Selection schedules bind only `(episode, age, target, pair)`; payload success has its own delivery
  trace hash and counts. Tests prove payload mutation changes delivery evidence without changing a
  selector schedule, current ACK cannot change current selection, and private target mutation
  cannot change any selector schedule.
- Contract canonical SHA-256 is `a55dbf98381cf653d4980f2fa50443ed50468c8365d74096fc616f7877b1927f`.
  The plan binds model, gate, reporting, contract and CLI entrypoint files plus the reused KAIST
  ridge/Q7 metric module, half-away quantizer and `uv.lock`; it records NumPy `2.5.1` and rechecks
  all file evidence at execution. A clean pushed commit plus capture manifest will be the external source anchor.
  Focused tests pass `17`; the complete suite passes `707 passed, 2 skipped in 75.11 s`; frozen uv
  sync, dry-run, compileall and `git diff --check` pass. The hand-written audit remains below the
  600-line hard threshold; the new gate is 477 lines. The Research Engineering gauntlet accepted
  spec `aab77f1b...`; temporary spec/evidence file SHA-256 values are `3881fd86...` and
  `eab5e57c...`. No formal report exists, no hardware was accessed and PPK2 remained off.

## 2026-08-09 KAIST Persistent-Dropout Gate Result

- Executed the frozen validation-only gate exactly once from clean pushed commit `f128ca0` through
  immutable run `kaist-persistent-dropout-v1`. Contract canonical SHA-256 is `0c9583f3...6b7b`;
  processed fingerprint is `22e58ac2...3347`. The report file SHA-256 is `d07b2906...5b01`, its
  recomputed internal result SHA-256 is `2f7a9a0d...c046`, and the run-manifest SHA-256 is
  `c6fa3ade...d93`. The Research Engineering gauntlet accepted spec `84c2231a...f2ca`; temporary
  spec/evidence file hashes are `6396c1a6...f16e` and `4ad5b3c5...ca18`.
- The gate is RED. Macro RMSE for fixed-history local, train-static K=2, local-bid K=2, noncausal
  shuffle and target-aware diagnostic oracle is respectively
  `0.10533547/0.10732300/0.10646443/0.10647430/0.10272774`. Static-over-local gain is `-1.8869%`;
  local-bid-over-static is `0.8000%`, below the frozen 5% threshold.
- Local bid wins exactly 10/15 source files and differs from static on `1468/1920 = 76.46%` of
  target steps, but shuffle keeps `98.85%` of its small gain, above the frozen 50% attribution
  ceiling. Static gain, local-bid gain and shuffle attribution checks fail; onset/interior, file-win
  and pair-difference checks pass. The target-aware oracle is nondeployable and excluded from pass.
- All four arm schedules contain 1,920 selections, split into 240 onset and 1,680 interior steps;
  every target receives 480. Internal metric/gain/count/check arithmetic, contract/source binding
  and the exact stop action were independently recomputed. Three independent report fields state
  that 4 Nm test was not consulted.
- Decision: `stop_kaist_dynamic_role_without_k_burst_history_threshold_or_seed_tuning`. No Q7
  bidder parity, CTDE or extra seed is launched. The next frozen route is a controlled synthetic
  switched-reliability mechanism benchmark; it is diagnostic only and cannot replace real-task
  evidence. No hardware was accessed and PPK2 remained off.

## 2026-08-09 KAIST Persistent-Dropout Gate Contract

- Ranked three next routes before implementation: KAIST four-point persistent sensor-observation
  dropout, Indoor Fire persistent event reporting, and a controlled five-node switched-reliability
  mechanism task. KAIST ranks first because it supplies four synchronous native measurement points
  and a clean 0 Nm train / 2 Nm validation / unopened 4 Nm domain split. MetroPT semantic-v1 fixes
  representation but does not create multiple physical reporters, so it was not rerun.
- Froze an exploratory 32-step dropout task with four non-overlapping bursts per 600-step source
  file and deterministic target rotation. The target remains alive and announces its ID/onset;
  reporter age is local. This is sensor-observation loss, not node power or radio failure.
- Added a shared float ridge decoder, fixed-history multi-horizon local baseline, five-fold OOF
  target-conditional static K=2 pair and shared local-history bidder. Train-only bid outputs are
  calibrated to Q0.7; reporter features and bidder kernels remain float, so any pass first requires
  integer parity and cannot claim deployed int8 execution.
- Static and dynamic arms pay identical logical counts: three bidder forwards, three Q7 bid
  scalars, sixteen reporter feature scalars, one decoder forward and two common control fields per
  burst. This is neither a byte-level transport claim nor measured-energy equality. A noncausal
  +97 within-file shuffle is explicitly attribution-only; the validation-target step-MSE oracle is
  nondeployable and excluded from pass checks.
- Independent attack review found and closed relaxed direct-config/source calls, output traversal,
  group-rank drift and evidence relabeling. Direct in-memory execution now returns only an unbound
  schema without a PASS/FAIL action. The official executor rechecks the contract, processed
  fingerprint and source identity, then binds the result to their hashes; a final fingerprint check
  closes the load-to-write change window.
- Focused model/contract/gate/loader tests pass `23`; the complete repository suite passes
  `690 passed, 2 skipped in 66.26 s`. Compileall, dry-run and `git diff --check` pass. Both
  independent reviewers returned GO. No official validation result has yet been opened, no 4 Nm
  values were read and no hardware was accessed.

## 2026-08-09 MetroPT Semantics-Aware Normalization V1

- Reproduced the contaminating RED on the legacy fingerprint `c71e5d48...`: February-constant
  `Oil_level` and `Caudal_impulses` map validation zero to `-1e6`, with validation Q7 saturation
  `1.868%/20.014%`. The official ZIP's description PDF SHA-256 is `b00fac0e...4127`; it declares
  seven analogue then eight digital features, while the CSV reverses the publisher's Motor/Oil
  order. Classification is therefore by name, and both publisher/storage orderings are bound.
- Added `mixed_q7_semantic` normalization. Analogue channels use train-observed mean and the larger
  of standard deviation or p99.9 absolute deviation divided by 0.95. Binary raw 0/1 uses fixed
  mean/denominator `0.5/1`, giving normalized `-0.5/+0.5` and exact Q0.7 `-64/+64`; missing remains
  value zero plus mask zero. Non-binary observed digital values and non-binary/non-finite masks
  fail closed. Held-out valid states do not refit statistics.
- Generated the separate official artifact
  `data/processed/official/metropt3_apu_semantics_q7_v1`, shape `(1516948,1,15)`, processed
  fingerprint `b00323a8...`, semantic-schema SHA `02938e9a...` and transform SHA `7d5e0b95...`.
  The legacy artifact remains because the frozen gate binds it; it was not overwritten or rerun.
- The eight binary channels have 0% train/validation Q7 saturation under semantic-v1. Analogue
  validation remains out of Q7 range for `DV_pressure` 7.773% and `Oil_temperature` 9.399%; this is
  an explicit future quantization diagnostic, not permission to retune the fixed transform.
- Independent attack review first found that a self-seal could be recomputed after tampering. The
  final consumer externally pins the official transform, train split and full shape; also validates
  archive/PDF/member, metadata, schema, executable mean/denominator arrays and profile routing.
  Mean/std reseal, train-split reseal, source/schema/Q7 changes, metadata relabel and official-to-
  generic profile downgrade all reject. The official positive affine-Q7 path remains valid.
- Focused normalization/MetroPT/Q7/frozen-gate tests pass `46`; the full repository suite passes
  `671 passed, 2 skipped in 62.63 s`; compileall and `git diff --check` pass. The high-risk
  research-engineering gauntlet accepted spec `ffa1ae17...`; temporary spec/evidence file SHA-256
  values are `c2915ea1...` and `ec6e7d69...`. No hardware was accessed and PPK2 remained off.

## 2026-08-09 MetroPT Temporal-Reporter Gate Result

- Added and independently attacked a frozen validation-only one-step missing-completion gate. It
  prohibits lag 0, graph-distance propagation, per-subset experts, per-step target selection and
  synthetic reporter outages. One shared float64 masked ridge gives all 21 K=2 lag subsets equal
  train-fit weight; a separate local-lag ridge is the baseline. The first 27 reset-safe train
  segments supply 64 fit windows and the last nine supply 32 static-ranking windows.
- Validation contains 16 reset-safe 32-step windows in each of normal, early post-onset, event
  interior and early post-recovery phases. The target-aware oracle selects only once per window;
  all arms use the same shared weights and exact two reporters. Test labels and values are never
  indexed. Poisoning only the test label with NaN leaves the result byte-identical.
- Contract canonical SHA-256 is `ccd118ab...`; file SHA-256 is `ea89b02b...`. The immutable run
  `metropt-temporal-reporter-gate-v1` executed from clean commit `94aa12c`; result SHA-256 is
  `48bcbfa1...` and outer JSON SHA-256 is `c12a4d38...`. Internal hash recomputation matches and
  the run returned code zero.
- The gate is RED. Local/static/oracle aggregate macro RMSE is
  `32278.728084/32278.150107/32278.118860`; relative gains are `0.000017906` and `0.000000968`.
  Oracle phase wins are 0/4; distinct subsets are 4; schedule changes are `11/59 = 18.64%`.
  Decision: `stop_without_lag_k_window_ridge_phase_or_threshold_tuning`. No selector or CTDE was
  launched.
- The failure also reveals a preprocessing boundary rather than permission to drop channels after
  seeing the result. `Oil_level` and `Caudal_impulses` are constant one in train, receive the
  generic `1e-6` z-score floor, and contain zero in validation; those zeroes map to `-1e6` and each
  channel has about `242061` validation RMSE in every arm. Retain this negative result for the
  current representation and open a separate semantics-aware analog/digital normalization audit.
  Independent recomputation found exactly 120 zeroes among 2,048 selected validation steps, giving
  `sqrt(120/2048)*1e6 = 242061.459138` exactly. A labeled post-hoc sensitivity using only the
  already-reported other 13 channel RMSEs still gives just 0.9501% oracle-over-static, below the
  frozen 10%, so the RED is not solely an averaging artifact.
- Fresh evidence before execution: focused/attack tests `8 passed`, related MetroPT/replay suite
  `29 passed`, full suite `653 passed, 2 skipped`; compileall and `git diff --check` pass. No
  hardware was accessed and PPK2 remained off. The high-risk research-engineering gauntlet accepted
  spec `b1a971ba...`; temporary spec/evidence file SHA-256 values are `c524255a...` and
  `174b811b...`.

## 2026-08-09 LWSNDR Dynamic-Role Suitability Decision

- Rejected LWSNDR as the next dynamic-role gate after a read-only raw-loader audit and independent
  review; no formal experiment implementation was added. The official processed directory does
  not currently exist, the loader preserves neither event groups nor source hashes, and its
  chronological validation/test partitions contain zero positive labels.
- Singlehop has one global event over source indices `2343..2459`; node 1 has that identical full
  support, while node 4 is nested inside it. Multihop has one global event over `2423..2522`; node 3
  has that identical full support, while node 1 is nested inside it. Fixed K=1 therefore already
  covers the earliest onset and latest recovery inside either acquisition.
- Switching the best static node from singlehop node 1 to multihop node 3 is acquisition/domain
  recalibration, not state-dependent role evolution. The four files in a subset observe the same
  event and cannot be relabeled as independent event groups; the node-ID chain is synthetic rather
  than physical route evidence. Decision:
  `reject_lwsndr_dynamic_role_suitability_nested_event_support`.
- Preserve LWSNDR only for static reporter/message plumbing, cross-acquisition transfer and
  onset/recovery latency sanity. Do not re-split node files, tune K or invent topology to create a
  dynamic win. The next task-information budget moves to reset-safe MetroPT-3 causal views.

## 2026-08-09 Indoor Fire Propagation Entry Contract

- Added a frozen, validation-only entry gate for the pre-ranked Indoor Fire route. It verifies the
  exact source fingerprint, permits only the declared two PM channels, retains group/split-safe
  causal virtualization and labels the graph as joint synthetic propagation plus communication,
  not physical geometry.
- The comparison and stop rule are fail-closed: fit on train, evaluate on validation, keep test
  unopened, require every channel to achieve at least 10% aggregate RMSE reduction and 80% improved
  nodes, then allow only one bounded CTDE seed. Failure forbids post-hoc threshold or topology
  tuning. Existing artifacts cannot be overwritten and all outputs remain under `_exploratory`.
- The write-free CLI dry-run binds contract SHA-256
  `9eb022221b48a0f0bca107dab5557031cc855f30187bf757c86a08a467425074`, source fingerprint
  `435d6e5f...` and an 8,107,264 B dense `x+mask` estimate. Focused propagation/virtual-view tests
  pass `11`; compileall and `git diff --check` pass. No hardware was touched and PPK2 stayed off.
- The single immutable run `indoor-fire-propagation-gate-v1-seed71` completed from clean commit
  `ba30a9e`; result SHA-256 is
  `5f5a80e2c0c9f340d23a92ae00b762ab042706f7fb1308ff4993c7f6acf3e696` and the derived processed
  fingerprint is `60f9f4be...`. PM0/PM1 local RMSE `286.843/186.414` falls to
  `0.012196/0.012175`, with all 15 non-root nodes improving. Test was not consulted.
- Independent review correctly narrowed that pass: graph-distance view construction makes the
  neighbor feature nearly the target by design, so this is reconstruction plumbing evidence, not
  dynamic roles. No PPO run was launched. A stricter seeded-spatial dynamic-K upper-bound contract
  is now frozen with exact 3-of-9 budget, 84 exhaustive subsets, four validation groups and
  predeclared 10%/3-of-4/20% gates. Its focused contract/attack tests pass `12`; the broader related
  suite passes `35` and the CLI dry-run is write-free.
- Independent attack review initially found contract/config substitution, output traversal,
  event-onset RNG coupling, cross-split groups and section-shadowed provenance. All now fail closed:
  plan reloads and hashes the contract, re-derives the effective config, contains output under
  `runs/fire_cv/_exploratory`, seeds each onset independently and canonicalizes split/group
  ownership. The final review returned GO. Results explicitly declare target access, non-deployable
  status, zero switch cost and that kNN is not used in scoring.
- Executed the single immutable run `indoor-fire-spatial-oracle-gate-v1-seed71` from clean commit
  `bfbe65e`. Result SHA-256 is
  `e6ed076186239a653bb2ba44564bcb338b99f707db8fd72f27330bac8c8fd14e`; the compact report file
  SHA-256 is `932d507a...`. Test remained unopened.
- The target-aware oracle uses the same 84 three-node subsets as the train-static arm. Validation
  RMSE is static `0.889585`, oracle `0.696654` and all-nine diagnostic `0.736928`; oracle relative
  gain is 21.69% and it wins 4/4 positive groups. The route nevertheless fails because oracle
  subset changes are only `70/670 = 10.45%`, below the frozen 20% requirement. Decision:
  `stop_without_seed_k_sigma_or_threshold_tuning`. No selector/PPO was launched.

## 2026-08-09 Fixture Truth, Fleet Executor, And Runtime-Pareto Closure

- Corrected the default unattended fixture from stale node 0 to node 3/probe `001050299869`, and
  changed `marker_mapping_verified` from true to false. An unverified D0--D7 mapping now blocks
  measurement automation. The real read-only preflight sees all five probes and PPK2
  `D9BCD57B39C3`; PPK2 stayed off and no board was reset, erased or flashed.
- Added a transport-independent 5--30 node fleet controller after an observed RED import failure.
  It attests all devices before the first action, re-attests before every batch, binds hardware
  authority to fleet/update/plan/transport hashes, defaults uncertain transfer failures to rollback
  and quarantines partial confirmation. Fake transport tests cover canary halt, partial write,
  explicit no-write, identity drift and partial confirmation. No real adapter or execution CLI
  exists, so no physical DFU/OTA claim was made.
- Closed a measured-evidence defect: provisional energy previously received a measured field and
  could enter dominance. Provisional energy/runtime now remain diagnostics; report/row eligibility
  must match and measured Pareto requires complete, comparable evidence objects.
- Added an exact runtime evidence join. It binds the capacity artifact, firmware image, deployment
  graph, kernel/tile/message batch, board UID, raw JSONL and schedule. BOOT/STEP/MEM telemetry now
  re-derives step count, neighbor histogram, cycles-to-latency and stack high-water; declared values
  cannot replace the raw facts. Linked SRAM reservation, activation arena, kernel scratch and stack
  high-water remain separate, with combined peak SRAM explicitly unknown.
- Closed the remaining quality-axis direct-API gap found by independent review. Deployable Pareto
  selection now verifies the exact resource shape/contract, reloads hash-bound QAT checkpoint,
  evaluation and manifest evidence, and recomputes validation AUPRC before dominance. Scalar,
  contract, shape, cross-split bundle, old-protocol, non-QAT, duplicate-seed, non-finite metric and
  evaluation-file tampering fail closed. Deleting report/evidence fields cannot downgrade a bound
  row to the bare mathematical helper. Measured axes require firmware built from a matching QAT
  checkpoint; a two-candidate calibrated-energy positive path is covered. Independent attack
  reproduction returned GO after the two initially found relabel/downgrade defects were repaired.
- Fresh validation: affected evidence suite `84 passed`; the final complete locked suite is
  `626 passed, 2 skipped in 54.93s`. `compileall` and `git diff --check` pass. New implementation
  files are 529/232 lines; deployable-profile tests are split into 402/443-line responsibility
  groups with a 238-line shared fixture.

## 2026-08-09 Intel Rotating-Outage Task-Information Decision

- Executed the single frozen stage-A arm from clean commit `622c14a` under immutable run
  `intel-rotating-outage-oracle-v1-seed71`. All 96 validation windows are split into exactly three
  chronological blocks of 32; both train-static priority and exhaustive target-informed oracle use
  exactly two non-outage reporters in every window. Test was not opened. Contract SHA-256 is
  `3377cf35365c13a4b6a493d8fe0eb5c2551704f14efc7ed4a6f0f82e5a9a1768`; result SHA-256 is
  `63dd834800e1b1f4ac67cdab13a76e802890f0610bdc83edb464f13ec7e4b63b`; outer JSON SHA-256 is
  `5ee8753772881fa8ab085f418ea192febd05338f81737659606e621462307eef`.
- Local-only/train-static/exact-oracle RMSE is `1.657400/1.644459/1.431972`. The oracle gains
  12.92% over static and changes reporter selection in 100% of adjacent windows. Per-block gains are
  11.00%, 15.83% and 11.94%, so all three oracle blocks pass.
- The overall gate nevertheless fails because train-static improves local hold by only 0.78%, below
  the frozen 5% neighbor-information entry threshold. The validation-target oracle can cherry-pick
  informative reporters, but ordinary fixed-priority neighbor content has not established enough
  base value to justify a local-observation selector. Decision:
  `stop_intel_dynamic_role_route_and_try_indoor_fire_propagation`.
- Do not delete the failed static-to-local gate or train a causal selector post hoc. No extra seed,
  K, horizon, outage fraction or threshold was tried. Advance to the pre-ranked Indoor Fire joint
  virtual-topology/event-propagation task while retaining explicit synthetic provenance.

## 2026-08-09 Deployment-Mailbox Dynamicity Decision

- Executed the frozen seed-7 rate-matched ablation from clean commit `c36c425` under immutable run
  `uci-ps1-dynamicity-mailbox6-v1-seed7`. The run opened validation only, reported graph-4/
  mailbox-6 at runtime, used eight paired episodes and calibrated the fixed-rate control from eight
  train-only windows. Contract SHA-256 is
  `80502f2b5e8d29de38354c07a9d63b6ca8a1458b10c3cf60cda797c4f5902c75`; result SHA-256 is
  `3786d8b99464459bd905ed5505aba74755d78fa7eed0bbf953ff1bb4828612ae`; outer JSON SHA-256 is
  `1a3a9b02aa140c1ef3ba86adf33544556d0c0df32e47a405893283784b2c98ed`.
- The selected actor passes the corrected deployment Pareto preflight: warm-start RMSE/normalized
  energy `1.001998/0.586580` becomes `0.959543/0.426375`, reductions of 4.24% and 27.31%.
- The mechanism gate rejects dynamicity. Train-only realized rates
  `[0.0625,0.1875,0.43994,0.25586,0.24609]` produce validation RMSE/energy
  `0.958798/0.423200`, slightly better than full dynamic on both axes; full dynamic wins only 4/8
  episodes. Node permutation is resource-matched (0.20% energy difference) and full dynamic has a
  1.34% aggregate RMSE gain, but wins only 5/8 versus the frozen 6/8 threshold. Decision:
  `reject_dynamicity_static_duty_calibration`.
- One deterministic CUDA rerun reproduced both the inner result SHA and the complete outer JSON
  byte-for-byte. No extra seed, threshold, rate or schedule was tried. The disposable repeat was
  deleted; the compact ignored result and immutable run ledger remain. Stop complex credit work on
  this objective and retain fixed-rate duty calibration as its scheduling baseline.
- Ranked the next task-information routes without reopening any test split. Intel real-coordinate
  rotating outage/recovery is first, Indoor Fire graph-coupled propagation second and LWSNDR onset/
  recovery third; MetroPT-3 and KAIST are deferred because their virtual-view or class-balance
  limitations weaken a dynamic-role claim.
- Froze Intel stage A before execution. It uses seed 71, 96 train windows, three validation blocks
  of 32 windows, 25% rotating outage and exactly two active reporters. The train arm freezes an
  outage-aware priority using train only; the optimistic dynamic arm exhaustively enumerates every
  non-outage two-reporter validation combination. Contract SHA-256 is
  `3377cf35365c13a4b6a493d8fe0eb5c2551704f14efc7ed4a6f0f82e5a9a1768`.
- Independent review caught and prevented an unfair first implementation where static reporters
  could themselves be outaged while the oracle avoided outage nodes. Both arms now select exactly
  two non-outage nodes every window; tests assert budget equality, three-block counts, train/val
  isolation, exhaustive oracle non-inferiority, determinism and pre-window-only fallback. The
  corrected implementation is cleared for one stage-A run. Fresh full tests pass
  `586 passed, 2 skipped in 54.66s`.

## 2026-08-09 Node-3 Marker Load And Digital-Fixture Boundary

- Added a Linux hash-bound marker builder with dry-run validation and atomic artifact publication.
  The retained `operator_batch_v1` image uses 256 repetitions, GPIO markers enabled and UART/logging
  disabled. It links at `22,574 B` Flash and `7,808 B` static RAM. HEX SHA-256 is
  `d4ad96286c10e85277339c1781408302a1e78c31b7736ca4c5dbfaf72553c5c0`; manifest SHA-256 is
  `d493f2c272a07b5a31e6d9eb6641278830f96baad0019f0768a9bb23aaf65cc8`.
- A normal-user OpenOCD attempt failed at host USB permission and changed no target state. The exact
  privileged node-3 probe `001050299869` then read DPIDR `0x2ba01477`, reported APPROTECT and stopped
  before programming. After explicitly announcing the destructive operation, a bounded `nrf52_recover`
  followed by program, verify and reset completed with `Verified OK`; no other board was targeted.
- The 5.5-second post-flash marker probe collected `600,064` counter-contiguous samples with no gap,
  invalid range or saturation, but failed the marker contract: D0 was high for every sample, D1--D7
  were low for every sample and the required D7 four-pulse preamble was absent. Raw SHA-256 was
  `d657432eeb423c9c36bbd8989b6e1b652a51dd9316de2fa553862e7c5347f858`. This is a digital wiring/pin
  mismatch, not an accepted energy capture. The invalid raw trace and temporary service files were
  deleted after diagnosis; only the exact HEX and manifest remain. PPK2 output is off.
- No multimeter is required to continue. The existing limited-current/PPK/UART/DPIDR functional
  fixture check remains sufficient for provisional experiments, but does not prove SB40 resistance
  or calibrated absolute energy. The one open human action is digital-only: connect PPK2 D0--D7 to
  node-3 Arduino D2--D9 (`P1.03`, `P1.04`, `P1.05`, `P1.06`, `P1.07`, `P1.08`, `P1.10`, `P1.11`),
  common logic ground and 3.0 V logic reference; D0 must not be tied to logic VCC.
- Builder verification passed the focused tests and the full suite at `578 passed, 2 skipped`; the
  implementation is commit `3d3c575` and is pushed to `origin/main`.

## 2026-08-09 Deployment-Mailbox Repair And Soft-Credit Decision

- Found a foundational simulator/deployment mismatch before executing the next credit experiment:
  `AutoRoleParallelEnv` allocated `graph.max_neighbors=4` mailbox slots while QAT, integer export
  and firmware use `hardware.max_mailbox_neighbors=6`. Because slot count changes metadata and
  degree/missing features, prior reconstruction CTDE/action-Q runs remain useful host mechanism
  explorations but are not deployment-contract evidence.
- Added a failing 2/4 regression, changed the environment to allocate the hardware mailbox
  capacity, fail closed when a policy topology exceeds it and report the effective slot count.
  Exact NumPy and tensorized transitions now match with unequal capacities; the target 4/6 QAT
  runtime gate checks sensor/mask, mailbox/metadata, hidden, outgoing/task/gates and mailbox state.
  Commit `c83c7b1` contains the foundation repair.
- Froze exploratory soft-ranking v2 before execution, design SHA-256
  `a01865025dd563e9ce52e882323711cf6a01d78e6737ac89f6ac0094d7a1dfd7`. It uses the seed-7 QAT
  warm actor, validation only, five predeclared stratified nodes x communication/message x eight
  episodes, exact persistent 0/1 labels, a 0.5 soft-gradient probe and the same provisional action
  energy objective. Core sources, data, checkpoint and profile are hash-bound; no old 4-slot label
  is reused. Commit `c4e4f0a` contains the contract, runtime gate, CLI and tests.
- The immutable CUDA run `uci-ps1-soft-ranking-mailbox6-v2-seed7` completed on clean commit
  `c4e4f0a`. Runtime graph-4/mailbox-6 parity passed, but the route failed every effectiveness gate:
  `64/80` usable pairs versus 80 required, sample sign `0.609375` versus 0.75, Spearman
  `0.0156753` versus 0.80 and coordinate-median sign `0.50` versus 0.80. Exact deltas span
  `-1.126913..+0.072520`; gradients span `-0.562827..+0.385785`. Result SHA-256 is
  `52adc63f9ab0abe66411d0cddff327147318f90804858c471ae32daa30de84d5`.
- Per the frozen stop rule, do not tune temperature, thresholds, coordinates or episodes and do
  not train a soft scheduler. Two message coordinates have zero exact effect in all eight windows;
  the remaining coordinates show heterogeneous signs. Continue with an exact-intervention
  feasibility/local-realizability diagnosis rather than another gradient surrogate sweep.
- Fresh checks: focused parity/ranking suite `6 passed`; complete suite `576 passed, 2 skipped in
  57.18s`; compileall and `git diff --check` pass. New hand-written modules are 383/127/239 lines.
- Froze the next no-training dynamicity ablation before execution, contract SHA-256
  `80502f2b5e8d29de38354c07a9d63b6ca8a1458b10c3cf60cda797c4f5902c75`. The selected seed-7
  actor is retained only as a behavior artifact, not action-Q credit evidence. It must first
  Pareto-dominate the warm actor under corrected graph-4/mailbox-6 evaluation; only then are its
  train-rate constant and fixed node-permuted controls evaluated on the identical eight validation
  windows. Both controls must be within 2% normalized realized energy, while full dynamic must
  improve aggregate RMSE by at least 1% and win at least 6/8 paired episodes against each.
- Independent review found that the first implementation reset conditional-head credit/cache only
  once for the entire evaluation. The experiment was not run. The evaluator now resets at every
  episode boundary, and a graph-4/mailbox-6 regression proves that the second episode exactly
  matches the same seed evaluated alone. Focused tests pass `9`; the fresh complete suite passes
  `583 passed, 2 skipped in 55.19s`; compileall and `git diff --check` pass.

## 2026-08-09 Counterfactual-Credit Gate And Replacement-DK Preflight

- Executed the single frozen seed-7 action-Q arm from clean commit `6adfce9` under immutable run
  `uci-ps1-counterfactual-q-v1-seed7`. It passes its feasibility Pareto gate on the identical
  validation schedule: warm-start RMSE/energy `1.012922/0.585760` improves to
  `0.960663/0.425907`; all-on is `1.315341/1.001386`. Outer result SHA-256 is
  `6dafdef4d6ae6729dc1b919a831b775e46dd099ba9365baf3f3250067b8435e0`, and selected actor SHA-256
  is `4983d03b9a2bdd8d3d72d29f7785390075f86cb6c5e9242ac8d6f8b31cdfa0c9`.
- Froze and executed the required mechanism-alignment contract, SHA-256
  `b005cbaf7b333e7e3c10d2cb0679b1f535f92ac68a9de4749f18f9732e41768b`, from clean commit
  `1598687`. One deterministic training replay reproduced the actor fingerprint and all evaluation
  dictionaries exactly, then discarded the temporary Q critic after 10 communication/message
  coordinates x 8 exact persistent low/high closed-loop pairs.
- The alignment rejects action-Q credit. All 80 pairs have nonzero exact effects; sample sign
  agreement `0.675` and coordinate-median sign agreement `0.8` pass, but Spearman rank is only
  `0.035162` versus the frozen `0.30` threshold. Every predicted delta is negative
  (`-0.3850..-0.0352`) while exact return deltas span `-0.8950..+0.2194`. Result SHA-256 is
  `b39fac4181b72aedf2ad279d4db3f6a5c13af1eb252c9b5f516ada8ba6f9c55b`.
  Do not expand seeds or attribute the seed-7 Pareto movement to calibrated counterfactual credit.
- Began the pre-ranked fallback with a minimal exact-forward/soft-backward duty scheduler. On a
  frozen seed-31 trace of 256 steps x 7 nodes x 5 gates, including 0/1/0.5/0.25 edge cases, every
  hard active bit is identical to the deployment `DutyCycleScheduler`. A smooth threshold supplies
  finite nonzero gradients while forward credit remains exact. This closes scheduler-bit parity
  only; cache, mailbox, payload and task-output tensorization remain the next gate. Fresh full tests
  pass `569 passed, 2 skipped in 71.87s`.
- Extended that fallback with a 276-line tensorized no-fault/zero-delay role transition. A seeded
  32-step, three-node exact-environment differential test now matches active bits, compute caches,
  cached/task predictions, sensing state, payload element counts, attempted hops, received message
  and payload counts, plus mailbox payload/age/valid/sender state. A second eight-step QAT policy
  test matches every actor-local observation and frozen hidden/message/task/gate forward value.
  Custom autograd selects preserve bitwise hard forward values instead of relying on numerically
  lossy `hard + soft - detach(soft)`, while all five gate families retain finite gradients. Fresh
  verification passes `572 passed, 2 skipped in 53.94s`; new files remain 104/276 lines.
- A ResearchOps route worker ranked continuous COMA-style action credit first, exact-forward/soft-
  backward scheduling second and primal-dual energy budgeting third. An independent verifier
  revised the commitment: the current critic is only `V(s)`, continuous Beta marginalization and
  duty-credit dynamics may be high variance, so a cheaper exact paired-intervention sign probe must
  pass before any action-conditioned Q critic is implemented.
- Froze exploratory validation-only contract
  `uci_ps1_graphprop16_paired_gate_credit_probe_v1`, SHA-256
  `dbac43c59394fca9bec6a2114df3d61c7916b6db61183d0b81b77c4715fb11fe`.
  It binds the seed-7 QAT parent, processed data, provisional energy profile, 16-step/8-episode
  schedule, all 80 node-by-gate persistent high/low pairs and two byte-identical repeats. No test,
  epoch or coefficient search is permitted.
- Added the exact closed-loop paired runner, compact matrix decision and write-free CLI. A RED
  import failure preceded implementation; four focused tests now pass, including a scripted sender
  externality, one-coordinate audit, deterministic repeat and frozen-lineage dry run. The fresh full
  suite passes `556 passed, 2 skipped in 51.81s`; compileall, `git diff --check` and the file-size
  audit pass with no hand-written source above 600 lines.
- After the user moved PPK2 wiring, preflight found all five configured probes and all UARTs with
  read/write permission, plus PPK2 `D9BCD57B39C3`. PPK output was explicitly shut down. An initial
  host OpenOCD scan hit USB permission on every probe and was correctly rejected as host evidence;
  the bounded privileged read-only scan then read DPIDR `0x2ba01477` from probes
  `001050234240`, `001050247589`, `001050299869` and `001050272594`. Original node-0 probe
  `001050215937` still failed before DPIDR. No reset, halt, erase, recover or flash was issued.
- The user then identified the replacement as node 3/probe `001050299869` and confirmed that SB40
  had just been opened. No multimeter was available, so the acceptance claim was deliberately
  narrowed from physical cut resistance to safe operational isolation. A 3.3 V, three-second,
  20 mA consecutive-sample-limited preflight completed without a trip: powered mean/median/p95/p99
  was `791.34/658.63/2920.45/3627.06 uA`; the longest excursion above 20 mA was 0.26 ms.
- A subsequent 3.0 V concurrent window produced exactly 1,000,000 contiguous PPK2 samples with no
  gaps, invalid ranges or saturation while the node-3 UART booted `continuous_q7_v2` and the exact
  onboard probe read DPIDR `0x2ba01477`. Powered mean/median/p95/p99 current was
  `1805.38/1851.32/2098.29/6721.54 uA`; the longest excursion above 20 mA was 0.22 ms, so the safety
  abort did not fire. Raw/UART/SWD SHA-256 values were respectively
  `186382cdb72bbfdc0918de2044894b3a63bdce5235323426cd4d8b38d0d4b68b`,
  `797caa1ff925b884ad7a5c44fdb574691be61400437a7d0b5943e2af03b02b2b` and
  `6a81772f84266784cbaf646ef06f03bb49d3419860107f1fe94f7a869c6afeb9`.
  PPK2 output and sampling were off after close. D0--D7 remained zero because the installed legacy
  firmware has no trajectory-marker contract; this fixture trace does not update role-energy
  coefficients.
- Executed the frozen 80-coordinate matrix twice on CUDA from clean commit `7f05a46` through the
  immutable run record `uci-ps1-credit-probe-v1-seed7`. Both complete summaries were byte-identical;
  result SHA-256 is
  `d86f707e6527bdf2173626d29f03bfce37b36683bc0085a635f3a3a001c0302b`, and the compact outer
  artifact SHA-256 is
  `a53a0a60bd1cf07ea1b4c936f0075ae86d5b9e89956b380d1a40ad5402d4c38c`.
- Ten message/communication coordinates pass the predeclared sender-externality gate. The strongest,
  node-0 message, changes delivery and downstream task outputs in 8/8 paired windows and has median
  absolute other-node task-output/score-active MAE deltas `0.075195/0.034122`, versus the frozen
  MAE threshold `0.001`. This admits implementation of an action-conditioned Q critic; it is not yet
  evidence that counterfactual training beats the warm start.
- Froze the follow-on seed-7-only counterfactual action-Q contract, SHA-256
  `995dc1f0f3c5a2d62f26d365e48212496aa9dba9ac9118d3cc1a0e8d6060fb94`. It binds the exact
  paired-probe outer/result/contract hashes, the seed-7 QAT parent, data and energy profile; it
  prohibits test access, coefficient/epoch/threshold extension and any seed expansion before a
  separate action-Q versus real-intervention alignment gate.
- Added a permutation-invariant centralized `Q(s,joint_action)` with critic-only target/score,
  recurrent hidden and mailbox summaries, plus deterministic Gauss-Legendre integration over each
  of the 80 node/gate Beta marginals. The actor keeps only local sensor/mask/history/mailbox fields;
  old and current log-probabilities retain full `[time,batch,node,gate]` shape.
- Independent review first returned `REVISE`; runtime artifact/schedule/test/local-only/math gates,
  strict state/permutation checks and heterogeneous-Beta quadratic/constant-Q goldens were then
  added. The reviewer accepted the revised code only as a seed-7 executable feasibility arm. The
  actual five-point quadrature check has maximum second-moment error `0.008731` under the frozen
  `0.01` bound, and permutation error is `1.49e-8`.
- Fresh verification passes `564 passed, 2 skipped in 52.49s`, compileall, frozen dry-run lineage,
  `git diff --check` and the hand-written file-size audit. New implementation files are 307/261/269
  lines and remain below the project threshold; the existing reconstruction CTDE module is 553
  lines after adding coordinate-level old log-probability storage.
- The first capture-run invocation failed before executing the experiment because the generic
  wrapper's optional `--config` loader accepts JSON while the frozen contract is YAML. Its empty
  run directory was removed and the same design hash was rerun without that optional wrapper field;
  the experiment CLI still verified every YAML/data/checkpoint/profile hash. No failed model result
  was overwritten.

## 2026-08-09 Non-Blocking Provider Routing Follow-Up

- Delegated provider/model×effort exploration to a read-only background sub-agent so endpoint work
  cannot serialize AutoRole training, quantization, simulation or hardware preparation. The worker
  froze bounded contract `routing-anchor-v3-read-only-contract-smoke`, SHA-256
  `37bf1d92...2fd427e7`, with at most four calls and exact JSON acceptance.
- The worker executed `0/4` calls because `DEEPSEEK_API_KEY`, `ZAI_API_KEY`, `MIMO_API_KEY` and
  `MINIMAX_API_KEY` were all absent. It did not alter tracked files, shared ResearchOps state or
  competence profiles. Missing credentials and the first-pass registry capability mismatch are
  infrastructure observations, not model-quality failures.
- The active cache-normalization regression now passes: `cached_tokens=0` remains unknown without
  an explicit provider disposition. A separate non-blocking provenance mismatch remains because
  `.researchops/suite.lock.json` names the older `...144107` suite while the active fixed cache is
  `2.1.0+codex.20260809153620`; do not spend mainline budget on it.
- Restarted the Chinese project dashboard on `0.0.0.0:8765`, removed its stale `.bak`, validated
  schema v4 and synced the generated view. It now shows the six-arm reconstruction result,
  mechanism failure, provider route as parked/non-blocking and only the known-good-DK swap as an
  open human action.
- Retried pushing local `main`; SSH-over-443 was closed by the current network. Commits `86a82cf`
  and `f457b7b` remain safely on local `main`, two commits ahead of `origin/main`; no backup branch
  or bundle was created.

## 2026-08-09 Source-Safe Reconstruction CTDE Reconnect

- Froze the exploratory `uci_ps1_graphprop16_reconstruction_ctde_v1` experiment before observing
  results. Design SHA-256 is
  `b05133e78b1a37c976c5d41f0eb1c4e43682c3f9e3093c65e180dd4d4fca64e8`; it fixes seeds
  7/13/23, coefficients 0/0.15, paired all-on/fixed-half/forced-local-only baselines, validation-only
  selection, a 5% RMSE noninferiority margin and a no-post-hoc-extension stop rule.
- The pre-execution contract audit superseded draft SHA `50b6679c...0bfc4` before any training
  result existed: evaluation episodes (8), selection seed (7) and masked-MAE reward semantics are
  now explicit rather than hidden defaults. No metric, seed, baseline or budget changed after
  observing an outcome.
- Added a reset-safe masked-reconstruction replay factory backed by dataset `edge_index`. It exposes
  only masked local sensor/mask and mailbox observations to the actor, retains source/topology/mask
  provenance and rejects the test split. The parallel environment now supports an optional
  per-node task-score mask; unmasked nodes incur no fabricated task error while resource cost remains
  observable.
- Added a QAT-specific reconstruction role policy that freezes the exact deployable cell, task head
  and message content. PPO trains only a direct or latent continuous gate path. The centralized
  critic separately receives the global target and score mask, and the policy API has no global-state
  parameter.
- Added the minimal RMAPPO rollout/evaluation path, strict parent/data/seed/task-scale contract and a
  write-free CLI dry run. RED tests first failed on the absent replay, policy and CTDE modules;
  the fresh focused suite now passes 11 tests. The correct compile command is
  `uv run python -m compileall -q src scripts`; bare `python` is absent on this host.
- The independent provider-routing branch fixed ResearchOps cache normalization in source commit
  `38c5b49` and refreshed/reinstalled active plugin cache
  `2.1.0+codex.20260809153620`. Missing explicit disposition now remains `unknown`; no provider call
  or competence-profile update occurred.
- Fresh implementation verification passed the 11 focused reconstruction-CTDE tests; after adding
  the strict dual-gate summary, the complete suite passes `552 passed, 2 skipped in 49.30s`.
  Compileall through the locked `uv` interpreter, deterministic
  dry-run lineage checks, `git diff --check` and the 600-line hand-written-file audit also pass.
- Executed all six frozen CUDA arms through immutable ResearchOps run manifests on clean commit
  `86a82cf`: seeds 7/13/23 crossed with resource coefficients 0/0.15. Every run completed with
  finite metrics, identical within-seed validation schedule hashes across policy/all-on/fixed-half/
  local-only, and `held_out_test_consulted=false`.
- The strict summary has SHA-256
  `22a9e56b22019d886e75f94573ea69730aa13b3c8fe7d363ba32557bc11e82e3`. Coefficient zero reaches
  mean final RMSE/normalized energy `0.952343/0.524866`; coefficient 0.15 reaches
  `0.956272/0.524681`. Both pass the frozen final-vs-all-on deployment gate in 3/3 seeds.
- Mechanism attribution is negative. The common warm-start initialization averages approximately
  `0.939082/0.500000`; final PPO actors dominate it in 0/3 seeds for both coefficients, while it
  dominates the final actor in 2/3. Relative to coefficient zero, coefficient 0.15 changes mean
  energy by only `-0.000185` (about -0.035%) and worsens mean RMSE by `+0.003929`. The disposition
  is `retain_warm_start_gate_baseline_redesign_ppo_credit`; no epoch/coefficient extension is run.

## 2026-08-09 @yuanhao-bai GPIO Follow-Up Quality Audit

- Discovered the new remote `yuanhao/gpio-power-profile` at `713f59f`; it is one unique commit
  after the prior branch convergence and retains @yuanhao-bai's human author metadata.
- Reviewed all textual content and the official `.ppk2` container metadata rather than treating a
  conflict-free merge as correctness evidence.  The commit contains no firmware change: it adds a
  30,258,097-byte raw session, six duplicate PNG/SVG plots, four CSV tables, a report and one
  413-line analysis script.
- Classified the compact session/hash observations as historical provenance, but rejected the
  files from the active tree.  The script consumes official-App processed current and lacks the
  current counter/range/saturation checks, capture-bound firmware identity and idle-subtracted
  operator contract.  The stricter tested raw32 analysis path on `main` supersedes it.
- Recorded raw-session SHA-256
  `3b0fc54cf15b232ce397f51d39a1205c9eb3c73e14a480f4e30e16b8c1a02bbb` without importing the
  30.3 MB archive.  Its fixed five-role result is not continuous-role evidence and is not used to
  update the measured-energy profile.
- Continued provider/model-effort investigation as an isolated ResearchOps worker task.  It has
  no AutoRole write scope, no hardware access and cannot update competence profiles until its local
  contract and independent acceptance pass.
- The background v2 audit made zero provider calls and zero competence-profile updates.  Local
  response-contract fixtures pass, but ResearchOps still maps `cached_tokens=0` to a cache miss;
  because zero does not prove a provider cache disposition, cache/TTFT/cost evaluation remains
  closed until that normalizer preserves `unknown`.  This is tooling evidence, not a model failure.
- Fresh verification passed `45` focused PPK2/profile tests and the complete suite at
  `539 passed, 2 skipped in 49.32s`; `git diff --check` and the 600-line hand-written-file audit
  also pass.

## 2026-08-09 Continuous-Role Energy Gates And Model-Routing Audit

- Split the continuous-role experiment into capture readiness and paper-evidence readiness. The
  capture plan now uses only onboard J-Link, permits moving the one-shot image to another known-good
  DK, and has no current human action. Repeatable automatic loading is not required: the policy is
  one automatic attempt, one known-good-DK migration, then a single human flash if necessary while
  the agent verifies the hash and automates capture. Calibration validation, known-load and the
  validation-quality margin remain later evidence gates rather than prerequisites for sampling.
- Added the `continuous_role_trajectory_v1` ten-condition protocol with D0--D7 semantics, five
  explicitly disabled unmeasured event terms, three initial independent power cycles and a stop at
  five only on variance/close-ordering/integrity triggers. This corrects the earlier ambiguity:
  five historical cycles are a repeated discrete-role baseline, not five continuous-role points.
- Generated the official 256-step artifact from UCI PS1 graph-propagation validation, the selected
  seed-23 task-scale-v3 QAT checkpoint and its exported header. The 31,232 B fixed-record stream
  binds processed/checkpoint/header/topology identities, source indices `102300..102555`, five
  reset boundaries, 108 distinct 5D latent/action vectors and 205 changed-action transitions.
  Binary SHA-256 is `10cf33a12340848fa64b9753888357c817a2f4b7cec20864bf2fd9bb997b4988`;
  expected-output CRC32 is `d93334c1`. Deterministic regeneration, per-step QAT/integer exactness,
  reset handling and bit-flip rejection pass. This is `Host-verified`, not an MCU digest result.
- Added a generated Flash-resident trajectory header and a production C++ replay/digest consumer.
  Host C++ returns expected CRC32 `d93334c1`, failed step `65535` and `exact=1`. A fresh Zephyr 3.7
  build links at 54,688 B Flash / 7,616 B static RAM; `nm` places the exact 31,232 B trajectory in a
  read-only `r` symbol rather than SRAM. HEX SHA-256 is
  `e7e276ae12d411ead9bb5141ce66949f63fbeaf933f1fbae1762b8b112876625`. The first build command
  failed before configuration because bare `west` was absent; `uv run west` is the correct locked
  entry and passed.
- Executed the only permitted current-DK privileged read-only attach while PPK2 supplied 3.0 V.
  J-Link `001050215937` opened and reported `VTarget=3.300 V`, then failed before DPIDR with
  `cannot read IDR`; no erase/recover/reset/program occurred. The associated 950,016-sample stream
  has zero counter gaps, invalid ranges and saturation, with raw SHA-256
  `3152e7a80adbc4f9a3d3115007d9f339af6442b9874465ed87aeeb02fa684a34`. An earlier unprivileged
  attempt never opened the probe (`LIBUSB_ERROR_ACCESS`) and is not counted as a target attach; its
  equally valid diagnostic raw SHA is `2c2dfa9a...33498`. Both disposable raw streams were removed
  after these compact facts were retained. Current-DK automation is closed; replacement-DK wiring
  is now the sole human board action.
- Added strict measured-energy report joins to deployable profiling and an opt-in measured-energy
  Pareto axis. Exact resource-artifact SHA, firmware-image SHA and kernel must match. Provisional
  reports remain opt-in. Paper-eligible reports require calibrated conversion evidence, which may
  be a known-load validation or an official-App cross-check; the latter is not mandatory.
- The ResearchOps project model registry was missing despite prior native subagent work. A supported
  resume/upgrade populated 29 model-effort arms: eight GPT-5.6 Sol/Terra/Luna arms are enabled.
  Four representative external endpoints were probed. DeepSeek V4 Flash passed at 1.874 s;
  ZAI failed with insufficient balance, and MiMo plus MiniMax failed authentication. These failures
  are endpoint evidence, not competence scores.
- A direct DeepSeek high-effort survey consumed its 900-token and 2,400-token budgets almost
  entirely as hidden reasoning and did not produce a complete answer. The non-thinking arm returned
  a complete 818-token audit in 9.80 s. Independent verification rejected it at quality `0.68`:
  it correctly separated capture from paper evidence but incorrectly proposed subtracting the
  independent J2/J-Link domain and an unproven LDO background. Two `route-run` attempts failed at infrastructure boundaries (dirty-worktree
  Codex isolation, then an empty gateway text extraction), and are retained as failures rather than
  presented as successful routed surveys.
- Added optional normalized realized-action energy to the continuous RMAPPO smoke. A frozen RED
  test first failed on the absent metric; the GREEN path loads the existing provisional schema-v2
  profile only with explicit opt-in and reports task return, normalized energy and total reward
  separately. Across seeds 7/13/23 at 64 updates, coefficient `0.0` gives task return/energy
  `0.77040/0.48678`; coefficient `0.15` gives `0.77823/0.37135`, a 23.71% energy reduction. Neither
  arm passes the all-seeds-above-fixed-half gate. Compact result SHA-256 values are
  `f9d0a155...505a61` and `a63b46f7...27d24`; the disposable smoke JSON files were deleted after
  this summary was recorded.
- Reinstalled ResearchOps plugin `2.1.0+codex.20260809144107`; its source commit `276cd1f` preserves
  cached-input, reasoning-token, TTFT and completeness telemetry without converting missing values
  to zero. A background four-call routing anchor had zero accepted results because the local
  contract/grader failed; no provider competence or cache conclusion was updated, and provider
  exploration remains off the AutoRole critical path.
- The final focused trajectory/firmware/RMAPPO/energy suite passes `28 passed`; the complete suite
  passes `539 passed, 2 skipped in 49.96s`. Compileall, deterministic header regeneration, artifact
  validation and `git diff --check` pass. The hand-written audit has no file above the 600-line hard
  review threshold; all newly touched implementation files remain below 500 lines.

## 2026-08-09 Chinese Dashboard, Concurrent P22 Retest, And Energy Events V2

- Reworked the ResearchOps project dashboard into a complete Chinese interface rather than merely
  translating headings. Objective/focus, validation gate, evidence, experiments, blockers and
  operator actions now explain what each field means; the layout uses a compact gate rail, balanced
  evidence/experiment grid and responsive single-column mobile view. HTTP, localized-content,
  plugin validation, smoke and package tests passed. The source commit is `1ae4a3e`, plugin version
  is `2.1.0+codex.20260809134344`, and the live service remains on `0.0.0.0:8765`.
- Confirmed that `sudo usermod -aG dialout dodo` updated `/etc/group`. This already-running agent
  process does not inherit the new group until a fresh login, so the audited Docker-group wrapper
  was used only for the PPK serial path; the durable normal-user fix is nevertheless in place.
- Completed the delayed simultaneous P22 Source Meter/read-only SWD diagnostic. The 24 s capture
  contains 2,400,000 samples with zero counter gaps, invalid ranges or saturation. During the
  powered 20 s interval, provisional mean/median/p95/p99 current was
  846.9346/863.6129/950.6686/975.6275 uA. Twelve samples exceeded 20 mA and three exceeded 50 mA,
  but the longest run over 50 mA was three samples and never met the 100-sample shutdown rule.
  Raw SHA-256 was `05f8b31e21ebf92371b009a2adabfa6c1e725902419a2097394d44dddc961be0`.
- In that same powered window, privileged xPack OpenOCD opened exact probe `001050215937`, identified
  its nRF5340 J-Link OB and reported `VTarget=3.300V`, then again failed before DPIDR with
  `Error connecting DP: cannot read IDR`. No erase, recover, program or reset was attempted. PPK2
  sampling/output stopped cleanly. The unmarked, uncalibrated, non-paper raw diagnostic was deleted
  after its integrity, current statistics and hash were recorded.
- Upgraded the training energy contract to schema v2 while retaining schema-v1 compatibility. Five
  action terms and five event terms now carry explicit source/evidence class; normalization is fixed
  rather than silently changing as new events are measured. Received messages/payload elements,
  role-update events, role-switch L1 and one-shot fault recovery propagate through the environment,
  PPO reward, schedule manifest and evaluation component breakdown. Every unmeasured event remains
  zero with `unmeasured_disabled` provenance.
- A dry run bound schema v2, profile ID and the processed fingerprint
  `a188c2d151af927fc751bb63dd0b8157723e1aea425cf323b43f5ea1d1bfc23e` into the CLI plan. A real
  one-update CPU replay-PPO smoke then completed at 4.241234 uJ/node-step: compute 4.026599,
  sensing 0.093316, communication 0.068368 and outgoing message 0.052951 uJ. Event contributions
  were correctly zero pending measurement; received payload and role-update rates were still
  reported. This is plumbing evidence, not convergence or Pareto-selection evidence.
- Targeted tests pass `48 passed`; the complete suite passes `523 passed, 2 skipped in 49.99s`.
  Compileall, `git diff --check` and the hand-written file audit pass with no file above 600 lines.
  The research-engineering gauntlet accepted the medium-risk change: spec hash
  `ede905da3142d5796046dff10ba55a319979b5f77b1015cab85a4296745f5061`, evidence SHA-256
  `05e40325585454b997b575b077204a56ef58911817846208bf74c28c875955ce`.

## 2026-08-09 Live Dashboard, P22 Retest Gate, And Session-Hook Repair

- After the latest J2 reconnect, all five configured SEGGER probes and PPK2 `D9BCD57B39C3`
  enumerate again. Node 0 remains bound to probe `001050215937` and `/dev/ttyACM6`; this proves
  interface enumeration only, not target SWD connectivity.
- The planned concurrent P22 Source Meter/SWD window did not energize the target because the
  current login cannot open PPK2 `/dev/ttyACM2`: the device is `root:dialout` mode `0660`, user
  `dodo` is not in `dialout`, and non-interactive sudo is unavailable. No new current samples,
  target read, erase or program were produced. The next gate is normal dialout membership plus a
  new login session, followed by a bounded 3.0 V capture and simultaneous read-only DPIDR check.
- Started the ResearchOps project dashboard on `0.0.0.0:8765`. Local, LAN
  (`192.168.1.20:8765`) and Tailscale (`100.81.98.115:8765`) HTTP reads all passed. The server
  publishes only `.researchops/state/dashboard`, and `.researchops/` is excluded locally through
  `.git/info/exclude`; the AutoRole worktree remains clean.
- Diagnosed the repeated session-start hook exit code 1 outside AutoRole: the installed
  ResearchOps source hook invoked nonexistent `python` and forced the Gemini adapter. Updated the
  source-installed conventional hook to the Python 3 Codex hook contract, added a source-hook
  parity regression, refreshed the plugin cachebuster, reinstalled version
  `2.1.0+codex.20260809132809`, and verified a SessionStart payload returns code 0. The plugin
  repository passed validation, smoke, package and plugin-validation checks; commit `007be27` was
  pushed to its main branch.

## 2026-08-09 J2 Replug Boundary And P22 Evidence Cleanup

- Re-enumeration after the user's latest node-0 J2 replug remained complete: all five configured
  SEGGER probes and PPK2 `D9BCD57B39C3` were present; node 0 stayed bound to probe
  `001050215937` and `/dev/ttyACM6`.
- A listener was opened before applying 3.0 V from PPK2. The 14 s cold-power window captured
  1,450,048 valid samples with zero counter gaps, invalid ranges or ADC saturation, but the relay
  saw STEP/TX only from nodes 1--4 and no node-0 BOOT/STEP/TX. Provisional powered-current mean,
  median, p95 and p99 were 837.08/863.61/950.67/975.63 uA. The raw SHA-256 was
  `7581552deffc88e9d6ef26f1882cde3aaca048ea9b5ed548fb89997fabb3f3ca`.
- A separate 18 s powered window tested the exact probe read-only. OpenOCD opened the onboard
  J-Link and reported `VTarget = 3.300 V`, then failed before DPIDR with
  `Error connecting DP: cannot read IDR`; no erase, recover or program was attempted. Its
  1,850,048 samples also had zero gaps/invalid ranges/saturation and a provisional 840.79 uA mean.
  Raw SHA-256 was `a2a929654576c73393e956b9c8378569c7282c7af8d3981701f40a4ce2a901d0`.
- The immediately preceding physical J2 cycle had restored one attach and allowed exact scalar-v3
  HEX `83a32ec4ab2369a7da9b0697f8408ff01afeebf901edeeec5a7c47dae81f5ee9` to program and verify,
  but a second attach in the same powered interval failed and a later 12 s cold-power relay also
  lacked node 0. That cold-power trace had a provisional 837.65 uA mean and raw SHA-256
  `dcb6cf251a7c15d97172f5e4e1dc2d1c31583eaf378f42e20343833c747228ac`.
- Every capture exited with PPK output and sampling off; an explicit final shutdown also passed.
  All four traces are unbound, `Calibrated=0`, marker-free and not paper eligible. Their compact
  integrity/current/hash results were retained here and their roughly 32.4 MB of raw exploratory
  files were deleted rather than accumulated.
- Node 0 is on USB path `1-6.1` behind the Genesys Logic `05e3:0610` four-port hub. A fresh
  privileged `uhubctl` 2.6.0 capability query reported `No compatible devices detected`; this hub
  cannot be relied on for per-port J2 power cycling. No repository dependency or permanent tool
  installation was added.

## 2026-08-09 Hash-Bound Fleet Rollout Simulation

- A detached prior-HEAD check reproduced the fleet-v1 boundary: the plan was deterministic but
  emitted `rollback.ready=false` with
  `previous_confirmed_image_artifact_not_bound_in_update_manifest`. The temporary worktree was
  removed immediately; no branch, tag or backup artifact was created.
- Fleet-update schema v2 now requires every target to name a declared rollback image. Loading and
  planning rehash both target and rollback files; the rollback SHA must equal the node's expected
  current-image SHA. A changed, missing, cross-node or unknown rollback artifact fails closed.
- Added a host-only deterministic rollout simulator for one canary and later batches capped at
  five. It covers transfer, unconfirmed boot, target self-test, target-hash barrier, confirmation,
  confirmed-hash verification, pre-confirmation rollback, partial-confirmation quarantine and
  halting future batches. It cannot access a transport and always reports
  `hardware_mutated=false` and `ready_to_execute_real_update=false`.
- A fresh 30-node success run ended with 29 confirmed nodes plus one already current, seven batch
  barriers and 181 journal events; report SHA-256 was
  `ebe6897b7c6b6edf5d910f5ff366aded288ecfa40f015f763208eace7ba2a604`. Injecting a node-7
  self-test failure halted batch 2 with six confirmed, five rolled back, eighteen blocked and one
  already current; report SHA-256 was
  `a75aae6f8d6824ce0d92f045a47ec787909de6613e523fe30529ca0b5a22878b`.
- The targeted fleet suite passes `23 passed in 0.65s`; the complete frozen suite passes
  `520 passed, 2 skipped in 50.48s`. Compileall and `git diff --check` pass, and the hand-written
  file audit remains below the 600-line review threshold (maximum 590 lines).
- An optional `uv run --frozen ruff check` could not start because Ruff is not in the locked
  environment. No formatter/linter dependency was added solely for this change; the zero-overlong-
  line audit, compileall, targeted tests and full suite provide the retained code checks.
- Fresh Zephyr 3.7/SDK 0.16.8 builds pass the opt-in OTA regression. The model-only image links at
  29,816 B Flash / 13,516 B static SRAM. The BLE SMP application links at 166,208 B / 36,336 B;
  its margin-aware primary-slot headroom is 275,824 B. MCUboot uses 32,642 B and leaves 16,510 B
  in its partition. Both slot audits pass static capacity/address-layout checks, but
  `deployment_ready=false` and the OTA build still uses the bundled test key. Audit SHA-256 values
  are `3b2fde0237f4192f0bb9e4ee66cf6c81d1cbc3dab5e649c58b728ffbef8c6c75` and
  `28ee81519b91f55a63164e09d3f124923e0cabd01debbe74c6efeb99e0cdc37b`.
- The first two opt-in build invocations failed before compilation because the shell lacked the
  Zephyr environment and then used obsolete `$HOME/zephyrproject-3.7` paths. `PLAN.md` now matches
  `setup_zephyr.sh` under `$HOME/.cache/autorole`; the corrected fresh build passed.
- The research-engineering gauntlet accepted the medium-risk change. Spec hash was
  `5fac41e7c4360870277ef5a2f762db834f0415c3fc120d675bf35d33d61aaee0`; evidence-file SHA-256
  was `978c53cf47a39d64ec8299297bed8e8b585ead76858f2dfad66b3d8a69d7ec03`. Temporary manifests,
  reports, build trees, audits and gauntlet files were deleted after these compact results were
  recorded.

## 2026-08-02 SB40/P22 Source-Meter And Onboard-J-Link Bring-Up

- After the user reconfirmed SB40 was open and the fixed P22 wiring was complete, a fresh 3.0 V
  Source Meter recheck captured 250,048 samples / 2.50048 s. It had zero counter gaps, invalid
  ranges or ADC saturation; the longest interval above 20 mA was 11 samples / 0.11 ms and the
  software protection did not trip. Raw SHA-256 was
  `722470d23315dd027d3a640fafc717e4c4b37c8e28a178cf853054217660ba46`.
- A separate 25 s service window captured 2,550,048 valid samples with the same 11-sample maximum
  over-limit run. J-Link `001050215937` enumerated and reported `VTarget = 3.300 V`, but OpenOCD
  failed before DPIDR with `Error connecting DP: cannot read IDR`; no erase, recover or program was
  attempted. Both windows ended with PPK2 output and sampling explicitly off. Their manifests and
  raw hashes were inspected, then the two unbound/non-paper exploratory directories (about 11 MB)
  were deleted; the durable result is this record rather than accumulated raw data.

- After the user opened SB40, verified the P22 target-side connection and fixed the board at
  SW6=`DEFAULT`, SW9=`VDD`, SW10=`OFF`, SW8=`ON`, the host explicitly shut PPK2
  `D9BCD57B39C3` down before testing. All five configured probes still enumerated; DUT node 0 is
  probe `001050215937` and UART `/dev/ttyACM6`.
- A 3.0 V, 1.5 s P22 Source Meter preflight completed with 200,064 samples, no counter gaps,
  invalid ranges, ADC saturation or sustained overcurrent. Provisional peak current was 3.497 mA;
  the 20 mA/100-sample protection never accumulated one over-limit sample. Output and sampling
  were both off on close. Raw SHA-256 was `bb537cac0a7170b98ef30f4f367747c3da2096b8b07e2b9cd122827f11c77540`.
- While PPK2 powered the SoC, the exact onboard J-Link reported SWD DPIDR `0x2ba01477`. The old
  image had APPROTECT engaged, so the explicitly targeted service operation performed one
  `nrf52_recover`, programmed scalar v3 HEX
  `83a32ec4ab2369a7da9b0697f8408ff01afeebf901edeeec5a7c47dae81f5ee9`, verified it byte-for-byte
  and reset it. No other board was touched.
- A clean power-on UART capture then reported
  `AR1 BOOT node=0 quant=continuous_q7_task_scale_v3 task_scale_log2=1`, followed by RELAY,
  STEP/TX and MEM telemetry. It identified the scalar kernel, 180 B activation/inference scratch
  and live node-0 role/action/task output. The 12 s current window had 1.526 mA provisional mean,
  1.812 mA median, 2.178 mA p95 and 4.999 mA p99. A 410 mA unfiltered autorange/inrush maximum
  lasted only one sample; the longest run above 20 mA was 20 samples/0.20 ms and did not trip the
  sustained-fault gate. The PPK metadata still says `Calibrated=0`, so none of these current values
  is paper-eligible.
- Programmed UICR APPROTECT to the nRF52840 hardened-debug disable value `0x5A`. In the same powered
  window a post-reset attach succeeded and read FICR DEVICEID
  `0x0fc98ec93018ea1b6` plus UICR `0x0000005a`. After a later PPK off/on transition, however,
  OpenOCD repeatedly failed before DPIDR with `cannot read IDR`, while UART still showed the model
  booting. Exact-probe USB reset, VCOM/DTR/RTS toggling, connect-under-reset and a bounded 3.3 V
  control all failed the same way. This leaves repeated flash-after-power-cycle open; the single
  successful recover/program/verify and normal power measurement remain valid but are not called
  a fully unattended development loop.
- Every bounded capture closed with PPK output and sampling disabled, followed by an explicit
  `ppk2.py shutdown`. Failed control traces are exploratory and will not be retained as model-energy
  evidence; only their durable diagnostic result and compact manifests/hashes are kept.
- Tightened the v3 report chain after hardware bring-up. Twelve float/PTQ/QAT-v2/QAT-v3 validation
  reports were rerun rather than edited, and all now bind the generated topology SHA-256
  `8d86236048870f62ddcc14887a6db0992c0776c83a009f0455b3baf0ae3cad07`, task scale, quantization
  contract and deployment identity. The strict summary retains the same 3/3 improvement and
  `0.46642` mean RMSE; its refreshed SHA-256 is
  `61b68582e064dd31c89182d77b0a81e5c193bfc953bea6403e744d928395a6bf`.
- Integer replay now rejects a header unless its embedded checkpoint SHA, stage and data
  fingerprint match the actual checkpoint/data, and records the topology hash. The 256-step result
  remains exact at 0 LSB with full/local RMSE `0.46579/0.58182`; report SHA-256 is
  `fbf82da0f5422d80d0c1120f91c8d01ad58b69dc355f1611de2bbb5711d48b34`.
- Rebuilt scalar and CMSIS tile-16/message-batch-2 from the exact v3 header and checkpoint. The
  profile tool now derives the header from `AUTOROLE_GENERATED_DIR`, archives it, verifies its
  embedded checkpoint SHA, records OTA-relevant sources and labels CMake cache evidence
  non-reproducible. Scalar is 32,904 B Flash / 13,896 B static SRAM; CMSIS is 35,424 B /
  14,088 B. Their profile SHA-256 values are
  `1d8fdb40d889a4c9e1f2bb6023ad2f6d5f079ad93a76115017caf6f000b2f4cc` and
  `c84132ea9cd891a8de9616d0e021c393f830c798719fcd0779e834286c257fde`.
- Replaced the stale P21 unattended-lab declaration with schema-v2 P22 states. The validator now
  distinguishes P21 VEXT, isolated and P22 target-side power, requires SB40 state, rejects a closed
  SB40 as a parallel-supply hazard, and permits only PPK output/effective-voltage changes between
  fixed P22 standby and powered states. The actual read-only preflight sees node IDs 0--4 and PPK2,
  reports `measurement_automation_ready=true`, and fails reflash readiness specifically on the
  unverified post-power-cycle SWD reconnect plus the not-yet-implemented executor/failure drills.
- Python compileall, profile/contract tests, `git diff --check` and the full frozen suite pass
  `509 passed, 2 skipped`. No hand-written code file exceeds 600 lines; the current maximum is
  590 and remains a split-before-growth boundary.
- The task-scaled Q7/reporting/profile group is commit `b4f7844`; the fail-closed SB40-open P22
  fixture declaration and preflight group is commit `1b2dcae`. Both preserve the configured human
  Git identity and were separated from this planning-record commit.

## 2026-08-01 Task-Scaled Q7 Reconstruction Candidate

- Added optional numeric range profiling to float validation and Q7 boundary-occupancy profiling
  to integer replay. The selected fixed-Q0.7 seed-23 endpoint put `40.80%` of full-message task
  outputs on an int8 boundary, while no exported parameter byte was `-128` or `127`. The matched
  float endpoint put `33.33%` of task outputs outside Q0.7, isolating task-output range as a more
  direct defect than parameter clipping.
- Rejected a bounded seed-13 learning-rate screen before changing arithmetic. At four epochs and
  4096 steps/epoch, validation RMSE for `5e-5/1e-4/2e-4/4e-4/8e-4` was
  `0.54880/0.53448/0.48197/0.51790/0.54958`; the existing `2e-4` remains selected.
- Added `continuous_q7_task_scale_v3`. Internal weights, bias, hidden state, message and role
  tensors stay Q0.7; a raw task byte has semantic scale `2^log2/128`. The first candidate uses
  log2 `1`, or `1/64` per LSB and range `[-2, 1.984375]`. Float-parent task weights/bias are divided
  by two at initialization, and that transform is persisted. Export headers, deployment hashes,
  compute graphs, resource reports, Python integer reference and C++ firmware reject mismatched
  scale/contract declarations.
- A strict paired summary checks common float parent, data fingerprint, validation mask/topology,
  objective, four-epoch/4096-step budget and `2e-4` learning rate. Scale-2 full-message RMSE for
  seeds 7/13/23 is `0.50791/0.42396/0.46739`, versus v2 QAT
  `0.54682/0.48217/0.52086`; all three improve. Mean falls from `0.51662` to `0.46642`, recovering
  `82.04%` of the PTQ loss and `55.78%` of the remaining v2-QAT gap. It remains `9.33%` worse than
  matched float, so it is retained for deployment validation but is neither lossless nor optimal.
  Refreshed provenance-bound summary SHA-256 is `61b68582...`.
- Exported validation-median seed 23 (`8109d046...`) to v3 header `e8d05e7a...`. Production C++
  matches Python integer hidden/role/action/message/task tensors over three recurrent steps. A
  256-step reconstruction replay remains exact at 0 LSB and gives full/local RMSE
  `0.46579/0.58182`, a `19.94%` message gain. Task-output boundary occupancy falls from `40.80%`
  to `1.86%`; refreshed replay report SHA-256 is `fbf82da0...`.
- Rebuilt the exact header and later flashed the scalar image as recorded in the 2026-08-02
  section. Scalar uses `32,904 B` Flash, `13,896 B` static SRAM,
  `3,750 B` exported parameters and `180 B` activation workspace. CMSIS tile-16/message-batch-2
  uses `35,424 B` Flash, `14,088 B` static SRAM and `212 B` activation workspace plus `128 B`
  accumulator scratch. These are compile/static results, not board latency, energy, runtime-stack
  or stability evidence. Only the two ELF/HEX pairs and compact profiles were retained; roughly
  30 MiB of temporary build trees and completed training logs were deleted.
- Reproduction entry points are `scripts/summarize_reconstruction_task_scale.py`,
  `scripts/export_int8.py`, `scripts/eval_integer_reconstruction.py` and
  `scripts/hardware/profile_firmware.py`; both new report CLIs have non-mutating dry runs. The
  correct Zephyr invocation must run from the cached west workspace with `ZEPHYR_BASE`, SDK root
  and toolchain variant set. Running west from the repository initially exposed only built-in west
  commands and failed before configuration; rerunning from the workspace built both variants.
- The initial screen made no hardware mutation; the later targeted node-0 flash and PPK2 result are
  recorded above. Calibrated phase-marked energy and repeatable reflash remain open.
- Frozen `uv sync`, Python compileall, both new CLI dry-runs, targeted contract/resource tests,
  `git diff --check` and the refreshed complete suite pass `509 passed, 2 skipped`.

## 2026-08-01 Graph-Consistent Reconstruction And Matched Q7 Bridge

- Added a reversible `graph_distance` virtual-view mode. Signal lag is hop distance times a
  declared per-hop lag, attenuation is hop-conditioned, and the generated communication graph is
  oriented from lower to higher hop count. Offline artifacts, bounded online windows and temporal
  task provenance now carry the same explicit
  `joint_synthetic_propagation_and_communication_graph_not_physical_geometry` claim. This is a
  constructed information task, not physical propagation or topology-fidelity evidence.
- Added a train-fitted/validation-evaluated causal regression gate using only previous local and
  incoming-neighbor values. On `uci_hydraulic_ps1_graphprop16` it evaluates 15 non-root nodes:
  local-history RMSE is `0.2743891`, combined local+neighbor RMSE is `0.000666619`, relative
  reduction is `99.757%`, and all evaluated nodes improve. Test remains unopened. Processed
  fingerprint is `fa3ed4c0...`; report hash is `f6b4bb42...`.
- Added a deployable reconstruction mode in which `model.task_head`, rather than a host-only
  auxiliary decoder, predicts the masked channel. Under a common 4096-step validation mask, seeds
  7/13/23 give full-message RMSE `0.75665/0.73817/0.67629` versus local-only
  `1.06934/1.05780/0.86246`; mean relative reduction is `27.01% +/- 3.86%`, with three of three
  seeds improving. Summary hash is `fe241a26...`.
- Added explicit reconstruction-only Q7 QAT and an immutable in-memory direct-PTQ transform. A
  matched float/PTQ/QAT comparison now machine-checks the same parent lineage, seed, task weights,
  evaluation contract and persisted optimization contract: 4 epochs, 4096 steps/epoch and learning
  rate `2e-4`. Mean full-message RMSE is float `0.42663`, PTQ `0.64822`, QAT `0.51662`; QAT beats
  PTQ in all three seeds and recovers `59.39%` of the PTQ RMSE loss, but remains `21.09%` worse
  than float. It is therefore not lossless. Summary hash is `d13429f2...`.
- Exported the validation-median QAT seed 23 checkpoint (`2a67b467...`) to a Q7 header
  (`7322aa62...`). Export-time Python parity passed. A first production C++ golden compile failed
  closed because the harness defaults were sensor/task 3/2 while the header is 1/1; recompiling
  with all nine dimensions read from the header produced exact hidden, role, five action gates,
  message and task output over three recurrent steps. The mismatch is dimension-contract evidence,
  not a model failure.
- Added validation-only integer replay over the actual generated topology. Over 256 steps and 1016
  masked targets, QAT and Python integer execution match every checked tensor at 0 LSB. Integer
  full-message RMSE is `0.53254` versus local-only `0.61434`, a `13.32%` reduction; test remains
  unopened. Report hash is `850fcd05...`.
- Built the exact selected header twice with Zephyr 3.7/SDK 0.16.8. Scalar uses 31,756 B Flash,
  13,896 B static SRAM, 3,750 exported parameter bytes, 180 B activation workspace and an 80 B
  compiler frame for `autorole_step`. CMSIS tile-16/message-batch-2 uses 34,276 B Flash, 14,088 B
  static SRAM, 212 B activation workspace plus a 128 B accumulator, and a 72 B `autorole_step`
  frame. The first CMSIS command omitted `-DEXTRA_CONF_FILE=firmware/nrf52840/cmsis_nn.conf` and
  failed on `arm_nnsupportfunctions.h`; the corrected build passed. The +2,520 B Flash/+192 B SRAM
  CMSIS cost is static evidence only; no latency or energy ranking is made without a board capture.
- Preserved only one clearly named scalar and CMSIS ELF/HEX pair for the selected checkpoint. Moved
  superseded host-only parents, QAT epoch-1/2 weights and reports, and obsolete pre-control PTQ
  reports to the system trash; deleted the two 30 MiB temporary Zephyr trees after copying the
  1.8 MiB canonical firmware set. No backup bundle was created.
- Refactored multi-task contracts/objectives out of the training driver, reducing it from 579 to
  479 lines. No hand-written file exceeds 600 lines; the largest is `official.py` at 590 and must
  be split before further growth. Commits are `eb0412d`, `a9c9400` and `d1aa398`.
- Main reproduction commands include `scripts/probe_neighbor_regression.py` on the graphprop16
  artifact, `scripts/eval_multitask_reconstruction.py` with a 4096-step node-block validation
  contract, `scripts/summarize_reconstruction_quantization.py` over the three matched groups, and
  `scripts/eval_integer_reconstruction.py` with the selected checkpoint/header and 256 steps.
- Targeted graph/task tests pass `13`, deployable reconstruction/QAT tests pass `25`, and integer
  runtime/export tests pass `26`. Frozen `uv sync`, compileall, five new CLI dry-runs,
  `git diff --check` and the complete suite pass `478 passed, 2 skipped` in 40.37 s. No firmware
  was flashed and PPK2 output remained off while the user slept.

## 2026-08-01 Neighbor Holdout, Credit Correction And Virtual-Graph Audit

- Added deterministic rotating node/channel holdout to replay construction, evaluation, manifests,
  experiment YAML and dry-run CLIs. Inactive task outputs remain real system zeros; dense
  `all_on_gates` evaluation isolates message/content quality from gate selection. Added a reusable
  validation-only raw-neighbor probe and a strict three-seed recovery summary whose decision rule
  requires a mean improvement and at least two of three seeds improving.
- A 48-update Intel gate-only follow-up does not justify more budget. Direct/latent-d2 held-node
  AUPRC is `0.07383 +/- 0.01348` / `0.07742 +/- 0.00845`, versus a causal raw-neighbor bound
  `0.20294`. The bounded direction is content learning, not another coefficient or width sweep.
- Added node-block masking, balanced event loss, checkpoint initialization lineage and a replaceable
  `neighbor_recovery_finetune` stage. On the real Intel graph, seed 7/13/23 held AUPRC is
  `0.11620/0.16193/0.15259`; mean `0.14358 +/- 0.01973` versus dense student `0.12741`. This meets
  the predeclared two-of-three validation criterion and recovers 21.4% of the baseline-to-raw-bound
  gap; it is a bounded direction result, not convergence or a global optimum. Because mask-channel
  and topology-schedule provenance are now mandatory, initialization-eligible multi-task parents
  use explicit checkpoint schema v3; old v2 smoke parents are diagnostic-only and were removed.
- Corrected IPPO return semantics: a decentralized local critic now uses each node's own rewards and
  values for GAE; only RMAPPO uses team-mean returns. A three-seed, 12-update diagnostic reaches
  held AUPRC `0.07999 +/- 0.01464` direct and `0.07567 +/- 0.01487` latent. Neither beats the
  schedule-paired dense student, so the corrected path is covered but no larger budget was spent.
- Re-evaluated content on identical episode-hybrid schedules. Dense student is
  `0.08388 +/- 0.00987`; the real-graph seed-13 fine-tune is `0.08690 +/- 0.01745`, a paired mean
  gain of only `0.00302` with two of three wins. A topology-randomized fine-tune instead falls to
  `0.06194 +/- 0.01198` and to `0.07098` on the real graph. Arbitrary communication graphs conflict
  with fixed physical event correlations; future virtual curricula must jointly generate graph and
  propagation, not merely swap adjacency.
- Audited virtual-view edge construction and found `(destination, source)` was written as
  `(source, destination)`. Corrected it to the repository contract, added an exact direction golden,
  and regenerated UCI/KAIST virtual16 artifacts. Their fingerprints are `3191230d...` and
  `e746d575...`; every virtual node now has incoming degree 2--4 rather than leaving node 8 at zero.
- Added AP lift over prevalence and chance-to-perfect normalized AP lift to neighbor probes. UCI
  PS1 causal lift is `-0.01060` at 25% and `-0.00688` at 50% holdout, so the current pump-leak task
  fails the entry gate. KAIST Point1 causal lift is `+0.04681` (normalized `0.70215`) but validation
  prevalence is 93.33%, so it remains an auxiliary imbalance stress test.
- Replay reports now omit embedded episode lists after retaining episode count, deterministic
  regeneration inputs and schedule SHA-256. A migration CLI preserves aggregates, curves and hashes;
  for example the 48-update report shrank from 2.60 MB to 429 KB. Compacted all compatible local
  replay reports and removed invalid selection outputs, superseded per-schedule reports, failed
  policies/checkpoints and stale wrong-edge virtual smoke. The Intel exploratory tree fell from
  about 12 MB to 2.2 MB; three retained real-graph fine-tunes and the selected direct policy remain.
- Verification passes `462 passed, 2 skipped`; frozen `uv sync`, compileall, `git diff --check`,
  report-compaction idempotence and dry-run checks also pass. No hand-written source file exceeds
  600 lines; the longest remains `official.py` at 590 lines and requires a split before growth.
- Key reproduction commands are
  `uv run python scripts/train_replay_ppo.py --experiment-config
  configs/experiments/intel_replay_neighbor_holdout.yaml --out
  runs/intel_rl/_exploratory/hybrid_neighbor_holdout_budget48_v1.json`,
  `uv run python scripts/probe_neighbor_holdout.py --processed
  data/processed/official/uci_hydraulic_ps1_virtual16 --channel 0 --fraction 0.25 0.5
  --seed 7 13 23 --out
  runs/multitask/_exploratory/uci_ps1_virtual16_neighbor_holdout_v1.json`, and
  `uv run python scripts/compact_replay_report.py --report REPORT --out REPORT`.
- No firmware was flashed and PPK2 output remained off while the user slept.

## 2026-08-01 Stage-Contract Correction, Validation-Selected QAT And Release Frontier

- Audited the deployment-entry configuration and found a causal defect: it enters with
  `model.quantization.mode=qat_q7`, while the staged resolver previously failed to force teacher,
  student and AutoRole back to float. Thus the former “float AutoRole -> QAT” runs actually used
  Q7 fake quantization in every actor stage. Commit `bfedb42` now makes non-QAT stages explicitly
  float and removes stale sensor-input quantization state; a regression test starts from the same
  QAT entry configuration and checks every resolved stage. The earlier `0.937205/0.955060` and
  robust `0.666607` aggregates are invalid and must not be cited.
- Reused only the corrected float parents and repeated three time folds by seeds 7/13/23. With a
  fixed final checkpoint, the 3,799-parameter baseline changes from QAT-8
  `0.926614 +/- 0.073656` to QAT-24 `0.972851 +/- 0.016102`; the 99,799-parameter wide model instead
  changes from `0.953695 +/- 0.073841` to `0.880830 +/- 0.153417`. Training longer is therefore not
  a monotonic quality guarantee, especially for the larger cell.
- Added the explicit `best_val` protocol in commits `2a07f2c` and `d528450`. It evaluates only the
  validation split after each epoch, retains the earliest best state, restores it before the final
  train/validation/test evaluation, and writes protocol/metric/direction/epoch/value into both the
  checkpoint and run manifest. Test is never consulted for checkpoint selection. The official
  pipeline defaults QAT to this protocol; `final` remains an explicit compatibility option.
- Under a 24-epoch upper bound with validation selection, corrected baseline float/QAT validation
  AUPRC is `0.998391 +/- 0.001876` / `0.986483 +/- 0.012140` (range
  `0.958406--0.999292`). Corrected wide float/QAT is `0.999739 +/- 0.000342` /
  `0.997088 +/- 0.002168` (range `0.992523--0.999974`). Selected epochs span 0--22 for baseline
  and 0--19 for wide, directly rejecting a universal fixed best epoch. Fold report SHA-256 values
  are baseline `d67f0b81...`, `baa81b54...`, `e6d84403...` and wide `a4750022...`,
  `5366e878...`, `a14829e4...`. The last hash reflects a current-generator strict-resume rewrite;
  its checkpoint/evaluation inputs and metrics were reused unchanged.
- Re-ran the train-only p99.9 robust-symmetric input candidate after fixing the stage resolver.
  It reduces Q7 out-of-range values to 0.0570%, but its float AutoRole validation AUPRC is only
  `0.884486 +/- 0.004863` versus standard fold-0 `0.996725 +/- 0.002176`; its final QAT-8 value is
  `0.772993 +/- 0.138205`. The float degradation is already decisive, so no extra QAT budget was
  spent on this rejected normalization.
- Exported the nine-run median representatives, both fold 2 / seed 7, and passed automatic
  QAT/integer parity plus exact Zephyr builds. Baseline CMSIS tile-16/message-batch-2 uses
  3,799 parameters, 35,236 B Flash, 14,092 B static SRAM and 340 B modeled scratch. Wide
  scalar/direct/CMSIS use 99,799 parameters; 128,748/128,832/131,268 B Flash;
  14,348/14,348/14,540 B static SRAM; and 500/500/692 B scratch. All reserve 32 KiB Flash.
  Resource report hashes are `1786509d...`, `7ab599d2...`, `98e7560e...`, and `89787276...`.
- Ran 12 equal-near-985k but genuinely multi-axis shapes spanning depth 2--4 and independent
  hidden/sensor-embed/message-embed/message dimensions on scalar, direct and CMSIS kernels. With a
  32 KiB release reserve, all scalar/direct points fit; the largest-parameter sampled point is
  985,511 parameters at 1,014,540/1,014,608 B Flash. CMSIS overhead made all initial 985k points
  miss the release budget; a refined grid found 984,095 parameters at 1,015,564 B fits, while a
  984,263-parameter shape links at 1,015,812 B, four bytes over budget. These are sampled release
  brackets, not a proof of global architecture optimality or board stability. Report hashes are
  scalar `3c3605fe...`, direct `08db7d4f...`, CMSIS screen `c9857632...`, and refined CMSIS
  `c2ae42fc...`.
- Re-ran the fold-2 wide profile with its exact shape, data, seeds, 4/4/4 float budgets, 24-epoch
  QAT cap and `best_val`: all 12 teacher/student/AutoRole/QAT stages passed the resume lineage gate
  and were reused in 1.7 s; no training stage reran. The regenerated report records the same
  three-run mean validation AUPRC `0.998394` for that fold.
- Targeted selection/staging/profile/export/capacity tests pass `56 passed`. The complete suite
  passes `426 passed, 2 skipped`; `make smoke` independently repeats frozen `uv sync`, compileall,
  the same suite, an eight-step simulator and an eight-candidate architecture search. The
  hand-written source audit has no file above 600 lines; `official.py` is now 590 lines and must be
  split before further substantial growth. Generated Python/pytest caches were removed afterward.
  No board was flashed and PPK2 output stayed off while the user slept.
- Deleted about 44 MiB of generated runs whose stage contract was polluted or whose final-only
  selection protocol is superseded. Current best-validation runs, the corrected robust ablation,
  source-bound resource reports and all raw datasets were retained; no backup bundle was created.
- Repeated the deep-3 `(104,16,16,8,3)` and deep-4 `(80,64,16,8,4)` cells under the corrected float
  stages and QAT `best_val` protocol for three folds by seeds 7/13/23. Deep-3 float/QAT validation
  AUPRC is `0.902333 +/- 0.244081` / `0.977895 +/- 0.046386`; deep-4 is
  `0.991949 +/- 0.021973` / `0.975470 +/- 0.050033`. Both are currently dominated by compact
  baseline because one run in each collapses. Fold report hashes are `592db697...`, `7c0c6bdc...`
  and `9cc36985...`; test remains excluded from selection. No firmware build was spent on these
  dominated candidates.
- Added explicit upstream checkpoint selection and recorded dotted configuration overrides to the
  deployable profiler. A matched four-shape matrix then compared `final` and `best_val` upstream
  policies under identical three-fold by three-seed, 4/4/4 float and QAT-24 budgets. Upstream
  `best_val` lowers compact QAT validation AUPRC from `0.986483` to `0.981948`, but raises wide from
  `0.997088` to `0.997828` and deep-4 from `0.975470` to `0.992912`. It is therefore an
  architecture-search axis, not a universal recommendation. Commit `4ccf617` restores conservative
  upstream `final` as the official default while keeping QAT `best_val`; both remain explicit.
- Only the three QAT runs whose selected checkpoint hit epoch 23 were extended to 48 epochs. Wide
  fold-0/seed-23 improves `0.992420 -> 0.994395` at epoch 42; deep-3 fold-0/seed-7 improves
  `0.964129 -> 0.986332` at epoch 26; deep-3 fold-0/seed-13 remains `0.989911` at epoch 23. The
  resulting sensitivity means are wide `0.998047 +/- 0.001572` and deep-3
  `0.986147 +/- 0.007982`. The uniform-QAT-24 Pareto claim is unchanged: compact, deep-4 and wide
  are retained, while deep-3 remains slightly below compact quality with much larger resources.
  Fold report hashes are `7b1af1d...`, `eb8f5c1a...`, `90a8128b...`; extension hashes are
  `727e32e1...`, `a6e0b5f4...`, `334b0acf...`. A strict resume reused all 48 stages on fold 0.
- Exported the validation-median representatives for the final three points and passed automatic
  Python integer parity plus exact current-source Zephyr links. CMSIS tile-16/message-batch-2 uses:
  compact 3,799 parameters / 35,236 B Flash / 14,092 B static SRAM / 340 B workspace / 5,912 MAC;
  deep-4 99,255 / 130,788 B / 14,412 B / 628 B / 100,760 MAC; wide 99,799 / 131,268 B /
  14,540 B / 692 B / 106,232 MAC. All satisfy the 32 KiB release reserve. Resource report hashes
  are `0933592a...`, `7841ab5d...`, and `5ae21a85...`; board latency and energy are still pending.

## 2026-08-01 Causal Evaluation And Final-Only Diagnostic Rebuild (Superseded For Selection)

- Replaced capped recurrent evaluation over widely spaced class-stratified timestamps with the
  versioned `causal_recurrent_evaluation_v2` contract. Classification now selects one contiguous
  window containing both classes; hidden/message/head-scheduler state resets only on an actual
  index gap or declared sequence reset. Every split records the protocol and selection policy, and
  every run manifest binds the evaluation hash to the exact checkpoint hash.
- Added fail-closed checkpoint re-evaluation and cross-fold summary tools. Re-evaluated 88 retained
  evaluation files (264 train/validation/test policies); the final audit found zero stale protocols
  and every policy is `class_balanced_contiguous_causal_window`. Eight older official run trees were
  removed because their checkpoint data fingerprints no longer matched current processed data;
  they were not silently relabeled.
- The then-corrected three-seed PM deployment report was
  `runs/architecture/_exploratory/pm_deployable_contract_v2/report.json` (SHA-256 `cedae41b...`).
  Validation/test QAT AUPRC is 0.63505 +/- 0.19862 / 0.67336 for baseline-d2,
  0.92577 +/- 0.06270 / 0.85002 for wide-d2, 0.52160 +/- 0.21806 / 0.64143 for deep-d3 and
  0.52895 +/- 0.22846 / 0.56487 for deep-d4. Baseline and wide-d2 are the measured host-resource
  Pareto set under that one-epoch/final-only protocol. These values are now diagnostic only: the
  stage-contract correction and validation-selected runs in the top section supersede them.
- Under the same historical one-epoch/final-only protocol, full-channel Fire cross-fold test AUPRC
  was 0.95544/0.60293/0.83849/0.44711 for teacher/student/AutoRole/QAT; PM-only was
  0.98950/0.31907/0.87914/0.44755. This correctly exposed a training/selection failure rather than
  an integer-parity failure, but it no longer describes the retained Q7 protocol.
- Rebuilt all four then-selected QAT firmware rows after freezing that source snapshot. Baseline,
  wide, deep-3 and deep-4 use 35,204/131,236/131,364/130,740 B linked Flash and
  13,964/14,412/14,476/14,348 B static SRAM. Their report hashes are
  `c103e385...`/`168a042e...`/`c215147a...`/`16e43e63...`; all bind source snapshot
  `be68f753...`, checkpoint/evaluation lineage, generated header, diagnostic ELF and flashable HEX.
- True scheduled conditional heads now execute only about 18.95% of message heads and 92.62% of
  task heads on validation, saving an estimated 138.53 head MACs per node-step. Relative to dense,
  validation coverage-adjusted AUPRC changes 0.36740 -> 0.37143 while calibrated F1 changes
  0.53738 -> 0.52414; test AUPRC changes 0.48781 -> 0.48861 and calibrated F1
  0.65440 -> 0.61919. Scheduled firmware costs 64 B Flash (32,780 versus 32,716 B), with the same
  13,900 B static SRAM and 180 B workspace. It is a measurable sparse-execution tradeoff, not a
  selected quality winner.
- Rebuilt the zero-margin physical-Flash edges on the same source snapshot. Scalar
  `(320,16,128,8,3)` exports 1,019,575 B and links at 1,048,496 B (80 B free); `m=9` overflows.
  Direct-SMLAD `m=7` links at 1,048,128 B and `m=8` overflows. CMSIS tile-16 `m=2` exports
  1,016,851 B and links at 1,048,244 B (332 B free); `m=3` overflows. These remain build-only
  capacity brackets, not maximum stable deployed models.
- Rebuilt both isolated OTA profiles. The default image is 29,780 B Flash / 13,516 B static SRAM;
  BLE SMP is 166,176 B / 36,336 B and MCUboot is 32,642 B / 22,592 B. The OTA image fits the
  442,368 B release budget with 275,856 B headroom and passes MCUboot header/TLV/address checks,
  but uses the bundled test key and has no upload/confirm/rollback/power acceptance. The opt-in
  clean build test passed `1 passed`.
- Closed the earlier adversarial review counterexamples rather than relying on conflict-free
  integration: multitask parents now bind the exact in-memory training view/normalization and
  reject cross-seed reuse, unusable weights and internal seed mismatch; OTA acceptance requires a
  unique fitting MCUboot domain and structurally valid image; conditional heads use quantized
  scheduled duty credit, explicit validity/abstention and matching Python/integer/C++ cached-output
  semantics. Focused regression tests preserve each former counterexample.
- Verification commands passed: focused evaluation/export/capacity/firmware tests `69 passed`;
  the final suite split at the command-runner time boundary passed `203 + 203 = 406`, with two
  expected skips; every one of 26 retained OTA artifact hashes and
  all nine deployment resource reports revalidated after compaction. Deleted 7,697 resource-build
  intermediates and 1,483 OTA intermediates, retaining only report-referenced headers/ELFs/HEX plus
  the signed OTA binary. The `make smoke` components also passed frozen sync, compileall, the full
  split suite, an 8-step simulator and an 8-candidate architecture search. The code-length audit
  has no file above 600 lines; the current maximum is 547. No raw PPK2 capture was touched.

## 2026-08-01 Train-Time Periodic/Event Role Closure

- Added a default-off scheduling extension to replay PPO. One deterministic hold controller runs
  per environment, update masks are per node, held rewards remain in GAE, and only accepted gate
  samples enter clipped likelihood, entropy and advantage normalization.
- Transition update/switch penalties now enter the training reward before GAE. Existing every-step
  runs remain the default with an all-true mask and zero transition cost. Focused rollout, masked
  objective, CLI provenance and one-update integration tests pass `17 passed`.
- Ran an intentionally short, paired CUDA acceptance probe on Indoor Fire PM using one seed and
  eight updates. Every-step/periodic-4/event update rates were 1.0000/0.2500/0.2357; final AUPRC
  was 0.6104/0.6586/0.6338 and energy proxy 3.3718/3.3806/3.3790 uJ. None improved from its own
  initialization, so no schedule or convergence claim is made.

## 2026-08-01 MetroPT-3 Bounded Online Virtual Views

- Added a compact replay factory that records reset-safe `[start, stop)` source intervals and
  materializes only one causal virtual-node window. Lag history cannot cross split, run, timestamp
  gap or declared reset boundaries; seeded noise is keyed by absolute source coordinates so
  overlapping windows are bit-identical independent of sampling order.
- On the full 1,516,948-step MetroPT-3 artifact, dense eight-view `x+mask` would use 1,456,270,080 B
  and February alone 206,256,000 B. A 64-step online window uses 61,440 B, 63,488 B including event
  targets, and 252,416 B for all temporal multitask arrays; train contains 36 reset-safe segments.
- This removes full virtual-tensor materialization, not source residency: observed load peak RSS was
  about 305 MiB unnormalized and 521 MiB normalized. Focused online/materialized-view, replay,
  temporal-task and Metro tests pass `21 passed`.
- Ran one bounded CUDA training smoke on the deterministic 64-step/eight-view window. Across three
  epochs the joint loss fell 1.4961 -> 1.1845 -> 1.0325; reconstruction, forecast, aggregation and
  event components all fell. Checkpoint SHA-256 is `52a66ec9...`. With no held-out window or repeated
  seeds this is interface/trainability evidence only.

## 2026-08-01 Auditable Final-Only QAT-To-Firmware Diagnostic (Superseded For Selection)

- The stricter resume contract rejected the older stage set and ran 48 fresh stages (four shapes,
  three seeds, teacher/student/AutoRole/QAT). An immediate repeat reused 48/48 stages and trained
  0, proving the current checkpoint/data/config/budget lineage gate.
- Validation-median QAT seeds were exported for every candidate; export ran the Python integer
  parity check and each exact checkpoint linked as a CMSIS tile-16 Zephyr image. The final
  source-bound report SHA-256 is `cedae41b...`; resource report hashes are listed in the newer
  causal-evaluation section above.
- The original numbers in this campaign used an invalid recurrent evaluation sampling protocol.
  The causal re-evaluation produced validation/test QAT AUPRC
  0.63505/0.67336, 0.92577/0.85002, 0.52160/0.64143 and 0.52895/0.56487 for baseline, wide-2,
  deep-3 and deep-4. That final-only selection result is itself superseded by the corrected
  float-stage, validation-selected comparison at the top.
- Capacity and quality evidence now distinguishes a flashable Intel HEX identity from a
  path-sensitive diagnostic ELF. Source snapshot, Zephyr/CMSIS module revisions, SDK/compiler,
  generated header, checkpoint, manifest and evaluation hashes are validated when loading a report.

## 2026-08-01 Intel Topology Curriculum And Split-Safe Event Task

- Added the consumed `autorole.replay-ppo-experiment` schema and
  `intel_replay_hybrid_selection.yaml`. It promotes the accepted episode-hybrid regime from an
  untracked CLI recipe to hashed defaults for data/checkpoint identity, methods, seeds, energy
  coefficients, topology families, validation split and training budget. Explicit CLI arguments
  win, while output path, policy path and dry-run controls are forbidden inside the config. The
  real Intel dry-run resolves CUDA, the provisional PPK2 profile, held-out `line`, 12 updates and
  12 paired runs; focused tests pass `16 passed`.
- Completed all 12 configured validation runs. Coefficient-zero direct RMAPPO reaches AUPRC
  `0.579885 +/- 0.074876`, provisional energy `4.32558 +/- 0.11429` uJ and 1.698 attempted hops;
  latent-d2 reaches `0.457070 +/- 0.019145`, `3.13346 +/- 0.36867` uJ and 1.115 hops. Coefficient
  one changes these to direct `0.576251` / 4.47430 uJ and latent `0.446464` / 3.13332 uJ, so it
  adds no retained point. The report hash is `1a3053c9...`; every seed/method/coefficient shares
  its paired source-window and episode-topology hashes.
- Extended checkpoint-only role schedule evaluation to preserve the saved episode-hybrid topology
  and sampling contract. On validation-median direct seed 13, every-step AUPRC/energy is
  0.56351/4.24719 uJ; periodic-8 is 0.39673/4.15264 uJ and event-1 is 0.44447/4.23979 uJ. On
  latent seed 23, every-step is 0.46143/2.61209 uJ; every hold lowers quality and only periodic-2
  slightly lowers energy. Schedule report hashes are `e0faf8f4...` and `79630a04...`. These runs
  hold applied roles but still evaluate the actor every step.
- Added a fail-closed locked-test mode: test schedule sweeps are refused, the selected policy must
  appear uniquely in a validation-only report with matching data and source checkpoint, and the
  exact test window/topology schedule is hashed. The selected direct/zero-cost/seed-13/every-step
  policy gives test AUPRC 0.27604, positive rate 6.597%, provisional energy 4.25564 uJ and 1.465
  attempted hops. A follow-up contract correction selects threshold 0.01656 only on the locked
  validation predictions: F1 changes from 0.02198 to 0.59722 on validation and from 0 to 0.29126 on
  the identical test schedule. AUPRC and schedule hash reproduce exactly. Calibration/test report
  hashes are `3a629152...` / `c0cda033...`; no test result was used for selection or calibration.
- Added `audit_processed_splits.py` and a reusable split-audit module. Its default scope is exactly
  train/validation; test is loaded only when named explicitly. The Intel event report
  (`7ce41ce8...`) records one contiguous segment per split, train/validation missing rates
  36.54%/42.17%, injected-event rates 7.448%/7.889%, and train-standardized validation mean shifts
  of 0.845 temperature, 0.988 humidity, 0.067 light and 1.406 voltage. Focused tests pass and no
  test values were read for this diagnosis.
- Audited the legacy baselines before using them for drift decisions. The function named
  `local_event_score` had normalized each node with the same-timestep all-node mean/std, violating
  decentralized execution, and graph interpolation/gossip followed outgoing rather than incoming
  source-to-destination edges. Local scoring is now strictly per-node/current-value; the old
  spatial normalization is exposed as `centralized_spatial`, receiver-side graph direction has
  regression coverage, and an unused duplicate baseline module was removed. The older smoke
  `local_only` numbers are invalid as decentralized evidence; focused tests pass `6 passed`.
- Added a provenance-driven, train/validation-only event-invariance probe (`9d5e50a2...`). It
  resolves injection channel 0 (`temperature`) from the task artifact rather than assuming the
  CLI default. Full-split local-current AUPRC is 0.27534/0.28807 on train/validation and
  0.33775/0.37199 when restricted to observed injected-channel values. Train-fitted node centering
  reaches 0.25791/0.27409; EMA residuals span only 0.10194--0.14975 / 0.08840--0.09062; last delta
  is 0.11355/0.09980; one-hop mean/residual are 0.19124/0.21913 and 0.14992/0.10485. The explicit
  centralized all-node residual is also lower at 0.25707/0.24015. Temporal-centering integration is
  rejected for this injected task; the probe never reads test. Focused event/baseline tests pass
  `8 passed`.
- Found and repaired a second evaluation-contract defect before running schedule-variance work.
  Replay evaluation had replaced task-off outputs with NaN, and `binary_metrics` then silently
  dropped them. The former headline direct/latent AUPRC 0.580/0.457 was therefore selective quality
  over only about 30%/42% task coverage, despite the environment applying a zero task output and
  fixed abstention penalty. Protocol `system_and_selective_task_metrics_v2` now reports actual
  system metrics with task-off output zero, active-only metrics, and explicit coverage-adjusted
  metrics. New policies and selection reports bind this protocol; stale policies/reports fail
  closed.
- Repeated the exact 12-run validation matrix under the corrected metric. Direct coefficient zero
  gives system/selective/coverage-adjusted AUPRC `0.24931 +/- 0.01203` /
  `0.57988 +/- 0.07488` / `0.16889 +/- 0.01702` at 4.32558 uJ. Latent-d2 coefficient zero gives
  `0.24811 +/- 0.02064` / `0.45707 +/- 0.01915` / `0.19150 +/- 0.02861` at 3.13346 uJ. Coefficient
  one again adds no practically meaningful energy improvement. The report hash is `45a4d346...`;
  no test split was evaluated.
- Evaluated the system-median direct seed 23 and latent seed 7 on three paired 64-episode
  validation schedule blocks. The summary (`2ac52533...`) gives direct system AUPRC
  `0.23739 +/- 0.00842` at 4.24464 uJ and latent `0.20734 +/- 0.00673` at 3.39618 uJ. On those exact
  source windows, the strictly local injected-temperature score reaches `0.28034 +/- 0.01333`.
  Direct/latent trail it by 0.04295/0.07300 AUPRC on average. This rejects the current short PPO as
  a quality winner and justifies one bounded longer-budget coordinate rather than more evaluation
  repeats. Focused evaluation/stability tests pass `30 passed`.
- Added `prepare_replay_task.py` and a split-independent v2 event injector. Train, validation and
  test use independent deterministic seed streams; injected signal respects the source observation
  mask while labels retain complete generated ground truth. Existing labels, unsafe output paths
  and overwrite attempts fail closed.
- Rebuilt `intel_full` and `intel_event_seed23` after finding a graph-direction defect. The graph
  contract is source-to-destination, so bounded mailboxes require capping incoming sources per
  receiver rather than outgoing destinations per sender. The corrected artifact has shape
  `(65536, 54, 4)`, 216 edges, maximum indegree four and output fingerprint
  `a188c2d151af927fc751bb63dd0b8157723e1aea425cf323b43f5ea1d1bfc23e`.
- Coordinate-derived Intel edges now record registered-coordinate provenance and the explicit
  claim `not_radio_link_trace`. Connectivity-file and hybrid modes retain distinct provenance.
- Trained a four-epoch AMP-FP16 teacher/student warm start. The decentralized student reaches
  validation AUPRC 0.57998 and test AUPRC 0.24682 versus random baselines 0.07885/0.05758. The
  generated event task, short training and validation-to-test shift make this a warm-start probe,
  not final task evidence.
- Rejected the first 36 topology outputs after an audit proved that degree truncation disconnected
  nominal star, mesh and random-connected graphs at 54 nodes/four mailbox slots. Named exact
  topologies now fail when their required degree cannot fit; random-connected starts from a
  degree-bounded Hamiltonian path, every declared family is connectivity-checked, and the held-out
  family is now only `line`. Replay loading also rejects global train/validation/test overlap.
- Re-ran all 36 paired CUDA topology jobs from the regenerated student checkpoint. At coefficient
  zero, direct AUPRC is 0.24216/0.25000/0.23567 for real/seeded-virtual/whole-episode-hybrid, and
  attempted hops are 1.97097/0.96730/1.34076. Latent-2 AUPRC is 0.19421/0.20216/0.18838 and uses
  fewer hops. Coefficient 1 changes mean energy by less than 0.027% in every group; the four-update
  artifacts prove connected topology scheduling and hop accounting only and remain
  `paper_eligible: false`. The accepted result hashes are `fe7d4c8f...`, `1e04e1f9...` and
  `cb56b6a1...`; the student checkpoint hash is `f178951e...`.

## 2026-08-01 Operator, Memory And Fleet Host Closure

- Built the D1--D4 repeated-operator image with a 256-operation envelope at 22,574 B Flash and
  7,808 B static SRAM. D3 is CPU message serialization and D4 is mailbox construction/update; no
  radio-energy claim is attached to either marker.
- The architecture values originally recorded in this section are now historical diagnostics.
  Their final-only validation means were 0.92577/0.52160/0.52895 for wide-2/deep-3/deep-4;
  all four shapes have since rerun under corrected float stages plus matched checkpoint selection.
  The current selection is recorded in the top section: compact/deep-4/wide are Pareto points and
  deep-3 is dominated on this PM task.
- Graph lifetime reuse reduces modeled scratch from 1,056 to 500 B for the wide candidate, 920 to
  572 B for deep-3, and 848 to 500 B for deep-4. CMSIS tile 16 uses 636 B scratch versus 828 B for
  tile 64 at 131,312 B linked Flash in the current exact-QAT build. Direct SMLAD and tile-16 still
  need board energy and latency before selection.
- Corrected capacity reports to include the absolute source config, canonical config SHA-256,
  sensor/task/role/message/mailbox I/O contract and the exact firmware kernel name. Width 289 is a
  width-linked edge at 1,014,445 parameters and 1,043,340 linked bytes, leaving 5,236 bytes; width
  290 overflows by 1,736 bytes. It is not a safe release configuration.
- Added a read-only fleet manifest and canary planner for wired USB DFU, BLE SMP and mesh BLOB
  candidates. Duplicate YAML keys, public-dataclass validation bypasses, UID/probe/current-image or
  artifact-hash mismatch all fail closed. Five nodes schedule as 1/2/2; thirty schedule as
  1/5/5/5/5/5/4. Plans remain explicitly non-executable until signing, transport execution,
  test-boot confirmation and rollback recovery are implemented.

## 2026-08-01 Repeated PPK2 Closure And Artifact Retention

- Restored all D0--D7 connections after separate power and logic controls. The all-channel 5.5 s
  probe passed the D7 preamble, D0 open-gate check and raw integrity with no counter gaps, illegal
  range, saturation or unexpected D6 fault activity.
- Completed five independent marker-v2 captures. Each contains 15,350,048 samples over 153.50048 s,
  a closed D0 gate, five D5 boundaries, valid D7 framing and no sustained overcurrent. Mean sleep
  power is 12.8496 uW (CV 2.17%). Per-run median inference energy CV is 0.45% sentinel, 0.54% scout,
  0.11% relay and 0.46% reporter, so further long repeats are not decision-useful now.
- Aggregation is reproducible with `scripts/hardware/ppk2.py aggregate-series`; all five per-capture
  analyses still aggregate after raw retention cleanup. The repeated provisional compute value is
  6.48459 uJ for non-relay inference, while the observed one-neighbor relay value is 7.64359 uJ.
- Added fail-closed `ppk2.py prune-raw`: it requires a complete capture manifest, valid raw and
  marker gates, matching byte count, complete role analysis and exact raw SHA-256 before an explicit
  deletion flag is honored. Unit/integration PPK2 tests pass `30 passed`.
- Removed 245,600,768 B of analyzed raw data: cycles 4/5 of the five-repeat series and two
  superseded 59 MiB role traces. Their manifest, analysis, raw SHA and deletion tombstone remain.
  Removed six small aborted or superseded probe directories whose findings are already represented
  by retained controls. `artifacts/power` fell from 422 MiB to 182 MiB; three complete raw repeats,
  the power/logic/all-channel controls and the open-circuit control remain.
- Default future long experiments now stop after three independent power cycles. They extend to at
  most five without explicit review only when a key metric CV exceeds 5%, candidate ordering lies
  near measurement variation, integrity fails, or a paper protocol requires more evidence.
- Automation is now reported in two scopes. Same-firmware repeated measurement can run without
  moving SW6, but end-to-end reflash-then-measure is not ready because node 0 stays in `nRF ONLY`
  and no external P18 programmer serial is configured.

## 2026-08-01 First PPK2 Energy Feedback Loop

- A matched J2 control resolved the apparent low-power anomaly. With identical node-0 firmware and
  P21 3.0 V Source Meter wiring, the stable SLEEP interval measured 1,907.670 uA when J2 was
  disconnected and 4.627 uA when J2 powered the isolated DK/interface domains. The disconnected
  condition is rejected as voltage-follower/support-domain leakage or back-power, not DUT sleep.
- The J2-connected role capture contains 15,350,048 samples over 153.50048 s with zero counter gaps,
  invalid ranges or ADC saturation. It has a valid D7 preamble, one closed D0 trial gate and five
  D5 role boundaries. Raw SHA-256 is
  `e066d606fd8c3953a71cf50b9eb61760737775a72242f534ba2cf5052490191e`.
- Provisional 30 s role energies are SLEEP 403.691 uJ, SENTINEL 625.968 uJ, SCOUT 1,304.915 uJ,
  RELAY 916.866 uJ and REPORTER 847.218 uJ. Exact D2 inference bursts give idle-subtracted medians
  of 6.458/6.461/7.629/6.513 uJ for sentinel/scout/relay/reporter. These are one-power-cycle results;
  `Calibrated=0` and the missing official-app CSV golden keep `paper_eligible=false`.
- Added a provenance-checked energy-profile loader and replay-PPO CLI wiring. Measured compute energy
  can be used only with explicit provisional opt-in; legacy sensing/communication/message constants
  remain labelled placeholders, and task-head cost is zero because firmware does not yet skip it.
- Completed 50 paired CUDA runs across direct and latent-d2 RMAPPO, five seeds and energy
  coefficients 0/0.05/0.15/0.5/1.0. At coefficient 1.0, direct mean energy falls from 3.343801 to
  3.102812 uJ (-7.207%) while mean AUPRC is 0.551466 versus 0.541096 at zero coefficient. Latent-d2
  falls only 0.221%, and latent shuffling remains nearly neutral. This is a short replay diagnostic,
  not a model-quality or convergence claim. The high-coefficient artifact SHA-256 is
  `896b924ccf1311fa8ea3fdc28a7d0a994948988ac3f380416ab0f162ad3224b1`.
- Marker-v2 now brackets exact sensing, mailbox-update and message-serialization work instead of
  whole roles. The trace verifier was corrected to enforce minimum widths only for framing D5 plus
  the separately parsed D0/D7 contract; short D1--D4 workload intervals remain valid. Focused PPK2
  trace and energy tests pass: `22 passed`.
- PPK2 output was explicitly shut down before the SW6 flash handoff. In `nRF ONLY`, LEDs and the
  interface MCU/J-Link signal path are intentionally isolated; J2 is the programming connector and
  J3 is target USB, not J-Link. The handoff exposed a missing power invariant: SW10=`ON` selects
  P21, so PPK-output-OFF + SW6=`DEFAULT` left the nRF target unpowered and produced weak rapid LED
  flicker through leakage/back-power paths. Isolating all PPK wiring and setting SW10=`OFF` restored
  normal J2 power immediately. Node 0 then enumerated as `001050215937`, and shortly afterward all
  five configured probes enumerated with no missing serials.
- Marker-v2 rebuilt with Zephyr 3.7/SDK 0.16.8 at 22,574 B Flash and 7,808 B static RAM. The first
  OpenOCD attach proved the exact target and 3.300 V VTref but found APPROTECT; a serial-targeted
  `nrf52_recover` erased/unlocked only node 0, programmed the image, reported `Verified OK`, reset,
  and a separate reconnect/read-only `verify_image` exited successfully. Firmware HEX SHA-256 is
  `05b6fc741f11e65178331b080a05f59b86a16a90835553bce0074f5fe1e93725`.
- The restored harness and a power-pair-only retry both stopped on a five-consecutive-sample
  software cutoff. Offline comparison corrected the initial short-circuit interpretation: two
  known-good traces have 186--230 mA instantaneous startup peaks, while `>20 mA` lasts only 42
  samples / 0.42 ms. Five samples / 0.05 ms therefore rejected normal inrush and was not a valid
  wiring-fault discriminator.
- A VOUT-open/GND-only 3.0 V control completed 200,032 samples / 2.00032 s below a 5 mA cutoff. After
  the breadboard rails were separated, the evidence-derived 20 mA / 100-consecutive-sample cutoff
  passed a 1.5 s P21 power-pair trial. Its 250,048 samples have zero counter gaps or saturation, the
  longest `>20 mA` run is the same 42 samples / 0.42 ms, and the post-boot stable median is 3.88 uA.
  Output and sampling were explicitly confirmed off afterward.
- The passing rerouted capture discarded 79,616 delayed bytes after the prior sampling-stop command
  before metadata. A new bounded quiet-window drain kept all 40 metadata keys clean; focused PPK2
  capture, trace and energy regression passes `23 passed`.
- After the independent planner, topology-regime, alias-contract, service-power and board-farm
  changes were assembled, focused regression passed `70 passed in 1.72s`; the full repository suite
  passed `247 passed, 1 skipped in 16.93s`.
- Logic VCC/GND were added as a separate physical stage. The matched 3.0 V run completed with the
  exact same 3.878 uA stable median as power-only; stable mean changed from 4.604 to 4.614 uA, with
  zero counter gaps, saturation or floating-input activity. Logic reference therefore adds no
  measurable fixture load at this resolution.
- A D0/D7-only 5.5 s probe passed the open-gate marker contract: four D7 highs of
  101/100/101/100 samples, three 100-sample low gaps, exactly one D0 rise and no fall before the
  intentionally early capture end. All six disconnected channels stayed low. The 650,048-sample
  trace has zero counter gaps, invalid ranges or saturation and closed PPK output normally.
- Integrated and reviewed whole-episode topology regimes, capability-gated alias planning and the
  declared service-power state machine. The complete suite now passes `258 passed, 1 skipped in
  17.44s`; compileall and `git diff --check` pass, and no hand-written source/test file exceeds 500
  lines.

## 2026-08-01 Expanded Training And Engine Work Plan

- Added explicit work items for staged masked-reconstruction/prediction, graph completion,
  detection/localization and CTDE resource-control training across physical, seeded virtual and
  hybrid graphs. Source groups and derived virtual views must remain split-safe; graph-family and
  fault holdouts are acceptance axes.
- Added hop/payload/transition-aware measured costs, a static compute-graph lifetime/alias planner,
  true conditional head/block skipping, and operator/kernel/tile/chunk energy Pareto profiling.
  Predicted activation peak, linked static SRAM, RTOS/radio buffers, stack high-water and board
  latency/energy remain separate calibrated measurements.
- Implemented the first deployable-graph closure for the current dense int8 cell: a small static IR,
  deterministic bank-aware FirstFit lifetime planner and exact lowerer for the hand-written C++
  primary/secondary arenas. Default d2 reproduces 180 B activation + 256 B CMSIS accumulator =
  436 B; message batch 2/tile 16 reproduces 212 + 128 = 340 B. Capacity reports now include a graph
  hash, bank sizes, peak op and live tensor set while retaining the old formula as a temporary
  divergence assertion. Planner/capacity/C++ workspace tests pass: `18 passed`.

## 2026-08-01 OTA Cost Probe And Development Boundary

- Confirmed that PPK2 D0--D7 cannot program the DUT. A no-rewire development loop must keep the
  target supplied from monitored PPK VOUT while SW10=`ON`; the powered-off alternative isolates
  PPK, uses SW10=`OFF` plus SW6=`DEFAULT` for standard J2 flashing, then restores nRF-only/P21.
  Active SWD remains a separate power condition.
- Audited the old `prj_ota.conf`: MCUmgr was silently disabled because ZCBOR was absent, so the old
  image was not an updater. Repaired it as an explicitly non-production application footprint probe
  with bounded MCUmgr buffers and isolated host signing dependencies under `uv --group ota`.
- The original footprint-only repair measured 160,492 B / 34,928 B, but did not start Bluetooth.
  The retained explicit BLE SMP startup prototype now measures 166,176 B Flash / 36,336 B static
  SRAM versus the matched 29,780 B / 13,516 B no-OTA application: +136,396 B Flash and +22,820 B
  static SRAM. It calls `bt_enable()`, advertises the MCUmgr UUID and exposes only image management;
  it remains deliberately unauthenticated and non-production.
- A Zephyr sysbuild completed with the signed prototype application and a 32,642 B MCUboot image. The
  nRF52840 DK default layout reserves a 48 KiB boot partition, two 472 KiB image slots and 32 KiB
  storage; MCUboot metadata/trailer leaves a 464 KiB application link region. Signing used MCUboot's
  bundled RSA test key only; nothing was flashed, and upload,
  confirmation, authentication and interrupted-update recovery remain untested.
- Decision: OTA is a measured fallback candidate, not the default power/profile workflow. It
  materially reduces internal model capacity and adds resident application SRAM plus idle/update
  energy. Model-only, dormant-OTA and active-update power must be profiled as separate images.

## 2026-08-01 PPK2 No-Solder Wiring And Marker Firmware

- Re-enumerated all five configured nRF52840 DK probes and PPK2 `D9BCD57B39C3`; the hardware
  inventory remains complete. Selected node 0 (`001050215937`, LED code `12`) as the reproducible
  first DUT. After the code/test gate, a serial-targeted Docker/OpenOCD program, verify and reset all
  passed for its marker image. The other four boards retain the release firmware; PPK2 output was
  not enabled.
- Replaced the unresolved wiring placeholder with a reversible Source Meter plan: PPK2 VOUT/GND
  supplies the nRF52840 directly through P21 at 3.0 V with SW6=nRF ONLY, SW9=VDD and SW10=ON.
  Logic VCC/GND reference that same supply. VIN and every competing DK supply remain disconnected.
  No SB40/SB58/QSPI solder bridge is cut for the first trial.
- Added an explicit eight-channel devicetree mapping from PPK2 D0--D7 to Arduino D2--D9
  (P1.03/P1.04/P1.05/P1.06/P1.07/P1.08/P1.10/P1.11). The standalone profile image emits a
  four-pulse D7 preamble, one closed D0 trial gate, role/activity intervals and inference frame
  markers, then sleeps after one trial.
- The power-profile CMake path now derives every model dimension from the exported weights header,
  eliminating the previous `AUTOROLE_SENSOR_DIM` redefinition warning. A real Zephyr 3.7/SDK
  0.16.8 marker build passed at 22,590 B Flash and 7,808 B linked RAM with no dimension warning.
- Regression builds also passed for the repeating UART profile (23,600 B/7,744 B) and the fixed
  marker-disabled SLEEP control (11,690 B/7,360 B).
- Acceptance: `uv run pytest -q tests/test_power_profile_firmware.py tests/test_ppk2.py` passed all
  17 tests. Node 0 now has the one-shot marker profile and no longer shows its old slow user-LED
  identity pattern, making it the physical DUT for wiring. No current or energy result is claimed.
- Full `make smoke` passed frozen environment sync, compileall, 174 tests with one documented skip,
  an eight-step simulator run and an eight-candidate architecture-search smoke.

## 2026-07-31 Time-Series, Virtual-Topology And Balanced Replay Closure

- Added provenance-preserving adapters for the UCI Hydraulic six-pressure-sensor cycles and the
  2.66 GB KAIST rotating-machine vibration archive. KAIST is parsed directly from its verified ZIP;
  four physical accelerometer points become non-overlapping 0.1 s feature windows and complete MAT
  files remain the reset/split unit. A separate utility creates seeded causal virtual views while
  explicitly labelling them as views rather than physical nodes.
- Added masked reconstruction, next-step prediction, event detection and graph aggregation as
  composable temporal pretraining objectives. Native and virtual UCI/KAIST smoke runs completed;
  these validate task plumbing and provenance, not a final multi-stage curriculum.
- Audited the KAIST 0/2/4 Nm split. Files do not cross splits, but each contains 600 Normal and
  8,400 fault timesteps, or 93.33% positive. The old eight-episode uniform replay missed the sole
  Normal file with probability `(14/15)^8 = 57.58%`; seeds 13 and 23 therefore had 512/512 positive
  targets and their ranking metrics were invalid.
- Implemented reset-safe binary-balanced replay, an `auto` policy selected from processed metadata,
  positive/negative target and prediction-coverage gates, finite event scores, strict AUPRC
  aggregation and stratified supervised evaluation. On balanced test samples the existing seed-23
  teacher/student checkpoints give AUPRC 0.80693/0.62269 and AUROC 0.72850/0.54515; this corrects
  the misleading all-positive F1 baseline without claiming final quality.
- Ran 24 paired replay-PPO gate probes: four direct/latent IPPO/centralized-critic variants, three
  seeds and two resource coefficients. Every evaluation has 256 positive and 256 negative targets.
  Aggregate AUPRC spans 0.56029--0.56627 and every mean change from the warm start is negative;
  latent shuffle is nearly neutral while neutral/frozen/zero interventions often improve reward.
  The run validates balanced sampling and causal-intervention gates only, not role semantics or a
  best MARL method. Artifact SHA-256 is
  `e4b77497da2bbfd745aa0283ae7f6839bb6d2db9a04f40518f4f3bc9bf5aa555`.

## 2026-07-31 Deployable Architecture, QAT And Operator Profile

- Added an operator profiler and an export/build-compatible deployable-model profiler. Host FP32
  linear, MLP, Conv1D, depthwise Conv1D and GRU timings are used only to screen the search space;
  the depthwise block's lower MAC count but worse host latency demonstrates why MACs cannot replace
  target-kernel measurements.
- Ran the first matched three-seed two-channel PM screen with one float epoch and eight QAT epochs.
  Its quality/resource numbers are retained as historical board-bring-up evidence but superseded
  for model selection by the exact-checkpoint rebuild dated 2026-08-01 above. The newer run rejects
  stale resumes and binds each validation-median QAT checkpoint to its linked HEX.
- Built and ran the baseline plus all three roughly 100k candidates on separate real boards. The
  large candidates use about 129.6--130.2 KiB Flash and 14.5--14.7 KiB static SRAM and execute in
  about 6.5 ms on the 64 MHz core-scale measurement, versus roughly 0.55 ms for the baseline under
  comparable neighbor load. All retained safe inference-stack margins during real message traffic.
- Corrected causal chunk sampling so recurrent state is reset only at source-group boundaries,
  not after nearly every adjacent timestep. Added stage-specific learning-rate overrides and
  configuration plumbing; the correction is covered by deterministic adjacency/reset tests.
- Corrected the CMSIS message-weight traversal estimator: the Cortex-M4 DSP path reuses RHS for a
  pair of LHS rows, then traverses it again for the next pair. Batch sizes above two now use the
  paired-row traversal count instead of assuming one traversal; search remains focused on batch
  one/two until larger batches have board evidence.

## 2026-07-31 Uniform Five-Board Runtime And Fine Timing

- Found two acceptance defects while running mixed architecture candidates. The hardware smoke
  previously accepted a scenario when any node stepped, and each MCU mailbox retained neighbors
  from a prior topology. Added an `AR1 CLEAR`/`CLEAR_OK` handshake with bounded retries, partial-line
  handling, all-node STEP/TX readiness and a topology-degree upper bound. The strict isolated run
  then passed line, star, ring, mesh, seeded random-connected, total loss and delayed
  disconnect/recovery without cross-scenario neighbor contamination.
- Replaced the 32,768 Hz scheduler-clock inference measurement with Zephyr's 64 MHz timing source
  under telemetry builds. BOOT now reports `cycle_hz` for scheduling and `profile_hz` for STEP
  inference cycles, preventing the two units from being conflated.
- On node 0 with the same baseline model, CMSIS tile64 and four mesh neighbors, message batch 1 had
  a 35,358.5-cycle median (552.48 us) while batch 2 had 33,378.5 cycles (521.54 us). The 1,980-cycle
  or 30.94 us median reduction is 5.60%. Interrupts create a visible upper tail, so medians are used;
  energy remains unmeasured until PPK2 is wired.
- Rebuilt all five nodes from the tracked trained `continuous_q7_v2` header with CMSIS tile64,
  message batch 1, telemetry and one-second identity codes. Every OpenOCD operation programmed,
  verified and reset successfully. The uniform image is 35,456 B Flash, 14,156 B static SRAM,
  3,799 exported parameter bytes and 436 B reported inference workspace.
- A fresh strict seven-scenario smoke passed with no failed scenarios. Line/star/ring/mesh/random
  observed maximum neighbor degrees `1,2,2,2,1`, `4,1,1,1,1`, all 2, all 4, and `3,2,4,2,3`;
  the loss case recorded 66 drops and zero delivery, and recovery recorded one disconnect and one
  recovery. All five nodes produced STEP/TX in every scenario and cleared their mailboxes first.
  Raw evidence SHA-256 is
  `5cb50991b8c08c47ab5b8ebfae1fcf26e382faffac152474a4dc4704f041fc6c`.
- Reset all five targets while the relay was attached and captured BOOT for node 0--4. Every boot
  reports the expected identity pattern, QAT continuous-role contract, 64 MHz profile source,
  CMSIS tile64, batch 1 and the same 180 B activation arena plus 256 B accumulator. The boot log
  SHA-256 is `1b5c18b9151f34f8b699108c122eb600a750a230a4bc1ce3b60ab9a1234129fc`.
- Final verification at this point: `uv run pytest -q` -> `172 passed, 1 skipped`; scalar, direct
  SMLAD and CMSIS Zephyr builds link at 32,968/33,056/35,456 B Flash, and the standalone power
  profiler links at 23,432 B Flash and 7,744 B static SRAM. A final `make smoke` repeated the frozen
  sync, compileall, the same full test result, eight-step simulator and eight-candidate architecture
  search successfully. No power capture was started.

## 2026-07-31 Staged Training And First RMAPPO Closure

- Replaced three independent real-data training jobs with a strict dependency chain:
  `teacher -> student -> autorole -> qat`. Student uses a frozen centralized teacher and actual
  directed neighbor routing; AutoRole strict-loads student; QAT strict-loads AutoRole and enables
  the firmware-aligned Q0.7 forward.
- Checkpoints and manifests now carry processed-data, complete train-split, task/seed/config-chain,
  parent and current checkpoint fingerprints. Missing parents and wrong stage, task, seed, data,
  split or state shape fail closed. Discontinuities in grouped train indices reset recurrent and
  mailbox state instead of leaking history between experiments.
- The official scheduler now launches only dependency-ready jobs, parallelizes independent
  task/seed chains, blocks descendants after a failed parent, closes logs, supports a write-free
  dry-run, includes QAT, preprocesses only selected datasets and can skip a missing manual-only
  external dataset when it was not explicitly requested.
- A synthetic regression ran all four stages, verified the teacher checkpoint stayed byte-identical
  during distillation, exercised continuous-role and QAT strict loads, and proved neighbor-message
  gradients reach senders. A real LWSNDR `(4690, 4, 2)` short chain ran 32 train steps per stage;
  single-epoch task/combined losses were 0.6692 teacher, 0.6357 student, 0.5496 AutoRole and 0.3742
  QAT. The real-data QAT checkpoint then exported a 20,320-byte trained Q7 header and passed the
  exporter's automatic three-step fake-Q7/integer-reference parity gate. This is still only
  plumbing/numerical evidence, not held-out accuracy evidence.
- Replaced the fixed-flatten critic with a DeepSets-style masked mean/max critic. It is invariant
  to node permutation, supports variable node count and optional node masks/global features, while
  the shared actor still has no global-state argument.
- Added a minimal recurrent MAPPO core using GAE, clipped PPO, shared `AutoRoleCell`, continuous
  five-gate Beta actions and the training-only global critic. Three CPU seeds at 128 updates moved
  deterministic toy return from 0.7136/0.7263/0.7138 to 0.8462/0.8443/0.7967; all passed the 0.75
  fixed-half-gate baseline. The CLI labels this an algorithm smoke, not a task result.
- The RTX 3050 also completed a two-update CUDA rollout/actor/critic backward smoke. Two updates
  are deliberately insufficient for a learning acceptance result; the repeatable three-seed
  evidence above remains the CPU 128-update run.
- Added `docs/ctde_training.md` with the evidence-based method funnel, baselines, commands and
  expansion gates. MAPPO is the first candidate, not assumed globally optimal; IPPO, no-role
  RMAPPO, MATD3 and legacy discrete-role methods remain comparisons.
- Final regression: `make smoke` passed with 85 tests and two expected external-data skips,
  followed by the default 8-step simulator and eight-candidate architecture smoke. Compileall,
  both new CLI dry-runs, repository 600-line hygiene and `git diff --check` also passed. The
  longest hand-written file remains `board_farm.py` at 437 lines; the staged trainer is 437 lines
  and the RMAPPO core is 337 lines.

## 2026-07-31 Dataset Acquisition And Integrity Repair

- Added a data-driven downloader with dry-run, resumable transfer, pinned SHA256, safe gzip/zip
  extraction, verify-only mode and per-dataset provenance manifests. The default writable root on
  this host is `/home/dodo/projects/datasets`; `AUTOROLE_DATA_ROOT` and `/data/shared/datasets`
  remain supported.
- Automatically downloaded and re-verified:
  - Intel Lab: 34,422,518 B `data.txt.gz`, 150,910,946 B decompressed readings, official mote
    coordinates and average connectivity; total local footprint about 177 MiB.
  - LWSNDR: official single-hop and multi-hop archives plus eight extracted node files; 18,914
    single-hop and 18,760 multi-hop parsed rows over four nodes.
- The first Intel transfer stopped at 32 MiB. Its incomplete file never passed the pinned hash.
  The downloader was changed to a deterministic resumable `.part` and the completed download then
  passed the official source hash. Verify-only was also corrected to perform no extraction writes.
- The full Intel file has 2,313,156 valid parsed rows and 65,536 epochs. Seven observed mote IDs
  are absent from the official 54-node coordinate table (`55`, `56`, `57`, `58`, `6485`, `33117`,
  `65407`). The loader now filters and records these rows instead of assigning fabricated line
  coordinates. LWSNDR likewise keeps `coords=None` and labels its chain as a synthetic assumption.
- Replaced Indoor Fire numeric-column sniffing with an explicit EN54 sensor allowlist, robust
  fire/anomaly label semantics and contiguous experiment-group splits. Numeric
  `experiment_number` can no longer become a model input; split groups are disjoint; coordinates
  and graph remain absent until official geometry is registered. A synthetic four-experiment
  regression test covers these gates.
- Removed the optional scikit-learn dependency from AUROC calculation and added deterministic
  NumPy AUROC/AUPRC. Fixed reconstruction baselines that previously compared unmasked inputs with
  themselves and reported meaningless zero errors. On the 2,048-step Intel smoke, local/graph/
  temporal RMSE became 2.943/2.864/1.428 instead of all zero. Full LWSNDR local-score sanity now
  reports AUROC 0.380 and AUPRC 0.186; these are weak baselines, not model conclusions.
- Real-data closure passed: Intel `(2048, 6, 4)` with 24 edges and LWSNDR `(4690, 4, 2)` with six
  synthetic-chain edges were preprocessed; reconstruction and event task CLIs ran. Twelve focused
  tests passed with one expected manual-Indoor-Fire skip.

## 2026-07-31 Role-Gated Simulation And Backend Selection

- Audited the parallel environment and found that continuous `role_action` previously affected
  only an optional cost callback. Every node still sensed, computed, sent a full-width float32
  message, listened and emitted a task result every step; that invalidated any claim that learned
  gates caused deployed behavior.
- Added a deterministic duty-cycle scheduler for the five documented gates. Sensing now masks the
  next local sample, compute controls cached message/task refresh, communication controls receive,
  message controls send cadence and payload width, and task controls whether the cached local
  result is exposed. Execution state and payload elements are present in per-agent info and the
  hardware-cost callback receives both requested gates and realized activity.
- Extended the in-memory backend with sender/receiver masks and bounded payload elements. Trace
  events distinguish transmit skips and closed receive gates; message tails outside the selected
  int8-width budget are zeroed before mailbox delivery.
- Added a reproducible Python-vs-batched-tensor benchmark with a dry-run path. A post-gating run on
  this host measured Python ring transport at 34,889/3,533/909 step/s for 5/64/256 nodes and the
  minimal RTX 3050 tensor ring kernel at 9.09 million batched env-step/s for batch 1024 x 64 nodes.
  These are transport microbenchmarks, not full learner throughput.
- Experimentally ran the official `ns3==3.44.post0` wheel in an isolated temporary environment: a
  five-node LR-WPAN ring completed 5 sends, 5 receives and 5 ACK confirmations, but cppyy/JIT
  process startup took 5.24 s and peak RSS was about 649 MiB. Official Renode 1.16.1 ran its Zephyr
  nRF52840 two-node BLE assertions in a 4.54 s process at about 329 MiB RSS. Both temporary installs
  were removed after measurement.
- Selected a layered boundary: batched PyTorch for training, a future small event backend for
  detailed acceptance, canonical trace replay for calibration, ns-3 only for fixed 802.15.4
  protocol candidates, Renode for firmware/radio API regression, and five boards plus PPK2 for
  final validation. ns-3 and Renode are not training-loop dependencies.
- Verification: nine focused tests passed; all five Python topologies passed with seeded loss,
  delay, disconnect and recovery; compileall and `git diff --check` passed.

## 2026-07-31 Detailed Event Network Backend

- Added a dependency-light microsecond event backend in responsibility-split files; the longest
  new implementation file is exactly 500 lines. It supports per-node half-duplex airtime queues,
  absolute deadlines, ACK/retry, duplicate suppression, directed two-state burst loss and scheduled
  disconnect/recovery without adding ns-3, SimPy or another runtime dependency.
- Added canonical JSONL trace schema `autorole.network` version 1 with stable run/backend/seed/
  scenario provenance, monotonic event IDs, integer microsecond time, payload hash/size, queue and
  attempt events, link loss-state samples and final outcomes.
- Added `scripts/run_event_network.py` with a non-mutating `--dry-run` and a five-node topology/
  fault smoke. Seed 23 on a three-round ring produced 30/30 delivered packets, seven retries,
  24,704 us cumulative frame airtime and 309 trace records; two independent runs produced the
  same summary and trace SHA-256
  `dafcd049a9395c1dcf020740b97d70e5896f73668fbfcbf2e97e71d3f03e6e3c`.
- A 100-round/1,000-packet stress smoke completed in 0.26 s wall time including `uv`/Python startup
  at 41,096 KiB peak RSS. Its 20 ms deadlines intentionally exposed overload: 492 confirmed,
  76 delivered-unconfirmed and 432 deadline-expired. This is stability evidence, not a calibrated
  network-throughput result.
- Verification:
  - `uv run --frozen pytest -q tests/test_event_network.py` -> 9 passed.
  - `uv run --frozen pytest -q` -> 101 passed, 1 skipped.
  - `uv run --frozen python -m compileall -q src scripts` -> passed.
  - `uv run --frozen python scripts/run_event_network.py --nodes 5 --dry-run` -> passed.
  - `uv run --frozen python scripts/run_event_network.py --nodes 5 --topology ring --rounds 3 --seed 23 --trace-jsonl /tmp/autorole-event-trace.jsonl` -> passed.

## 2026-07-31 Five-Board Closure And PPK2 Enumeration

- Registered the two newly enumerated probes without relying on volatile TTY numbers:
  - node 3: J-Link `001050299869`
  - node 4: J-Link `001050272594`
  The manifest now contains five unique serials mapped to node IDs 0--4, and discovery reports
  `connected_count=5`, `complete=true` with no missing or unconfigured probes.
- Built five identity images with Zephyr 3.7 / SDK 0.16.8. Node 0 linked at 31,576 B Flash and
  nodes 1--4 at 31,592 B; every image used 13,200 B static SRAM and contained 3,831 exported
  parameter bytes.
- Recovered where required, programmed, verified, and reset all five targets through OpenOCD.
  Every programming operation ended in `Verified OK`. The slow identity patterns are node
  0=`12`, node 1=`13`, node 2=`14`, node 3=`23`, and node 4=`24`.
- Ran the repeatable five-board hardware smoke with seed 23. Line, star, ring, mesh, and seeded
  random-connected graphs delivered and acknowledged 32, 32, 40, 92, and 62 packets respectively.
  The 100% loss case delivered zero and recorded 60 intentional drops. The delayed
  disconnect/recovery case recorded one disconnect, one recovery, and 47 acknowledgements. All
  seven scenarios observed STEP/TX from all five nodes and the aggregate result passed with no
  failed scenario. Raw JSONL is retained as ignored evidence at
  `artifacts/hardware/20260731/smoke-5.jsonl`.
- Identified the separately attached PPK2 as Nordic USB `1915:c00a`, serial `D9BCD57B39C3`, with
  primary/secondary VCOM endpoints. A read-only metadata request succeeded on the primary port;
  no DUT lead is attached, DUT output was not enabled, measurement was not started, and the green
  breathing LED is not treated as current-measurement evidence.
- Added a 134-line hardware module and 104-line CLI for stable PPK2 discovery, bounded read-only
  metadata access, manifest selection and hardware-free dry-run. The CLI exposes no source-output,
  voltage, mode, or acquisition mutation. On the real device it returned the complete calibration
  block, `VDD=3300`, `HW=33591`, `mode=2`, and `Calibrated=0`; that last flag requires an official-app
  compatibility/golden check before automated current values are accepted.
- Documented the Source/Ampere wiring gate, target-only USB boundary, eight digital interval lines,
  raw 32-bit sample/counter contract, GPL separation from the optional IRNAS implementation, and
  fail-closed trace acceptance rules in `docs/ppk2.md`.
- Verified the five-node manifest guard and related board-farm tests: `7 passed`.

## 2026-07-30 Post-Swap Board Fault Isolation

- After the user exchanged only the two non-enumerating boards with two known-good boards, five
  polls still found exactly the original J-Link serials, with no unconfigured probe:
  - node 0 / `001050215937`: direct USB path `1-1` (unchanged)
  - node 1 / `001050234240`: direct USB path `1-3` (previously hub path `1-6.1`)
  - node 2 / `001050247589`: hub USB path `1-6.2` (previously hub path `1-6.3`)
- The hub reports only downstream port 2 as configured. Ports 1 and 3 are `not attached`, both with
  zero over-current events; recent kernel logs show no descriptor failure or enumeration loop.
  Because known-good boards enumerate on the exchanged paths while the two missing boards remain
  absent on previously validated paths, the fault follows those boards' J-Link/interface USB path,
  not the exchanged cables or hub ports. This does not yet prove that either target nRF52840 is bad.
- The first identification build attempt failed before touching hardware because `ZEPHYR_BASE` was
  not exported in the new shell. With the pinned Zephyr 3.7 / SDK 0.16.8 environment restored,
  node 0/1/2 built at 31,576/31,592/31,592 B Flash and 13,200 B static SRAM.
- Programmed a 200 ms-on / 1,000 ms-period identity image: node 0=`12`, node 1=`13`, node 2=`14`.
  Node 0 programmed directly; nodes 1/2 had APPROTECT engaged and passed `nrf52_recover`, program,
  verify and reset. All three OpenOCD runs ended in `Verified OK`.
- A five-second post-flash line relay observed STEP/TX from nodes 0, 1 and 2, with 14/14 scheduled
  deliveries acknowledged and live stack telemetry. The two absent probes cannot be targeted or
  assigned identity images until their board-side USB interface enumerates.
- Final direct-port retry at 09:46 local time: both missing boards were moved from the hub to
  computer USB ports. Five more polls and a complete USB-device listing remained unchanged at the
  same three serials. The kernel recorded no attach, descriptor failure, enumeration retry, or new
  USB identity, and all unused root-hub ports remained `not attached`. There is no software-visible
  probe on which to run recover or flash. After confirming the cable is in the same board-side
  J-Link/interface-MCU connector used on a working board and doing a full power cycle, replacement
  is the justified next action if enumeration remains absent.

## 2026-07-30 Repository Hygiene And Code-Length Audit

- Audited every tracked hand-written Python, C/C++, shell, PowerShell, CMake, Make and Docker file.
  The maximum is 437 lines (`board_farm.py`), followed by 394 lines (`main.cpp`); none requires
  refactoring under the 500-line target / 600-line ceiling.
- Added an automated 600-line repository hygiene test and recorded the rule in `AGENTS.md`.
- Removed transient backup bundles, `/tmp/autorole*` build/training/log outputs, local Python and
  pytest caches, superseded unreferenced hardware logs, generated paper PDF/BibTeX output, four
  redundant early planning documents, and unreachable rewrite objects. The locked `.venv`,
  referenced raw hardware evidence, generated firmware headers, paper figure inputs, and the
  deliberate ESP32 archive tag remain intentional.
- Verification: the new repository-hygiene test passed; `make smoke` passed with 59 tests and
  4 expected fixture/platform skips, followed by the simulator and eight-candidate architecture
  smoke. `git diff --check` also passed.

## 2026-07-30 @yuanhao-bai Post-Merge Quality Audit

- Re-reviewed all five source commits by behavior rather than conflict status. The two telemetry
  prototypes remain superseded by structured `AR1 BOOT/STEP/TX/RX/MEM`; the blocking `main.cpp`
  rewrite remains historical-only because it deletes the sensor, inference, radio and scheduler
  threads. Only the independent profiler and fixed-role low-power support are active.
- Ran `uv run pytest -q tests/test_power_profile_firmware.py tests/test_firmware_static.py
  tests/test_board_farm.py tests/test_int8_golden.py`: 20 passed.
- Built the normal four-thread runtime, cycling power profiler, and all five fixed-role low-power
  variants with pinned Zephyr 3.7 / SDK 0.16.8. All linked successfully. The normal runtime uses
  31,528 B Flash / 13,200 B static SRAM; profiler images span 11,642--23,272 B Flash and
  7,360--7,552 B static SRAM. All active fixed roles retain 3,831 exported parameter bytes; the
  sleep-only link intentionally eliminates unused model weights.
- The build audit does not replace real-board fixed-role execution or instrumented current
  measurement. Those remain required before accepting the profiler's energy results.
- The verified GitHub login is @yuanhao-bai. Contributor references and commit/merge messages use
  that exact mention; the original Git author metadata remains unchanged.

## 2026-07-30 Git Attribution And @yuanhao-bai Branch Convergence

- Found the attribution defect in repository-local `.git/config`: it set every new commit to
  `AutoRole Codex <autorole-codex@local>`. No tracked source or project configuration required
  that identity. The repository now uses the previously verified human identity
  `hungryDodo <gr_yao@126.com>` and rejects implicit fallback identities with
  `user.useConfigOnly=true`.
- Created and verified external recovery bundles before every history operation. The audit found
  19 recent nRF52840 commits misattributed to `AutoRole Codex` and 14 foundational commits
  attributed to the non-human `AutoRole Handoff`. All 33 active mainline commits were rewritten
  to verified humans: AutoRole iteration commits now use hungryDodo as author and committer;
  @yuanhao-bai's integrated changes retain their original author metadata and record hungryDodo as
  integrator/committer. Tree-object equality checks confirmed that metadata rewrites
  did not change the validated files.
- Merged the complete `origin/yuanhao/large-model-power-profile` ancestry into `main` after the
  functional audit. This includes its `yuanhao-telemetry-test` ancestor and all five original
  @yuanhao-bai commits. The merge keeps the current validated runtime tree: structured AR1 telemetry
  supersedes the two prototypes, the independent profiler/fixed-role support remains active,
  and the blocking `main.cpp` experiment is retained only as historical ancestry.
- Verified both source branch tips are ancestors of `main`, replaced the incorrectly attributed
  remote history using an exact-SHA `--force-with-lease`, and deleted both redundant @yuanhao-bai source
  refs. `git ls-remote --heads origin` now reports only `main`; the pre-existing
  `esp32-archive-20260707` archive remains a deliberate tag, not a branch or temporary backup.
- The pre-repair full tracked-text blame contained 7,024 `AutoRole Handoff` lines in addition to
  hungryDodo and @yuanhao-bai. The final audit contains only hungryDodo and @yuanhao-bai. No current tracked
  line, active first-parent nRF52840 commit, or reachable commit identity uses `Codex`.
- Regression before publishing the rewritten history: `make smoke` passed with 58 tests, 4
  expected fixture/platform skips, Python compileall, the 8-step simulator and the 8-candidate
  architecture smoke; `git diff --check` also passed.

## 2026-07-30 Physical Board Identity And USB Fault Isolation

- Resolved the three enumerated probes to physical topology, not volatile TTY order:
  - node 0 / `001050215937` / `/dev/ttyACM0`: direct computer port `1-1`
  - node 1 / `001050234240` / `/dev/ttyACM2`: hub `1-6`, downstream port 1
  - node 2 / `001050247589` / `/dev/ttyACM4`: hub `1-6`, downstream port 3
- After moving one lit board to the computer, five repeated USB polls still exposed only three
  SEGGER J-Link devices. Sysfs remained node 0 at direct path `1-1`, and nodes 1/2 at hub paths
  `1-6.1`/`1-6.3`; there was no second direct USB device. The moved board is therefore powered
  but not USB-data-enumerated, which narrows recovery to its debug USB connector, cable, board
  power/J-Link state or host port—not board-farm naming.
- Replaced ambiguous steady identity LEDs with a 200 ms pulse once per 1,000 ms. Unique codes are
  node 0=`12`, node 1=`13`, node 2=`14`, node 3=`23`, node 4=`24`. Rebuilt all three visible
  images at 31,576–31,592 B Flash / 13,200 B static SRAM and OpenOCD reported `Verified OK` for each.
- A synchronized J-Link reset plus serial relay captured matching `AR1 BOOT` identity tuples for
  node 0/1/2 and then successful line traffic from all three nodes. This serial/probe/LED chain,
  rather than the mere presence of a light, is the identity proof. Nodes 3/4 cannot be flashed
  until a fourth/fifth probe serial enumerates.
- Removed completed local backup/integration branches at the user's request. Only local `main`
  remains; no new tag was created. The older `esp32-archive-20260707` tag remains the deliberate
  obsolete-platform archive.

## 2026-07-30 QAT, CMSIS-NN, And Bounded Scratch Iteration

- Added firmware-exact Q7 fake quantization with straight-through gradients, firmware mailbox
  metadata, saturating residual/message behavior, and hard one-hot role conditioning. A trained
  QAT export now runs a three-step fake-quant versus integer-reference parity gate automatically.
- Added explicit `fp32` / `amp_fp16` training policies. CPU falls back to FP32; the RTX 3050 ran a
  real CUDA AMP+QAT forward/backward optimizer smoke.
- Installed the Zephyr 3.7-pinned CMSIS-NN module and added an optional s8-to-s32 matrix backend.
  AutoRole retains its existing Q7 bias, half-away rounding, activation, and saturation contract.
- Real width-128 comparison on node 0:
  - scalar: 873–874 cycles, 26.64 ms, 229,560 B Flash, 14,352 B static SRAM
  - full-scratch CMSIS: 365–366 cycles, 11.15 ms, 232,024 B Flash, 15,376 B static SRAM
  - 16-row CMSIS tile with safe 2,560 B stack: 395–397 cycles, 12.09 ms, 232,068 B Flash,
    14,928 B static SRAM, 64 B int32 scratch, 664 B runtime stack free
- Scalar/full/tiled reset traces were bit-exact for recurrent state, role latent/action, task and
  payload after cycle fields were removed. The tiled build passed real three-board line traffic
  with 19/19 scheduled deliveries acknowledged, then node 0 was restored to its identity image.
- Deleted stale hard-coded `flash_all.sh` and unimplemented `ota_update.sh`; `board_farm.py` is the
  single discovery/build/flash/relay/smoke entry point and now prints a compact build summary.
- Architecture search can now bound approximate parameters, MACs, and peak live int8 buffers.
  Targeted registry/board/firmware/capacity tests: 21 passed; QAT/export/golden targeted tests:
  16 passed. Detailed interpretation is in
  `docs/planning/model_quant_memory_research_20260730.md`.
- Final regression: `make smoke` completed with 56 passed, 4 expected fixture/platform skips, Python
  compileall, the 8-step simulator, and an 8-candidate registry smoke. A fresh QAT training/export
  smoke produced both trained/QAT provenance macros and passed its automatic integer parity gate.
- Rebuilt the final identity firmware for nodes 0--2 from the current tree (31,348--31,364 B
  Flash, 13,200 B static SRAM), flashed all three with `Verified OK`, and ran a final five-second
  line relay with all STEP/TX nodes and 14/14 scheduled deliveries acknowledged.

## 2026-07-30 Multi-Axis, Kernel, And Accuracy-Recovery Follow-Up

- Added repeatable explicit shapes and deterministic multi-axis generation to
  `search_capacity.py`; hidden, sensor-embed, message-embed and message dimensions no longer have
  to grow together. Exact analytical parameter counts are checked against the PyTorch model.
- Linked eight direct-DSP Zephyr shapes near 1.019 M parameters, then isolated the strict
  weight-storage edge with the smaller scalar kernel. `h384,se256,me96,m9` contains 1,021,021
  parameter/bias bytes and consumes 1,048,492 B Flash (99.992%, 84 B free) plus 17,168 B static
  SRAM. Adjacent `m=10` fails by 404 B. The passing image was verified on
  node 0 and ran mostly at 144.9–146.4 ms with 1,472 / 4,608 B inference stack free. One boot was
  observed near debugger reset; the following roughly 92 seconds ran without another reset.
- Added an optional zero-scratch direct Cortex-M4 `SMLAD` kernel. It is bit-exact with scalar and
  tiled CMSIS, improves width-128 latency from 26.64 ms to 22.46 ms, but misses the 20 ms screen.
- Swept real CMSIS output tiles 4/16/64/256 at width 128: 17.78/13.47/12.41/12.17 ms with
  16/64/256/1,024 B accumulator scratch. Selected 64 as the default: 75% less scratch than full
  output for 1.9% latency overhead.
- Added `compare_quantization.py` for matched float → PTQ-Q7 → QAT-Q7 → exported integer
  evaluation. Seeded synthetic 70+100 epoch evidence measured accuracies
  0.969828/0.935345/0.969828/0.969828 respectively: QAT recovered the observed accuracy gap,
  recovered 33.4% of the loss gap, and matched exported integer logits at 0 LSB. This is a smoke
  result; real-dataset repeated-seed validation remains required.
- Inspected the pinned CMSIS-NN DSP source and the official TinyEngine implementation. Small
  output tiles repeat packing/call setup; graph-level lifetime allocation, in-place depthwise,
  fusion and patch inference are useful future mechanisms. The current vector MLP reads const
  weights from memory-mapped Flash while bounded tile/layer working sets keep peak SRAM available
  for Zephyr, stacks, mailboxes and radio buffers. Explicit Flash-to-RAM weight staging remains a
  separate measured latency/energy experiment.
- Fresh @yuanhao-bai audit: the two power commits are patch-equivalent on `main`; two telemetry ideas
  were superseded by structured AR1 telemetry; the blocking `main.cpp` experiment remains inactive.
  The complete @yuanhao-bai source ancestry is now merged into `main`, allowing the two redundant remote
  source branches to be removed after the final regression.
- Targeted identity/capacity/quantization/static tests: 19 passed. Final `make smoke` completed
  with 58 passed, 4 expected fixture/platform skips, compileall, the 8-step simulator and the
  8-candidate architecture smoke.
- Final synchronized reset captured `cmsis_tile=64` identity BOOT records `0/12`, `1/13`, `2/14`.
  The final line relay saw STEP/TX on all three nodes and 27/27 scheduled deliveries acknowledged.
  Raw ignored evidence is `artifacts/hardware/20260730/final-identity-line-v2.jsonl`.

## 2026-07-30 First Compile-And-Run Capacity Boundary

- Made every firmware tensor dimension, generated-weight directory and inference-stack
  reservation explicit CMake inputs, so capacity candidates do not rewrite the tracked model.
- Added `scripts/hardware/search_capacity.py` with deterministic Q7 export, dry-run commands,
  incremental JSON reports and real Zephyr ELF/section/stack analysis.
- Coarse searched width 16--304, then resolved the adjacent boundary:
  - width 289: 1,015,023 exported parameter/bias bytes; linked at 1,042,320 B Flash
    (99.403%) and 17,552 B static SRAM (6.696%).
  - width 290: 1,022,015 parameter/bias bytes; link failed because `rodata` overflowed Flash
    by 720 B.
- Programmed width 289 to real node 0 with OpenOCD verify and ran it in a three-board ring.
  A captured 20-second interval produced 40 STEP reports, 36 RX acknowledgements and four
  stable stack reports. Mean inference was 5,181.675 cycles / 158.13 ms; inference-stack
  high-water was 3,504 of 5,120 B. No fault/reset was observed.
- Restored node 0 to the verified width-16 board-farm image after the boundary experiment.
  A final six-second three-node line check then observed STEP/TX on every node and 21/21
  scheduled deliveries acknowledged.
- Detailed table, acceptance limits and commands are in
  `docs/planning/capacity_20260730.md`; raw ignored runtime evidence is
  `artifacts/hardware/20260730/capacity-w289-runtime.jsonl`.
- Targeted capacity/firmware tests: 10 passed. Final `make smoke`: 45 passed, 4 dataset-fixture
  skips, then simulation and eight-candidate architecture smoke passed; compileall, shell
  syntax, capacity dry-run and `git diff --check` also passed.

## 2026-07-30 Real nRF52840 Build, Flash, And Relay Closure

- Locked the Zephyr build Python dependencies into `uv.lock`; `uv sync --frozen` now provides
  west 1.5.0, CMake 4.4.0, Ninja 1.13.0, pyserial and Zephyr's base Python tools.
- Installed upstream Zephyr v3.7.0, only `cmsis` and `hal_nordic`, Zephyr SDK 0.16.8 ARM/host
  tools, and xPack OpenOCD 0.12.0-7 under `~/.cache/autorole`. Added
  `scripts/setup_zephyr.sh` to reproduce that setup.
- Added stable probe-serial inventory, J-Link MSD discovery, per-node builds, selective flash,
  machine-readable ELF/stack reports, JSONL logs and programmable relay tools.
- Real inventory result: 3/5 boards enumerate, with stable mappings:
  - node 0: `001050215937`, `/dev/ttyACM0`
  - node 1: `001050234240`, `/dev/ttyACM2`
  - node 2: `001050247589`, `/dev/ttyACM4`
  The current user lacks `dialout`, so the privileged hardware wrapper was used for serial;
  two additional boards never enumerated and therefore could not be assigned IDs 3/4.
- J-Link mass-storage programming was tested and rejected by the probe itself with
  `FAIL.TXT: current SWD interface does not support MSD drag and drop`. OpenOCD over the same
  J-Link probes recovered protected targets, programmed all three and reported `Verified OK`.
- Replaced polled UART RX with a bounded interrupt-to-message-queue path. A real inbound frame
  produced `AR1 RX_OK` and a subsequent inference observed `neighbors=1`.
- GDB diagnosed a real UsageFault after RX: newlib `sscanf` in the 1 KiB radio thread overflowed
  into the adjacent scheduler stack. Replacing `sscanf/strtol` with bounded decimal parsing and
  moving memory telemetry to the 4 KiB main stack fixed the fault. A 15-second post-RX run then
  showed repeated inference, mailbox TTL expiry and three memory reports.
- Final telemetry build evidence for node 0:
  - Flash: 31,096 B / 1 MiB (2.966%)
  - static RAM: 13,200 B / 256 KiB (5.035%)
  - exported int8 parameter/bias bytes: 3,831
  - compiler frames: radio 304 B, `autorole_step` 272 B, inference 144 B
  - runtime minimum free stacks observed: sensor 808 B, inference 528 B, radio 432 B,
    scheduler 912 B, main 3,696 B
  - inference: 17 cycles without neighbors and 20--24 cycles with one/two neighbors at
    32,768 cycles/s (approximately 0.52 ms and 0.61--0.73 ms)
- Ran the real three-board one-command smoke for five graph families plus faults. Final summary
  was `passed: true` with every scenario seeing all three STEP/TX nodes:
  - line: 14 deliveries / 14 RX acknowledgements
  - star: 17 / 17
  - ring: 22 / 22
  - mesh: 26 / 26
  - seeded random-connected: 26 / 26
  - 100% loss: 26 deterministic drops, zero deliveries
  - 100 ms delay + node 2 disconnect/recovery: one disconnect, one recovery, 16/16 deliveries
    acknowledged
  Raw evidence is `artifacts/hardware/20260730/smoke-3.jsonl` (ignored by git).
- Verification commands included:
  - real `west ... build -b nrf52840dk/nrf52840` for nodes 0--2
  - `board_farm.py flash --method openocd` with per-probe verify
  - `board_farm.py smoke --nodes 3 --duration 5 --fault-duration 5 --delay-ms 100`
  - `uv run python scripts/hardware/report_firmware.py /tmp/autorole_board_farm/node_0`
  - targeted tests: 11 passed
  - full suite after this group: 42 passed, 4 skipped

## 2026-07-30 Architecture Registry And First Search

- Added a configurable block registry for linear/MLP, Conv1D, depthwise Conv1D, recurrent
  state update, masked aggregation, multi-head and compatible residual blocks.
- Added architecture execution metadata for layerwise scheduling, buffer reuse and
  communication rounds.
- Expanded coarse search dimensions to block, width, depth, message dimension, heads and
  rounds, with deterministic grid/random/largest-first selection.
- Registry/search tests passed: 3 tests.
- Ran a 12-trial seeded random smoke (`seed=31`, `max_params=50000`); all five trunk families
  appeared and selected estimated parameter counts ranged from 744 to 14,848. These are not
  deployment or performance conclusions.

## 2026-07-30 CTDE And Parallel Environment

- Added composable shared `DecentralizedActor`, training-only `CentralizedCritic`, and
  `CentralizedTeacher` bundle; actor signatures contain no global state.
- Added a dependency-light PettingZoo-style parallel environment with local observations,
  data factory, separate physical/communication topologies, network backend, trace sink and
  hardware cost interfaces.
- Added deterministic line, star, ring, mesh and seeded random-connected topology builders.
- Added in-memory message delay/loss/disconnect/recovery and trace behavior plus a runnable
  `scripts/run_parallel_env.py` smoke CLI.
- Targeted topology/network/environment/CTDE tests passed: 6 tests. Final CLI verification
  `uv run python scripts/run_parallel_env.py --topology all --nodes 5 --steps 4 --seed 23`
  reported every line/star/ring/mesh/random-connected graph connected and emitted deterministic
  enqueue/deliver/random-loss/disconnect/recovery trace counts.

## 2026-07-30 Continuous Role Interface

- Added interchangeable `ContinuousRoleDecoder` and `LegacyDiscreteRoleDecoder` interfaces.
- Added a five-dimensional dynamic role latent and continuous sensing/communication/compute/
  message/task gates while retaining named roles as the legacy baseline.
- Added `configs/continuous_role_smoke.yaml`; the cell keeps its existing return signature and
  exposes decoded action through `decode_role()`.
- Firmware now persists role latent/action, schedules from continuous action, and emits
  versioned `AR1 BOOT`/`AR1 STEP` telemetry with legacy label, latent, action and task summary.
- Extended Python/C++ golden parity to compare role latent and all five q8 action gates.
- Targeted verification: 8 continuous-role/export/golden tests passed, host C++ syntax passed,
  and `git diff --check` passed.

## 2026-07-30 Integer Contract And Golden Parity

- Replaced the mismatched per-tensor-export/Q7-kernel path with the explicit
  `legacy_q7_v1` contract: fixed scale `1/128`, Q0.7 bias, 32-bit accumulation, seven-bit
  requantization, half-away-from-zero rounding, ReLU where declared, and int8 saturation.
- Export now fails on a missing checkpoint or incompatible state dictionary, is deterministic
  without a checkpoint, and records whether the artifact contains trained checkpoint weights.
- Marked activation calibration scales as diagnostic-only for the current contract instead of
  implying that firmware consumes them.
- Added `IntegerAutoRoleReference` and a C++ golden harness comparing three recurrent steps,
  mailbox metadata, hidden state, legacy role, outgoing message, and every task logit.
- Removed hard-coded two-element task buffers from the core state, normal runtime result, and
  power profiler; buffers now use `AUTOROLE_TASK_DIM`.
- Verification: `uv run pytest -q tests/test_export.py tests/test_int8_golden.py
  tests/test_firmware_static.py` passed with 12 tests; host C++ syntax checks also passed.

## 2026-07-30 @yuanhao-bai Functional Integration

- Audited all five commits in @yuanhao-bai's two remote branches; classification is recorded in
  `docs/planning/yuanhao-bai_integration_20260730.md`.
- Integrated the independent role power profiler from `fd7bada`, then ran 11
  related firmware tests plus non-Zephyr C++ syntax checks successfully.
- Integrated fixed-role/low-power profiling support from `c426411`, then repeated
  the same 11-test/static-C++ gate successfully.
- Kept the normal four-thread firmware runtime and explicitly rejected `58b0767`, which
  replaced it with a blocking discrete-role power-test loop.
- Adapted the retained profiling tools to the Zephyr 3.7 slash-qualified board name and a
  dedicated build directory; added a static test for fixed-role UART-off builds.

## 2026-07-30 Main-Branch Iteration Baseline

- Read the required startup/planning files in repository order; both requested local skills
  remain absent and were recorded under `Skill Failures`.
- Refreshed remote refs and used temporary local safety/integration branches from `e30adac` during
  the first functional audit. They were deleted after verification and were never deliverables.
- Installed `uv 0.12.0`, pinned Python 3.12 via `.python-version`, added the pytest dev group,
  generated `uv.lock`, and synced a project-local `.venv` with Python 3.12.13.
- CUDA validation in the locked environment succeeded:
  - PyTorch `2.13.0+cu130`, CUDA runtime 13.0.
  - `torch.cuda.is_available() == True` on `NVIDIA GeForce RTX 3050 OEM`.
  - A CUDA tensor sum-of-squares smoke returned `140.0`.
- Baseline commands and results:
  - `uv run python -m compileall -q src scripts`: passed.
  - `uv run pytest -q`: `21 passed, 4 skipped`; external dataset fixture tests were skipped.
  - `uv run python scripts/run_sim.py --config configs/default.yaml --steps 8 --monitor none`:
    passed.
  - `uv run python scripts/search_arch.py --config configs/default.yaml --max-trials 8`:
    passed.
  - All three staged trainers with one epoch under `/tmp/autorole_20260730`: passed.
  - Checkpoint-aware int8 export and two-step activation calibration: passed.
  - Non-Zephyr C++ syntax checks, firmware shell syntax checks, and `git diff --check`: passed.
- Hardware/toolchain discovery:
  - Three J-Link probes are enumerated, serials `001050215937`, `001050234240`, and
    `001050247589`; the expected fourth and fifth probes are not visible to USB.
  - Six CDC ACM interfaces are present (two per visible probe), but user `dodo` is not in
    `dialout`, so direct serial opens fail with `Permission denied`.
  - `west`, CMake, Ninja, nrfjprog, J-Link tools, Zephyr sources, and Zephyr SDK are not yet
    installed or discoverable on this host; full Zephyr build was therefore not part of the
    unmodified baseline.

## 2026-07-07

- Archived the previous ESP32-era repository state in git tag `esp32-archive-20260707`; this
  deliberate tag remains outside the active nRF52840 tree.
- Replaced the active tree with the contents of `autorole-tiny.zip`.
- Restored Docker, compose, git-ignore, and development environment files.
- Aligned Docker with a PyTorch CUDA development image and host-network compose defaults.
- Began server-side validation of the nRF52840 AutoRole-Tiny codebase.
- Installed Python requirements and editable package in the current server environment.
- Verified config loading and overrides for the default, nRF52840 release, and experiment configs.
- Verified CLI help paths for simulation, search, training, export, and dataset preparation scripts.
- Verified Python imports for package modules.
- Ran `python -m compileall src scripts` and `pytest -q`; tests passed before the export fix.
- Ran simulation and architecture-search smoke checks successfully.
- Found int8 export failed when exporting a checkpoint trained with a different model shape than
  the CLI config.
- Fixed export to prefer the saved checkpoint config when present.
- Added a regression test covering checkpoint-shape export.
- Re-ran Python validation:
  - `python -m pip check`
  - config load and override smoke for default, nRF52840 release, and experiment configs
  - import smoke for package modules
  - CLI `--help` smoke for all scripts
  - `python -m compileall -q src scripts`
  - `pytest -q`
- Ran simulation smoke:
  - default config with `--steps 8 --monitor none`
  - small 4-node ASCII monitor run
- Ran architecture-search smoke with `--max-trials 8 --max-params 30000`.
- Ran small-model staged training smoke under `/tmp/autorole_tiny_verify` and exported an int8
  header. Verified the exported header used checkpoint dimensions `hidden_dim=8` and
  `message_dim=4`.
- Ran default-model staged training smoke under `/tmp/autorole_tiny_default_verify` and exported
  an int8 header. Verified `hidden_dim=16` and `message_dim=8`.
- Improved missing-dataset CLI behavior for Intel Lab and LWSNDR preparation scripts:
  missing raw data now exits with code 2 and a clean `error: ...` message instead of a traceback.
- Added regression tests for clean missing-dataset errors.
- Ran firmware static checks:
  - non-Zephyr C++ sources pass `g++ -std=c++17 -fsyntax-only`
  - firmware shell scripts pass `bash -n`
  - generated header macros match the default model dimensions
- Fixed nRF52840 batch-flash configuration so `AUTOROLE_NODE_ID`, `AUTOROLE_DEBUG_LEDS`, and
  `AUTOROLE_TELEMETRY` are CMake cache variables wired into compile definitions.
- Added firmware static tests covering the CMake node-ID path and batch flash script.
- Ran Docker static checks:
  - `docker-compose.example.yml` parses as YAML
  - compose keeps restart policy, host network, host IPC, GPU request, and build network
  - Dockerfile keeps the PyTorch CUDA base image and required network/debug/nRF tools
- `make check` passes with 11 tests.
- Host limitations found:
  - At that point, `west` was not installed, so full Zephyr firmware build was not run.
    This was resolved in the firmware toolchain follow-up below.
  - Docker image rebuild was not run because validation was happening inside the already
    built project container.
  - Forced local paper rebuild was not run; paper compilation is intended for Overleaf.
- Final combined verification passed:
  - `python -m pip check`
  - `python -m compileall -q src scripts`
  - `pytest -q` with 11 tests passing
  - missing-data CLI checks for Intel Lab and LWSNDR
  - firmware non-Zephyr C++ syntax check
  - firmware shell-script syntax check
  - Dockerfile and compose static checks
  - final small-model stage3 training and int8 export smoke
- Pushed validation fixes to `origin/main` in commit `371e39b`.

## 2026-07-07 Firmware Toolchain Follow-Up

- Confirmed the work is running inside the project Docker container as user `appuser`.
- Could not use `sudo apt install` from the current shell because sudo requires a password.
- Installed Zephyr build tooling under the container user's home directory:
  - `python -m pip install --user --upgrade west`
  - `west init -m https://github.com/zephyrproject-rtos/zephyr --mr v3.7.0 ~/zephyrproject-3.7`
  - `cd ~/zephyrproject-3.7 && west update`
  - `west zephyr-export`
  - `python -m pip install --user -r ~/zephyrproject-3.7/zephyr/scripts/requirements.txt`
- Downloaded Zephyr SDK 0.16.8 from
  `https://github.com/zephyrproject-rtos/sdk-ng/releases/download/v0.16.8/zephyr-sdk-0.16.8_linux-x86_64.tar.xz`
  and verified it with the release `sha256.sum`.
- Registered the SDK CMake package with `~/zephyr-sdk-0.16.8/setup.sh -c`.
- Found `~/zephyr-sdk-0.16.8/setup.sh -h` fails in the already-running container because
  the Linux `file` utility is missing; the Dockerfile already installs `file`, and the build
  succeeds by putting the SDK sysroot tools on `PATH`.
- Fixed Zephyr 3.7 firmware configuration:
  - replaced deprecated/undefined `CONFIG_CPLUSPLUS=y` with `CONFIG_CPP=y`
  - changed nRF52840 DK board references to `nrf52840dk/nrf52840`
  - removed an unused helper from `int8_nn.cpp` that produced a firmware build warning
- Added firmware static regression tests for the Zephyr 3.7 C++ Kconfig symbol, board name,
  and documented SDK version.
- Verified:
  - `python -m compileall -q src scripts`
  - `pytest -q` with 13 tests passing
  - firmware non-Zephyr C++ syntax check with `g++ -std=c++17 -fsyntax-only`
  - firmware shell-script syntax check with `bash -n`
  - `git diff --check`
  - full Zephyr build for `nrf52840dk/nrf52840`
- Zephyr build result:
  - Zephyr 3.7.0
  - Zephyr SDK 0.16.8
  - `FLASH: 21288 B / 1 MB`
  - `RAM: 8896 B / 256 KB`

## 2026-07-07 Manual Install Follow-Up

- Rechecked the container after manual installation by the user.
- Confirmed `file` is now available at `/usr/bin/file`.
- Re-ran Zephyr SDK host-tools setup:
  - `cd ~/zephyr-sdk-0.16.8 && ./setup.sh -h`
  - Result: `All done.`
- Rebuilt firmware with the standard SDK host-tools path and no sysroot `PATH` workaround:
  - `west -z "$ZEPHYR_BASE" build -p always -b nrf52840dk/nrf52840 firmware/nrf52840 --build-dir /tmp/autorole_nrf52840_build -- -DAUTOROLE_NODE_ID=1 -DAUTOROLE_DEBUG_LEDS=0 -DAUTOROLE_TELEMETRY=0`
- Verified Zephyr output artifacts:
  - `zephyr.elf`: ARM EABI executable with debug info
  - `zephyr.hex`: Intel HEX text artifact
  - `zephyr.bin`: 21 KB binary image
- Re-ran project checks:
  - `python -m pip check`
  - `python -m compileall -q src scripts`
  - `pytest -q` with 13 tests passing
  - `make check` with 13 tests passing
- Clarified validation scope:
  - Docker image rebuilds are not required while working inside this already-built project
    container; the Dockerfile is retained for future reproducibility.
  - Local `pdflatex`/`bibtex` are not required; paper sources will be uploaded to Overleaf
    for final compilation.
- `sudo apt install` still cannot be used by `appuser` non-interactively because sudo
  requires a password.

## 2026-07-07 Zephyr Runtime Split

- Confirmed the firmware runtime is a Zephyr RTOS application, not bare-metal and not
  TensorFlow Lite Micro.
- Split the nRF52840 firmware entry point into Zephyr-owned responsibilities:
  - `sensor_thread`: produces replay/live sensor frames according to the current role
    sampling period
  - `inference_thread`: consumes sensor frames, ticks the mailbox, runs `autorole_step`,
    updates debug role state, and publishes inference results
  - `radio_thread`: owns outgoing message cadence and the future BLE, ESB, or 802.15.4
    transport callback point
  - `scheduler_thread`: publishes `RoleBehavior` from the latest inferred role
- Added Zephyr message queues for sensor frames and radio-bound inference results.
- Documented inference/export status:
  - training uses PyTorch
  - export uses `scripts/export_int8.py`
  - firmware currently uses hand-written int8 kernel scaffolding, not TFLM
  - current quantization is symmetric per-tensor max-abs weight quantization
  - activation calibration is not implemented yet and is required before hardware accuracy
    claims
- Verified:
  - `pytest -q` with 14 tests passing
  - firmware non-Zephyr C++ syntax check with `g++ -std=c++17 -fsyntax-only`
  - `git diff --check`
  - full Zephyr build for `nrf52840dk/nrf52840`
- Threaded firmware build result:
  - `FLASH: 23696 B / 1 MB`
  - `RAM: 13932 B / 256 KB`

## 2026-07-07 Calibration And Firmware Int8 Forward

- Clarified that the RTOS is Zephyr RTOS, not RT-Thread.
- Added activation calibration tooling:
  - `src/autorole/export/calibration.py`
  - `scripts/calibrate_int8.py`
  - generated default header `firmware/nrf52840/generated/activation_scales_autorole.h`
- The calibration script loads an optional PyTorch checkpoint, runs representative synthetic
  sensor/mailbox sequences through `AutoRoleCell`, records activation maxima, and emits C
  scale macros plus optional JSON.
- Updated the int8 export header path to emit firmware dimension macros for task, meta,
  sensor-embedding, and message-embedding dimensions.
- Replaced the firmware `autorole_step()` placeholder evidence logic with a first hand-written
  int8/Q7 local-cell forward:
  - sensor encoder
  - message encoder
  - mean/max mailbox aggregation
  - state update
  - role head
  - message head
  - task head
- Documented the dynamic-loading boundary for nRF52840: use Flash-resident static weight
  blocks, role/task head selection, and layer-by-layer scratch buffers rather than
  Linux-style runtime library loading.
- Added regression tests for calibration header generation, required export macros, and
  firmware use of exported weight arrays.
- Verified:
  - `pytest -q` with 17 tests passing
  - `python scripts/calibrate_int8.py --config configs/default.yaml --steps 2 --out /tmp/autorole_activation_scales.h --json-out /tmp/autorole_activation_scales.json`
  - firmware non-Zephyr C++ syntax check with `g++ -std=c++17 -fsyntax-only`
  - `git diff --check`
  - full Zephyr build for `nrf52840dk/nrf52840`
- Q7 forward firmware build result:
  - `FLASH: 28216 B / 1 MB`
  - `RAM: 13932 B / 256 KB`
- Remaining accuracy work: use emitted activation scales for calibrated requantization and
  add layer-by-layer Python/C++ fixed-point parity tests.

## 2026-07-07 Real Dataset Pipeline

- Inspected the mounted real datasets. The requested `/data/shared/datasets` path is not
  present in this container; the available dataset root is `/home/appuser/projects/datasets`.
  New data-root resolution keeps the requested CLI path working by falling back with a
  warning when the shared path is absent.
- Detected Intel Lab files:
  - `/home/appuser/projects/datasets/intel_lab_data/data.txt`
  - `/home/appuser/projects/datasets/intel_lab_data/mote_locs.txt`
  - `/home/appuser/projects/datasets/intel_lab_data/connectivity.txt`
- Detected LWSNDR labelled files:
  - four `MultiHopLebelledReadings/*.txt` files
  - four `SingleHopLabelledReadings/*.txt` files
- Detected Indoor Fire CSV files:
  - `Indoor Fire Dataset with Distributed Multi-Sensor Nodes.csv`
  - `indoor_fire_detection_multisensornodes_dataset.csv`
- Added the unified `SensorGraphData` processed representation with masks, node IDs,
  channel names, optional coordinates and sparse edges, labels, chronological splits,
  train-only normalization stats, and `.npz` plus JSON metadata persistence.
- Added real dataset adapters:
  - Intel Lab parsing, coordinate/connectivity parsing, time-node tensor construction,
    and graph modes for coordinate kNN, radius, connectivity top-k, connectivity threshold,
    and hybrid graphs.
  - LWSNDR discovery for spelling variants such as `Labelled`/`Lebelled`, multi-hop default
    conversion, single-hop sanity loading, labelled event tensors, and chain graph fallback.
  - Indoor Fire CSV discovery, schema sniffing, sensor channel and label detection, and
    graceful failure for unrecognized schemas.
- Added task and metric modules for masked reconstruction, event-on-real-background
  injection, labelled event detection, derived localization, and smoke communication/resource
  baseline metrics.
- Added baseline smoke evaluation for local-only, temporal-only, graph interpolation,
  gossip-style smoothing, centralized oracle placeholder, fixed duty cycle, random roles,
  and all-awake/no-role AutoRole comparison.
- Added user-facing CLIs:
  - `scripts/inspect_datasets.py`
  - `scripts/preprocess_data.py`
  - `scripts/run_task.py`
  - `scripts/eval_baselines.py`
  - `scripts/train_teacher.py`
  - `scripts/train_student.py`
  - `scripts/train_autorole.py`
- Extended `scripts/run_sim.py` so it can consume processed real datasets and print the
  optional table monitor for reconstruction and event-injection smoke runs.
- Added dataset and experiment configs for Intel, LWSNDR, and Indoor Fire.
- Added smoke tests for Intel, LWSNDR, Indoor Fire, graph building, task metrics, variable
  degree aggregation, and training.
- Updated README and docs for dataset setup, processed format, tasks and metrics,
  experiment commands, and architecture assumptions.
- Verified acceptance commands:
  - `python scripts/inspect_datasets.py --data-root /data/shared/datasets --out runs/dataset_report`
  - `python scripts/preprocess_data.py --dataset intel --data-root /data/shared/datasets --config configs/datasets/intel.yaml --out data/processed/intel_smoke --max-rows 200000 --max-steps 512`
  - `python scripts/preprocess_data.py --dataset lwsndr --data-root /data/shared/datasets --config configs/datasets/lwsndr.yaml --out data/processed/lwsndr_smoke`
  - `python scripts/preprocess_data.py --dataset indoor_fire --data-root /data/shared/datasets --config configs/datasets/indoor_fire.yaml --out data/processed/indoor_fire_smoke`
  - `python scripts/run_sim.py --config configs/experiments/intel_masked_reconstruction.yaml --data-root /data/shared/datasets --processed data/processed/intel_smoke --steps 5 --monitor table`
  - `python scripts/run_sim.py --config configs/experiments/intel_event_injection.yaml --data-root /data/shared/datasets --processed data/processed/intel_smoke --steps 5 --monitor table`
  - `python scripts/run_task.py --config configs/experiments/lwsndr_event_detection.yaml --data-root /data/shared/datasets --processed data/processed/lwsndr_smoke --steps 5`
  - `python scripts/eval_baselines.py --config configs/experiments/intel_masked_reconstruction.yaml --processed data/processed/intel_smoke --max-batches 2`
  - `python scripts/train_teacher.py --config configs/experiments/intel_masked_reconstruction.yaml --processed data/processed/intel_smoke --out runs/smoke_teacher --max-batches 2 --device cpu`
  - `python scripts/train_student.py --config configs/experiments/intel_masked_reconstruction.yaml --processed data/processed/intel_smoke --out runs/smoke_student --max-batches 2 --device cpu`
  - `python scripts/train_autorole.py --config configs/experiments/intel_event_injection.yaml --processed data/processed/intel_smoke --out runs/smoke_autorole --max-batches 2 --device cpu`
- Final local checks passed:
  - `python -m compileall -q src scripts`
  - `pytest -q` with 24 tests passing
  - `git diff --check`

## 2026-07-07 Official Training Preparation

- Removed local disposable smoke artifacts from:
  - `data/processed/*_smoke`
  - `runs/smoke_*`
  - `runs/dataset_report*`
- Added smoke/official artifact separation:
  - smoke processed data: `data/processed/_smoke/`
  - smoke runs: `runs/_smoke/`
  - official processed data: `data/processed/official/`
  - official runs: `runs/official/`
- Added smoke output guardrails:
  - smoke training wrappers now reject output paths without a smoke marker
  - smoke wrappers write `run_manifest.json` with `paper_eligible: false`
- Added `scripts/clean_smoke_artifacts.py` to remove smoke artifacts after validation.
- Added `scripts/write_run_manifest.py` for official run registration after long training.
- Added `configs/official_runs.yaml` as the first paper-quality experiment matrix covering
  datasets, tasks, methods, seeds, graph/communication/failure sweeps, and target figure files.
- Updated dataset and experiment configs so default processed paths point to
  `data/processed/official/...` instead of `*_smoke`.
- Added `docs/official_experiment_matrix.md` and updated `docs/experiment_plan.md`, README,
  and planning files with paper-result eligibility rules.
- Verified:
  - `python scripts/clean_smoke_artifacts.py`
  - `python scripts/write_run_manifest.py ... --out /tmp/autorole_manifest_check`
  - `python -m compileall -q src scripts`
  - `pytest -q` with 25 tests passing
  - `git diff --check`

## 2026-07-07 Preliminary Pipeline Automation

- Confirmed the Docker environment exposes 8 CUDA GPUs, all RTX 4090, and PyTorch reports
  `torch.cuda.is_available() == True` with 8 devices.
- Added `src/autorole/train/official.py` for real processed-data training on:
  - masked reconstruction as regression with `task_dim = channel_count`
  - event injection / labelled event detection / external validation as node classification
  - teacher, student, and AutoRole stages
- Added `scripts/train_official.py` for one task/method/seed run.
- Added `scripts/run_official_pipeline.py` to:
  - read `configs/official_runs.yaml`
  - preprocess official datasets if missing
  - schedule teacher/student/AutoRole jobs across available GPUs
  - write logs under `runs/official/_logs/<timestamp>/`
  - write exploratory outputs under `runs/official/_exploratory/...`
- Updated README, `PLAN.md`, `docs/experiment_plan.md`, and
  `docs/official_experiment_matrix.md` with the preliminary pipeline command.
- Verified:
  - `python scripts/preprocess_data.py ... --out /tmp/autorole_official_check/intel --max-rows 2000 --max-steps 16 --max-nodes 4`
  - `python scripts/train_official.py ... --out /tmp/autorole_official_check/run --epochs 1 --max-steps 8 --device cpu`
  - `python scripts/run_official_pipeline.py --help`
  - `python -m compileall -q src scripts`
  - `pytest -q` with 25 tests passing
  - `git diff --check`
- Ran the preliminary pipeline:
  - command:
    `python scripts/run_official_pipeline.py --matrix configs/official_runs.yaml --data-root /data/shared/datasets --profile preliminary --epochs 2 --max-steps 2048 --device cuda --parallel-gpus 8`
  - data root `/data/shared/datasets` was absent, so loaders used the documented fallback
    `/home/appuser/projects/datasets`
  - processed outputs:
    - `data/processed/official/intel_full`: `x=(65536, 61, 4)`
    - `data/processed/official/lwsndr_multihop`: `x=(4690, 4, 2)`
    - `data/processed/official/indoor_fire_detection`: `x=(33880, 9, 15)`
  - launched 12 jobs: 4 tasks x 3 stages x seed 7
  - scheduled jobs across GPUs 0-7
  - all 12 jobs completed successfully
  - logs written under `runs/official/_logs/20260707_152832/`
  - outputs written under `runs/official/_exploratory/...`
  - all run manifests have `paper_eligible: false`
  - all metrics files contained finite losses

## 2026-08-11 Phase-0 Mailbox/Schema Audit (AR-P0-004, current AR1/Q7 scope)

- Observed RED before repair with focused tests: the generated Q7 header did not bind
  `AUTOROLE_MAX_NEIGHBORS`; the Python mailbox had no sequence admission API; and the
  phase profiler accepted BOOT telemetry without a mailbox schema or dimensions.
- Added a generated max-neighbor dimension contract and propagated it through the production
  board-farm build arguments. A firmware build now fails rather than silently using CMake's
  default slot count when an exported header requests a different count.
- Defined the current fixed-slot `mailbox_schema=1` telemetry contract. BOOT now attests
  `mailbox_schema`, `message_dim`, `max_neighbors`, and `meta_dim`; phase and summary parsers
  fail closed when those fields are absent or invalid.
- Made AR1 mailbox admission reject equal/stale uint16 sequences (with the forward half-range
  wrap rule), the reserved `0xffff` sender, malformed payloads, and malformed direct Python
  API scalar types. Replacement of a full mailbox is now oldest-valid-slot in both Python and
  C++; rejected firmware messages emit `AR1 RX_REJECT` rather than a false `RX_OK`.
- Fresh validation (no hardware/data action):
  - RED: `uv run --frozen pytest -q tests/test_mailbox.py tests/test_export.py tests/test_mailbox_phase_profile.py` produced 5 expected failures.
  - GREEN: the focused export/mailbox/telemetry/C++ golden/parallel-env suite passed
    `104 passed in 8.13s`; `uv run --frozen python -m compileall -q src scripts/hardware` passed.
- This is only current AR1/Q7 mailbox-attestation plumbing. It neither deploys the future
  query/bid/evidence protocol nor adds radio, task-quality, energy, or board evidence.

### AR-P0-004 G0 completion update (2026-08-11)

- Closed the remaining ordering/link/evidence gap for the current AR1/Q7 mailbox contract.
  Active mailbox slots are compacted in ascending `sender_id` order in Python, C++,
  tensorized exact-forward training state, routing, and trajectory replay. Expiry clears all
  invalid metadata; full-slot replacement remains oldest-age, then canonicalizes.
- Added attack-to-GREEN coverage for reverse arrival order, expiry, replacement, uint16 sequence
  admission, and an integer/C++ inference golden: identical active sender/payload/age states
  produce identical Q7 model outputs independently of arrival order.
- Froze deployment link metadata at `firmware_constant_q7_127`. `edge_weight` is now an
  explicit simulation-only routing mode and export/resource contract construction rejects it.
- BOOT, phase profiling, profile summaries, resource contracts, and runtime-resource joins now
  bind schema, sender-slot order, link mode, message/max-neighbor/meta dimensions, role mode,
  and the role-action decoder contract. Exported headers bind the corresponding role-action
  macro and C++ rejects incompatible generated headers at compile time.
- Verification after this update:
  - final combined protocol/deployment/replay/tensorized-parity suite: `128 passed in 6.22s`;
  - full `uv run --frozen pytest -q` is currently blocked at collection by an unrelated,
    concurrently introduced missing module:
    `autorole.train.opportunity_pair_interaction_lifecycle`.

### AR-P0-004 independent quantization review revision (2026-08-11)

- Observed fail-open RED: BOOT parsers and runtime/resource joins accepted missing or fabricated
  `quant` and `task_scale_log2` values, so numerical identity was present in firmware text but
  absent from canonical evidence.
- Canonical BOOT validation now accepts only `legacy_q7_v1`, `continuous_q7_v2`, or
  `continuous_q7_task_scale_v3`, and enforces the corresponding role mode and task-output scale
  domain. Profile summaries retain both fields and reject within-node drift.
- Runtime reports now join declared and raw BOOT quantization fields to the resource artifact's
  quantization contract and runtime task scale. Old evidence lacking these fields fails closed.
- Fresh focused validation: `71 passed in 2.05s`; the broader mailbox/deployment suite passed
  `146 passed in 7.96s`. Full-suite diagnostic reached `991 passed, 2 skipped, 9 failed`; eight
  failures are the intentionally stale release-frontier certificate awaiting rebuild and one is
  an unrelated reconstruction soft-ranking CLI failure.

## 2026-08-11 AR-P0-006 OPPORTUNITY v3 lifecycle candidate

- Observed RED before implementation: the lifecycle test could not import
  `autorole.train.opportunity_pair_interaction_lifecycle`; no accepted source-bound wrapper was
  present after the interrupted draft had been quarantined.
- Reimplemented the wrapper from frozen requirements instead of applying the quarantined patch.
  G1 dry planning reads only contract/code/lockfile/numeric-runtime inputs; it records declared
  upstream/archive hashes without opening OPPORTUNITY S1/S2/S3/S4. The current contract remains
  `execute_authorized=false` and `ready_to_execute=false`.
- The future authorized path now has a no-follow same-descriptor archive read, duplicate-member
  rejection, exact opened-member/hash evidence, S1/S2 `train_design` allowlisting,
  source/lock/Python/NumPy/BLAS closure, external independent approval, an exclusive lease,
  second-plan/second-input revalidation, and atomic create-once publication.
- Strict unbound validation recomputes checks and the frozen failure action; verifies every one of
  6 folds x 3 model kinds has exactly 5,400 fit rows; binds the 124 shared embedding parameters and
  complete deterministic budget/flags; and rejects bound-key collisions or non-finite JSON.
- G1 semantic coverage includes target-current isolation, reporter-current sensitivity and exact
  randomized vectorized-versus-edgewise selection parity. No formal v3 fit was run.
- Fresh verification: focused lifecycle/G1/loader `20 passed in 5.73s`; adjacent OPPORTUNITY
  model/fit/gate/contract/run `44 passed in 24.49s`; two dry plans were byte-identical;
  unauthorized CLI execute returned code 2 before input/loader access; compileall and
  `git diff --check` passed.
- Create-once dry-plan candidate:
  `runs/opportunity/_exploratory/opportunity_pair_interaction_gate_v3_dry_plan.json`, mode `0600`,
  file SHA-256 `f5968ee8513e13c356567fc0538452054cb034762e99749027166e57fa521381`,
  plan SHA-256 `a19da67d148876cb62bc6b85efd221367a0bd422b571afa9ef02610bdcc4aa05`.
  A second write was rejected. It is pending independent review and supplies no G2 authority.

### AR-P0-006 independent-review revision closure (2026-08-11)

- Observed eight attack REDs from the first independent review: six nested result fields could
  be altered without rejection, publication still named the temporary path after closing its
  writer, and no single sentinel established expected-hash validation order.
- Strict validation now checks every nested fold/model/provenance field and recomputes arm/run/
  fold metrics, gate counts, canonical memberships, schedule hashes and occupancy, temporal
  shift hashes, pair-bias hashes, and the frozen decision. A synthetic full-core result passes
  the same validator; targeted tampering of cells, summaries, membership, schedule/hash, or bias
  fails closed.
- Expected approval, source-snapshot, and plan hashes are checked before input validation,
  loader, audit, or core, then checked again after the core and before the second input check.
  A post-core source drift test publishes nothing.
- Create-once publication retains the writer FD and uses Linux `linkat` from that FD (with a
  `/proc/self/fd` held-FD fallback), verifies the published device/inode, and never follows the
  replaceable temporary name. A rename-plus-symlink swap publishes the held safe inode rather
  than attacker content.
- Fresh software-only validation (no OPPORTUNITY subject access): lifecycle/security suite
  `18 passed in 1.54s`; full synthetic core-to-validator integration `1 passed in 13.79s`;
  adjacent OPPORTUNITY suite `128 passed in 72.43s`; compileall and
  `git diff --check` passed.
- Superseding dry-plan candidate: file SHA-256
  `be13f29cdec48f792772a5641eded8952b7c4ae81c4b4c60860bedb6302cbe52`, plan SHA-256
  `6048e0d8734b9ae7ffb3809c7fd985373b0119feb03559ab7e5f39ac06a28ebb`, source snapshot
  `5f0115c745dff4896bebfb2c89ee5762f83245337b0d472f3e7b46eb8e4cef90`, mode `0600`.
  A second write was rejected; unauthorized execute exited 2. Independent re-review remains
  required and `execute_authorized=false`.

### AR-P0-006 canonical-parent revision closure (2026-08-11)

- Independent verifier found one remaining RED: after opening the output parent, renaming that
  directory and replacing its canonical path let held-FD publication return success while the
  canonical result path was absent.
- Publication now records the trusted root-to-parent directory identity chain. Immediately before
  linking and again after link plus directory `fsync`, it reopens the canonical chain with
  no-follow directory descriptors, compares every directory device/inode, and verifies that the
  canonical result is a regular file with the held source device/inode.
- Pre-linearization parent replacement/symlink and intermediate-directory replacement fail closed.
  The retained post-link checks also detect the bounded injected displacement window in tests; if
  detected, they remove only the link matching the held source inode.
- Fresh focused lifecycle/publication validation passed `23 passed in 1.63s`; adjacent
  OPPORTUNITY validation passed `133 passed in 71.25s`. Formal execution remains unauthorized
  and no OPPORTUNITY subject namespace was opened.
- The frozen publication threat model is now
  `single_writer_linkat_linearization_v1`. Its linearization point is no-replace `linkat` on the
  verified canonical parent FD. A same-UID/same-permission rename after linearization is an
  external availability mutation, not a guarantee the function can make about all future return
  instants. Formal operation therefore forbids concurrent same-UID namespace mutators, and every
  consumer must reopen the canonical path and verify its expected SHA-256.

## 2026-08-11 Current-Contract Release Frontier Refresh

- The role/mailbox G0 repairs correctly invalidated all four retained release-frontier reports.
  After G0 source freeze, rebuilt the identical four ordered 12-shape sets with the pinned Zephyr
  3.7/SDK 0.16.8 workspace, unchanged config, 32 KiB release margin, scalar/direct/CMSIS kernels,
  CMSIS tile 16 and message batch 2. All 48 candidates linked; source snapshot is
  `0853fc95...c603`.
- Current report hashes are `2a1c71fa...4a02` scalar, `31ba3f7e...ce34` direct,
  `ef699fdf...5d19` broad CMSIS and `ab738e69...bf15` CMSIS-fit. Fit distribution changed from
  `12/12/0/4` to `12/12/0/0`: current contract growth adds 652--732 B to the CMSIS rows, leaving
  the four formerly fitting points 164--444 B over the unchanged release budget. The total fit
  count is therefore 24, a real negative resource drift rather than a threshold or shape change.
- Separated numeric coverage from current resource-fit membership. The validator requires all 48
  rows to be build-passed and preserves the prior 16-shape/76-dimension numeric matrix, so the
  eight host variants still execute 1,976 Q7 cases at exactly 0 LSB even though no CMSIS row is
  release-fit.
- Fresh validation: release certificate `12 passed in 20.59s`; adjacent capacity/int8/workspace/
  planner/slot/firmware tests `59 passed in 3.49s`; compileall and `git diff --check` pass. This is
  build/resource and host-parity evidence only, not boot, board, latency, energy or task evidence.

## 2026-08-11 Phase-0 Node-0 Continuous BOOT Acceptance

- Read-only discovery found all five configured boards and uniquely mapped node 0 to probe
  `001050215937` and writable UART `/dev/ttyACM4`. Built only node 0 from commit `ffe3375` in a
  fresh `/tmp` root with the default continuous generated header. The image uses 33,468 B Flash,
  13,900 B static SRAM and 3,799 parameter bytes; HEX SHA-256 is `b9fdebd1...1d4b`.
- Reviewed and ran one exact-probe OpenOCD command with `recover=false`:
  `init; reset halt; program ... verify reset exit`. It observed VTarget 3.300 V and DPIDR
  `0x2ba01477`, then completed Programming, `Verified OK` and reset. No APPROTECT, recover, mass
  erase or chip erase occurred; no second write attempt was needed.
- The post-reset UART gate captured the first new BOOT plus one RELAY, STEP and MEM line. Canonical
  parsing joined quant/task scale/role/decoder/mailbox schema/order/link/dimensions exactly to the
  current export/resource contract: continuous Q7 v2, scale 0, continuous decoder v1, schema 1,
  sender-ID compact order, constant-Q7 link and message/max-neighbor/meta `8/6/4`.
- Compact ignored evidence is under
  `.researchops/state/convergence/phase0/node0_hardware_acceptance_20260811/`; current acceptance
  JSON SHA is `80a55a00583c1c2aaca4de05ccf1c3086ef2e35463218be9e708d7d3808e113c`, UART SHA
  `1afebea0...f080`, and service SHA `2afb06e2...019`. Hash/parser
  revalidation passed; adjacent parser/runtime join tests passed `54 passed in 1.06s`.
- Scope is one-board current-contract build/program/verify/BOOT attestation. It is not five-board,
  radio, latency, task-quality, energy or stability evidence. Node 1--4 and PPK2 were untouched.

### AR-P0-002C software artifact identity closure (2026-08-11)

- Rebuilt exact source commit `ffe3375a0d79d8b543285952432f66d7af3fd598` in an isolated temporary
  worktree with node 0, telemetry enabled, base period 20 ms, stride 1, scalar kernel and a new
  build root. The rebuild reproduced the flashed HEX exactly:
  `b9fdebd11f7c7ef48c256b88ae0bd26889261d0fd2ee23a3ae3514cf94ea1d4b`; Flash/RAM remained
  `33468/13900` B and exported parameters remained `3799` B.
- The current acceptance identity is explicitly **HEX**, bound to the source commit, generated
  header SHA `a57b42dbac974826f7f7a03dd79a4f19d46af4c3bed02bfea1bbd88d4fd65d19`, canonical BOOT
  contract and resource numbers. Ignored evidence now retains the matching HEX, a rebuild ELF,
  map, and `rebuild_resource_join.json`.
- ELF bytes are not claimed reproducible: original acceptance ELF SHA
  `0960e3e79fe91437aa69bd4c47ca368159866fe5db07fcf8268e35c5807df63d` is retained as historical
  metadata with `original_elf_retained=false`; rebuild ELF SHA is
  `bea964a624446de99c66a7740a92c5a2418b1e9be3ae06ef29942ceba64115be` and is marked
  `path_dependent_not_identity`.

## 2026-08-11 G0 Final Independent Acceptance

- Independent review covered clean commit `b0dc51c` and found no implementation, attribution,
  privacy, test, evidence-registry, release-certificate, node-0 acceptance or sealed-data defect.
  The only revision was two stale G1 review-status sentences.
- Commit `4371194` changed only the public findings status. The same reviewer verified its parent,
  exact documentation-only diff, human attribution and clean tree, then issued final `G0 = GO`
  and `G1 = GO`.
- The accepted boundary is repository/evidence consistency plus v3 lifecycle/code plumbing. The
  v3 plan remains `execute_authorized=false`, `ready_to_execute=false`, with no approval artifact
  and no formal result. G2 must use a separately frozen and independently reviewed approval before
  opening S1/S2; S3/S4 remain sealed.

## 2026-08-11 G2 Pre-Data Contract And One-Shot Freeze

- Reconciled the v3 evaluator with the user-supplied convergence gate before any subject data was
  opened. The unique primary conjunction is train-static relative gain >=3%, at least 9/12 run
  wins, at least 5/6 fold wins, oracle-headroom recovery >=20%, and temporal-shift retained gain
  <=30%. Identity, clock, adjacent-change, cell-win and shift-p95 values remain diagnostics only.
- Temporal-null evidence now stores a canonical 60-cell order and 256x60 per-cell shifted losses.
  The validator replays offsets from exact seeds 73..328, rechecks every schedule hash, and derives
  each gain, p95 and retained fraction from the nested losses. Independent attacks that changed
  gains or offsets together with their summaries are rejected. Science review passed 125 focused
  and adjacent tests.
- Added a permanent create-once attempt receipt and a separate immutable terminal receipt. The
  exact plan/source/approval/clean commit/runner identity is rechecked after `started` and before
  any input/archive/loader access. A crash leaves `started` and spends the one attempt. A successful
  scientific PASS or FAIL binds the reopened result file and canonical result hash; controlled
  runtime failures record only bounded stage/type identifiers.
- Independent lifecycle attacks covered concurrent runners, stale commit/runner, existing result/
  lease/attempt, crash-started retries, result and terminal publication failures, and authoritative
  recovery after a terminal-success reopen transient. Lifecycle review passed 76 focused tests and
  207 OPPORTUNITY-adjacent tests.
- Fresh full suite after both accepted changes: `1095 passed, 2 skipped in 177.04s`. The contract
  remains `execute_authorized=false`; no S1/S2/S3/S4 member, formal result or hardware was accessed.

## 2026-08-11 G2 Lifecycle-Only Authorized Successor (Pending Review)

- Added a second, explicit authorized v3 YAML while leaving the default design YAML byte-for-byte
  unchanged and non-executable. Both paths have external file and canonical SHA-256 pins. A
  recursive structural-diff validator permits only purpose, claim scope, training authority state,
  and binding state/authorization to differ; source, split, window, selector/fit, baselines,
  historical context, thresholds, budgets, actions and result claims are identical.
- The authorized dry plan binds its actual YAML, the pinned design dependency, ordinary plan CLI,
  create-once approval helper, sole formal-capture helper, their complete AutoRole import closure,
  dependency lock, numeric runtime, clean commit and fixed runner identity. Copies at an unapproved
  path, hash drift, additional scientific differences, another runner or a dirty/unready plan fail
  closed.
- Added a mechanical approval candidate/check/create-once CLI using the existing strict approval
  schema. It requires exact expected plan/source/commit/runner values, never writes by default, and
  writes only to an explicit no-traversal/no-symlink/no-overwrite exploratory path. It does not
  self-approve: the reviewer identity and final invocation remain external review inputs.
- Disabled formal execution in both the ordinary planning CLI and the public lifecycle API. The
  sole capture module uses one fixed runner and a create-once intent/terminal pair. Its terminal
  evidence binds the canonical command, commit, plan, source, approval, stdout/stderr hashes,
  result hash and permanent attempt/terminal receipt hashes. Its dry path is data-free.
- RED was observed first as a missing authority module. Fresh GREEN evidence includes `95 passed`
  across every pair-interaction test and `184 passed` across all OPPORTUNITY tests, including
  structural attacks, data-free dry paths, approval traversal/overwrite rejection and synthetic
  create-once capture. No S1/S2/S3/S4 data, formal result, hardware, network, real approval or
  authorized plan output was accessed or created.
- The first full-suite run found one repository-hygiene failure only: a pre-existing 600-line test
  became 601 lines after the fixed runner field was split across two lines. Restoring equivalent
  one-line formatting made the focused hygiene/lifecycle set pass `26 passed`; the fresh complete
  rerun passed `1103 passed, 2 skipped`; after closing the public lifecycle-API bypass, the final
  complete rerun passed `1104 passed, 2 skipped`. After also rejecting corrupt capture evidence
  instead of relabeling it absent, the final current-tree rerun passes `1105 passed, 2 skipped in
  180.42s`. CLI import/help checks, `git diff --check`, exact YAML hash revalidation and cache
  cleanup also pass.

### Capture terminal-consistency revision

- Independent review supplied an exact synthetic attack in which the private executor returned
  `{"schema":"bogus-success"}` without creating a started receipt, terminal receipt or result.
  RED reproduced the defect: the capture wrapper returned rc 0 and published `completed` with all
  three evidence bindings absent.
- The wrapper now permits rc 0 only after `inspect_attempt` reopens a `terminal_success` state with
  non-null result binding, and the independently reopened started receipt, terminal receipt and
  result file match their receipt/file/canonical hashes. The returned result must equal the
  reopened result document exactly; incomplete or inconsistent evidence is captured as rc 2/
  `failed`.
- Fresh software-only validation: the exact attack plus retained success path passed `2 passed`;
  all OPPORTUNITY-adjacent tests passed `186 passed in 74.59s`; the complete suite passed
  `1106 passed, 2 skipped in 177.52s`. No formal experiment, approval, subject data, hardware or
  network was accessed.

## 2026-08-11 Initial Multistage Design (Superseded By 2026-08-12 Revision)

- Added a standalone design, machine-readable frozen YAML, strict read-only validator/CLI, and
  attack-oriented tests for a future bounded NAS → isolated cross-data pretraining → Pareto →
  MARL experiment. The YAML remains `execute_authorized=false`; no data, NAS, training, MARL,
  hardware, radio, PPK2, current G2, OTA, wired, or deployable path was executed or changed.
- The design fixes the Intel-derived five-node topology; permits only
  `sense/query/respond/relay/fuse/role`; reports `h=0/1/2/3`; charges realized TX/RX byte-hop,
  listen, retry, latency, compute, sensing, and role-switch events; and never substitutes a blind
  hop-count penalty. Three simple families × four parameter tiers yield exactly 12 NAS entries,
  and at most three same-checkpoint quality/resource Pareto points may enter MARL.
- Cross-dataset shared-core pretraining keeps OPPORTUNITY primary, UCI/Indoor as deployment
  anchors, and Intel as topology/context anchor, with per-dataset adapters and fold-local,
  train-group-only normalization. The registered comparison is scratch versus pretrained-frozen
  versus pretrained-finetune under matched update budgets. G3 is downstream of a current G2 PASS,
  uses five fixed seeds, and preserves the existing G2b failure route and S3/S4 prohibitions.
- RED was observed first as a missing validator module and then for four unfrozen semantic attack
  surfaces. Fresh GREEN evidence is `23 passed` for the new adversarial contract suite and `40 passed`
  for the combined contract/pretraining/CTDE/
  repository-hygiene set. The read-only CLI validated the canonical SHA-256
  `f053d7dd7d5d5cd056a799c9c4a0a6b2107c426ff548c1117f05559c84c18f3d`; targeted compile and both
  tracked and untracked whitespace diff checks passed. Every new file is below 600 lines.

### 2026-08-12 Strict Nested-Schema And Staged-Authority Revision

- Independent attacks reproduced RED: the first validator accepted unknown/deleted routing fields,
  free over-cap drops, uncharged TX attempts, a truncated dataset-adapter boundary, a false
  OPPORTUNITY physical-radio claim, and unknown/deleted inner cost fields. The old stage order also
  lacked a pre-G2 anchor-only boundary and a per-experiment graph registry.
- The design now permits, only through separately approved child contracts, pre-G2 N0 pure
  structural/graph-suite freeze and N1 UCI/Indoor/Intel anchor pretraining. OPPORTUNITY loading,
  selector/role-policy training, MARL, and result claims are forbidden pre-G2. OPPORTUNITY
  transfer, Pareto promotion, N4, and G3 require the current one-shot G2 to PASS and a new approved
  child; G2 failure retains the existing G2b route.
- Each anchor experiment and the post-G2 OPPORTUNITY experiment has its own preregistered static
  graph-suite slot and child-bound SHA-256. Null design hashes are non-authority, all arms within
  one experiment share one graph hash, and the OPPORTUNITY entry is explicitly a policy graph—not
  an Intel projection or physical-radio measurement.
- Exact-schema validation now covers every mapping recursively, including list-item mappings, and
  the semantic digest pins all frozen scalar/list content. Focused GREEN is `87 passed`; combined
  contract/pretraining/CTDE/repository-hygiene GREEN is `104 passed`. The read-only CLI reports raw
  SHA `c910cf186b64e66d76dcaff0cf5f7d997a850fb2a29206c44efd720879a07817` and semantic SHA
  `b629107a352d9cf248908dcb2807de28755f9a45133d0b7200b071b66d39fa43`. No data, NAS, training,
  MARL, hardware, radio, G2, OTA, wired, or deployable action ran.

## 2026-08-11 G2 Authorized Capture Lifecycle Freeze

- Independent adversarial review accepted the lifecycle-only authorized successor after a
  forged-success attack was closed: a capture may report success only when a reopened immutable
  result, started receipt and terminal-success receipt agree on both file and canonical hashes.
- Fresh evidence was `87 passed` for the focused lifecycle review, `186 passed` for the complete
  OPPORTUNITY suite, and `1106 passed, 2 skipped` for the full repository suite. No S1/S2/S3/S4
  member, formal result, approval artifact, hardware or network endpoint was accessed.
- The reviewed successor was committed as `035ba0b`. Its data-free authorized dry plan reports
  plan SHA `1a0c15898c066b90e1fefea8702bbf8186d02dfb128dd641827e32a8870898cc`
  and source-snapshot SHA
  `2d1f89c4ae98af5edbf59c1a5e2da99e6c89a06b62a976b5808b820cda1f38e`.
- This closes code/contract freeze only. The next irreversible step is an independently created
  private approval bound to the final clean commit and fixed capture runner; G2 has not executed.
## 2026-08-11 Runtime/NAS Quality-Resource Join Closure

- Research-engineering RED was reproduced before the fix: two independently file-bound QAT
  checkpoints with the same model shape produced a quality-A/resource-B summary that entered
  ordinary `pareto_names` (`['same_shape']`). No NAS sweep, threshold, historical artifact,
  hardware, PPK/OTA, or G2 path was accessed.
- The revised closure first reconstructs a canonical identity from every complete weight source:
  QAT binds schema/kind, checkpoint, stage, data/split/chain/config fingerprints; deterministic
  builds bind schema/kind/seed. It requires that identity to equal both
  `row.weight_source_identity` and `artifact_identity.weight_source` before an evidence-bearing
  join may use its QAT checkpoint SHA. The check fails closed during report load, summary
  construction and Pareto revalidation. Historical contract-only joins remain available only
  through the explicitly named `validate_structural_resource_join` API and are marked
  `unbound_structural_only`; they cannot enter evidence-bearing Pareto selection.
- Added direct-API omission/mismatch attacks, same-shape different-checkpoint rejection, matching
  checkpoint compatibility, structural-only scope assertion, and an A-artifact/B-valid-source
  replacement attack that proves both report loading and Pareto revalidation fail closed. Fresh
  deployable/resource/capacity suite: `76 passed`; `git diff --check` passed.

## 2026-08-12 G2 One-Shot Terminal Infrastructure Failure

- The public tree was frozen and pushed at clean commit `c56b0d8`. Fresh full validation before
  execution was `1265 passed, 2 skipped`. A private create-once approval bound plan SHA
  `598b402e34afbf828de04026c4c149630cd7f1869db39af9b0f7000906f71ebe`, source snapshot
  `2d1f89c4ae98af5edbf59c1a5e2da99e6c89a06b62a976b5808b820cda1f38e5`, commit and the fixed
  formal runner. The approval is ignored/private and was not pushed.
- The sole G2 S1/S2 attempt ended with return code 2. Its permanent terminal receipt reports
  `result_validation/value_error`; the capture terminal has `result:null`, and no formal result
  file exists. This is a valid infrastructure failure, not a scientific PASS or FAIL. The attempt
  namespace is permanently consumed and must not be deleted, resumed or rerun. S3/S4 remained
  forbidden.
- Independent read-only audit identified the deterministic cause. The validator required every
  fold/model to contain the synthetic fixture's 5,400 rows and 16 optimizer updates. The bound
  formal geometry instead has 164,520--186,270 rows and 328--368 updates, derived from each outer
  fold's actual window count, five targets, six pairs, eight epochs and batch size 4,096.
- Future-facing infrastructure hardening now derives both diagnostics from validated schedule
  lengths and the frozen optimizer protocol. A compact schedule test and all six formal manifest
  geometries, including update-count attacks, are covered. This hardening does not authorize or
  enable a G2 retry.
- The scientific main line advances to a distinct actor-observable persistent-fault G2b. In
  parallel, data-free N0 structure registration and later separately approved UCI/Indoor/Intel
  anchor pretraining may proceed, but they cannot reinterpret or rescue the consumed G2 attempt.

## 2026-08-12 Generic Pair-Interaction Validation Hardening

- Replaced the synthetic-fixture constants in future result validation without changing the
  consumed G2 receipts or authorizing a retry. Each held fold now derives rows as five targets x
  six reporter pairs x the validated non-held schedule-window count. Optimizer updates are derived
  from the frozen eight epochs and batch size 4,096.
- Formal expected rows are `171270/186030/183660/184500/186270/164520`; corresponding updates are
  `336/368/360/368/368/328`. Every fold rejects row and update `-1/+1` attacks. The 18-window
  synthetic fixture remains self-consistent at `5400/16`, while a compact three-window fixture
  validates end-to-end at `900/8`.
- Split the expanded lifecycle tests by responsibility so the original file is 597 lines and the
  new geometry test is 103 lines. Independent review returned GO for both production hardening and
  the mechanical split. Fresh pair-interaction adjacency passed `98`; no formal runner or S1--S4
  namespace was accessed.

## 2026-08-12 N0 Exact Structure Registry

- Added a pure, data-free registry for exactly 12 shared-core candidates: GRU+MLP, causal TCN+GRU
  and set-message+GRU, each at micro/small/base/large. Exact parameter counts are independently
  frozen in a code-side roster and recomputed by closed form; they span `6,059` to `233,723`.
- Every entry records adapter exclusion, int8/aligned weight-planning bytes and null child-required
  static-graph slots for UCI Hydraulic PS1, Indoor Fire and Intel Lab. All NAS-executed, quality,
  MARL and topology-search claims remain false.
- Two independent REVISE rounds closed self-resealed config drift, duplicate JSON keys, synchronized
  digest replacement and Python bool-as-int acceptance. An attack that changed GRU-micro to a
  still-in-tier `h=33/count=8500` fails even if both config digest constants are monkeypatched.
  Independent final review returned GO; N0 focused passed `27`, adjacent multistage/N0 passed `114`.
  No data resolver, training, NAS, OPPORTUNITY or hardware path ran.

## 2026-08-12 G2b Actor-Observable Persistent-Fault Design Contract

- Froze a design-only synthetic five-node localization task on one static policy/deployment-
  assumption graph, not a measured physical graph. Seven canonical h0--h3 paths and their hash are
  fixed. Faults change delivery/masks but never graph edges, neighbor tables or route discovery.
- Actor actions are exactly `sense/query/respond/relay/fuse/role`. Actor inputs are local and causal;
  fault truth, current/future ACK, global state and oracle routes are forbidden. The causal global
  critic also excludes fault labels, future observations and oracle schedules.
- The ledger charges actual header+payload TX byte-hops, delivered RX bytes, radio listen time,
  retry attempts, end-to-end decision latency, executed compute/sense and role-switch L1. Hop count
  is reported by h0--h3 and is not blindly penalized. All methods share scenes, faults, paths,
  budgets and seeds; task and recovery must pass conjunctively at one preregistered budget.
- Independent attacks forced two major revisions: semantic fields now fail closed even after a
  synchronized semantic-pin re-sign, and the procedural generator now fixes exact keyed seed bytes,
  six disjoint streams and draw order, motion/wrap/reflection equations, fault/link severity and
  separate preflight/formal seed domains. The final reviewer exhaustively derived all 19,776
  registered phase/seed/episode/stream seeds without collision and returned GO.
- Final contract raw SHA is
  `74a564ffe5b93a0045267214553273849c6ab978bc6a1a473b17e29f738f92cb`.
  Focused tests passed `69`; expanded adjacency passed `195`. The contract remains
  `execute_authorized=false`, `ready_to_execute=false`; no generator episode, simulator rollout,
  training, data, board, radio or PPK2 action occurred.
- Final integration validation used
  `PYTHONDONTWRITEBYTECODE=1 uv run --frozen pytest -q -p no:cacheprovider` and passed
  `1363 passed, 2 skipped in 184.97s`. The two skips are the existing intentional platform/tooling
  skips. Repository-local pytest/bytecode caches were moved to the system trash afterward.
- Lead-side pre-integration replay of the G2b/N0/multistage/pair-interaction contract and lifecycle
  slice passed `217` tests in `26.15s`; both validation CLIs were byte-deterministic and write-free,
  `git diff --check` passed, and the private technical report remained Git-ignored.

## 2026-08-12 N1 Cross-Dataset Pretraining Design Contract

- Froze a data-free design around the exact 12-candidate N0 roster and three anchors: UCI Hydraulic
  PS1--PS6, Indoor Fire and Intel Lab. Only sensor/mailbox/recurrent/message components are shared;
  raw adapters, normalization, heads and labels remain dataset-specific. Scratch, frozen-pretrained
  and fine-tuned-pretrained regimes use matched update and parameter budgets.
- UCI and Indoor graphs are explicitly seeded static virtual policy graphs, not native geometry,
  radio measurements or physical topology. All source, split, graph and fold-local Q7-aware
  normalization manifests remain pending an approved child; execution and training are disabled.
- A read-only data audit verified all three raw and prepared sources and their existing SHA-256
  pins, but found that the current training path is not an N1 runner. It lacks 1/5/4-dimensional
  dataset adapters, the three heads, balanced three-dataset AdamW scheduling, prior-delivered
  context recovery and cross-dataset checkpoint lineage. Indoor lacks complete group/window
  provenance, Intel lacks group/reset manifests, and Intel needs a streaming/optimized masker.
- Independent review first returned REVISE for overstated graph semantics and incomplete blockers.
  After exact contract/test corrections, final design-only review returned GO. Fresh N1/N0/
  multistage adjacency passed `139`; the CLI rejects `--execute` and `--write` and is write-free.
  This is not data access, training execution or a transfer result.

## 2026-08-12 N1 Runtime Prerequisites

- Added fixture-only adapters for UCI/Indoor/Intel input dimensions `1/5/4` into one immutable
  float32 shared width of 16, without sharing normalization or task heads. Added deterministic
  equal-dataset/group-balanced scheduling with split/group overlap rejection, and a causal context
  builder that consumes only previously delivered messages with explicit age, mask and TTL.
- Added a separate cross-dataset shared-core lineage schema. Validation requires external expected
  bindings for parent and child checkpoint/source/config plus source/split/graph/normalization
  manifests; an ordinary same-dataset checkpoint cannot relabel itself as an N1 parent. Persistent
  create-once consumption remains a future lifecycle responsibility rather than a claim of this
  pure validator. AdamW values are guarded by an independently hashed canonical specification.
- Three independent REVISE rounds closed self-declared lineage, bool/dimension drift, mismatched
  shared widths, mutable NumPy evidence, monkeypatchable optimizer constants, missing normalization
  provenance, and direct-context prior/type bypasses. Final review returned GO; focused/adjacent
  replay passed `182`. No real data, optimizer step, checkpoint, output or result was created.

## 2026-08-12 G2b Authoritative Simulator And Raw Cost Ledger

- Added a deterministic synthetic episode generator using the contract's six keyed streams, static
  five-node graph and canonical h0--h3 paths. Persistent sensor/link faults, scene motion, fault and
  no-fault matched counterfactual schedules, boundary reflection and node permutations are covered.
- The episode runtime owns prior-only mailbox/ACK/history state and episode reset. It consumes five
  node actions, hard-projects sense/query/respond/relay/fuse/role, executes the fixed per-edge path,
  applies at most two retries across an entire end-to-end frame, and records planned, attempted and
  successful hops separately. Actor observations reject fault truth, current/future ACK, global or
  oracle fields and non-finite/misaligned history.
- The raw ledger reports actual header+payload TX attempts, delivered RX bytes, listen time, retry,
  end-to-end latency, executed compute/sense and executed-role L1 change, with h0--h3 totals and
  exact schedule/graph/route/fault/link bindings. It does not convert these values to calibrated
  energy and does not claim task quality, recovery, headroom, critic, training or hardware results.
- Independent review found and forced closure of four evidence flaws: per-hop rather than per-frame
  retry limits; actions/frames/costs that were not node/path-bound; planned-hop labels used as
  realized hops; and a public event/ledger path that could forge a full proposal as zero-cost idle.
  The final design uses a runtime-private ledger, per-runtime capability and integrity seal, and
  independently recomputes frames, executed projection, prior-role state and contiguous step before
  recording. Former manual/copy/replay/cross-runtime attacks now fail. Final review returned GO;
  fresh focused/adjacent replay passed `151`. No headroom gate or formal simulator run occurred.

## 2026-08-12 G2b Headroom Metric And Policy Child

- A read-only throughput audit showed the planned software experiment is inexpensive: all 96
  preflight schedules build in about `0.11 s`; 96 representative 256-step episodes run in about
  `13.0 s`; two arms plus matched no-fault schedules are estimated around `46 s` and `53 MiB` before
  scoring. The blocker was missing metric semantics, not server capacity.
- Evaluated three decoder routes before any outcome. Selected deterministic inverse range/bearing
  geometry plus known static node coordinates and valid-payload coordinate averaging. Rejected a
  learned decoder as a new model/training confound and iterative multilateration as unnecessary
  optimizer/failure semantics. Missing prediction, normalized loss, paired no-fault excess loss,
  discrete recovery AUC, persistence, tail, unrecovered, seed macro and raw-cost rules are frozen.
- Initial review rejected hardcoding `p24` as an unproven strongest static route, and rejected a
  half-expanded h2/h3 revision that contradicted the zero-relay envelope. The final contract keeps
  both fixed h1 static arms `p24` and `p34`, performs no outcome-dependent selection, and requires
  the causal prior-ACK/receipt-mask EWMA candidate to pass every task/recovery/seed-win/cost
  conjunct separately against both. Each reference supplies only its own matched cost normalizer.
- Independent review returned GO; fresh focused/G2b adjacency passed `150`. The contract remains
  design-only: compute-cycle and decision-latency derivation are unresolved source-bound execution
  prerequisites, so no schedule, rollout, metric result or PASS/FAIL was produced.

## 2026-08-12 N1 Source, Graph, Manifest And Streaming Audit

- Added read-only source/prepared roster validation for the three anchors, explicit static virtual
  graph semantics for UCI/Indoor, and an official-coordinate-derived Intel policy graph. Source
  walks are canonical-root confined, nofollow and regular-file only; callers cannot inject their
  own source SHA, alternate path or symlink and reseal a manifest.
- Added fold-local train-only Q7 statistics manifest primitives and streaming slices that carry and
  verify exact group/start/stop/reset identity. This avoids Intel's previous full-target
  materialization path and rejects a callback that returns data for a different requested range.
- Initial review rejected incorrect raw/prepared discovery, arbitrary source hashes and trusted
  streaming callbacks. A second review rejected self-declared Intel coordinates/edges. The final
  implementation independently pins official node IDs 1--54 and coordinates, recomputes directed
  k=4 edges with frozen tie/order rules, and verifies the exact 216-edge roster. All graph
  re-sign attacks fail; real prepared coordinates/edges match the independent recomputation.
- Final review returned GO. All `tests/test_n1*.py` passed `80`; a broader author run passed `101`.
  The real audit is deterministic and finds every raw/prepared expected file, but correctly reports
  all three anchors NOT_READY: source/split/graph/normalization manifests are not yet approved;
  Indoor lacks complete groups-by-time/window evidence and Intel lacks group/reset evidence. No
  data, manifest, checkpoint or training output was written.

## 2026-08-12 N1 UCI Provenance Readiness

- Reconstructed the UCI Hydraulic anchor from the already pinned raw/prepared bytes: `2,205`
  complete 60-step acquisition-cycle spans, mutually consistent split/group/reset membership, the
  fixed virtual PS1--PS6 graph, and fold-local train-group-only Q7-aware normalization. Source and
  prepared identities are independently verified; observed train/validation saturation is zero.
- Indoor remains NOT_READY because groups-by-time are not bound to the prepared tensor and full
  windows cannot be traced to source unambiguously. Intel remains NOT_READY because neither the
  chronological-block policy nor reset boundaries are frozen against the prepared tensor. The
  readiness child does not infer either missing structure.
- Initial review rejected a test-value saturation diagnostic: even a readiness audit cannot inspect
  sealed test tensor values when the training contract forbids them. Test spans now bind only
  provenance membership/indices; saturation and value/mask hashes cover train/validation only. A
  test-poison sentinel proves the diagnostic path never indexes test rows, and injected test
  diagnostics fail schema validation.
- Independent final review returned GO. Fresh N1 replay passed `88`; repeated CLI output was
  byte-identical. No raw/prepared bytes, manifests, checkpoints or training outputs were written.

## 2026-08-12 G2b Headroom Accounting, Core And Dry Lifecycle

- Added a source-closed dry plan, authoritative accounting adapter and strict unbound core/result
  recomputation for the frozen 96-episode preflight. Event latency comes only from sealed runtime
  start/completion evidence; caller-supplied nonzero compute cycles are rejected. Logical executed
  operation counts may be audited, but they do not silently substitute for MCU compute cycles.
- The core fixes both p24/p34 references, the causal prior-only EWMA arm, matched fault/no-fault
  schedules, per-reference normalizers, localization/recovery/cost arithmetic and conjunctive gate
  checks. Dry CLI is deterministic and imports no simulator execution path; `--execute`/`--output`
  are rejected.
- Independent review found that a caller could replace matched no-fault truth while keeping the
  binding, changing recovery metrics. The final schema requires exact fault/no-fault truth equality
  before any healthy loss or recovery calculation, and the constructed attack now fails.
- Final review returned GO; dedicated tests passed `19` and all G2b adjacency passed `169`. The
  plan remains `execute_authorized=false`, `ready_to_execute=false`, with compute-cycle derivation,
  source-bound runner clock and independent approval unresolved. No 96-episode rollout or result
  exists; this is execution infrastructure, not headroom evidence.

## 2026-08-12 G2b Simulator Cost/Clock Design

- Selected a deterministic simulator-only accounting route: exact logical primitives derived from
  sealed runtime events and a source-bound policy trace are multiplied by a frozen integer unit
  table. Host elapsed time and compiler/instruction estimates were rejected because they add
  nondeterminism or a new toolchain confound. The evidence class is explicitly
  `simulator_accounting_units_not_measured_mcu_cycles`.
- The design ignores caller timestamps and cycles. It charges candidate prior-ACK/receipt EWMA
  work, actual query/respond/relay frame chains, every TX/RX/retry/listen event, and one common
  task-head evaluation for every method-step including missing-input and h0 fallback. Failed query
  delivery cannot create a response. Virtual decision latency uses a frozen 64 MHz critical-path
  DAG and integer ceiling, not a sum of all-node work. Matched no-fault costs remain diagnostic and
  cannot enter the primary normalizers.
- Independent review first found unequal task-head charging on fallback steps. After the common
  per-step charge was frozen, final review returned GO. Fresh focused tests passed `25`; all G2b
  adjacency passed `194`. Raw/semantic contract SHA-256 values are
  `1ccc1d2c2c92b9e0479588b34db7e0db5808a5c970181f4a2e443eb83d46f1a7` and
  `51522006ae62403427e3c36b4e23ac575cbf1f50612b1f22010a8cae09a8e289`.
  The contract remains non-executable and produced no rollout, outcome, measured cycle or energy
  result.

## 2026-08-12 N1 Indoor/Intel Prepared-v2 Design

- Froze a prospective raw-to-prepared-v2 contract without reading raw/test values or generating an
  artifact. Indoor filtering, acquisition groups and split membership use only source identity,
  acquisition ID and timestamp; scenario/progress/outcome labels are attached only after the split.
  Group assignment has an exact NFC/UTF-8 payload, NUL separators, little-endian seed encoding and
  first-eight-byte little-endian SHA bucket rule.
- Both anchors now define exact float32-zero/uint8-mask-zero missing cells, duplicate rejection,
  node rosters, no-cross-reset windows and train-only Q7 normalization. Indoor freezes its header
  bytes and an undirected canonical virtual-policy graph. Intel binds the official coordinate
  schema and exact 216-edge directed k=4 roster, uses bounded streaming, and drops incomplete
  512-distinct-epoch tails.
- Initial reviews rejected outcome-dependent Indoor grouping, incomplete split bytes, ambiguous
  tensor/mask and graph semantics, missing header/data-access attacks, and an Intel row-versus-epoch
  timing contradiction. The final design aggregates rows by integer epoch first, requires one exact
  UTC timestamp per epoch, canonicalizes motes, and applies strict order, 900-second segmentation,
  blocks, resets, tails and windows only to distinct aggregated epochs.
- Independent final review returned GO. Fresh focused tests passed `33`; N1 adjacency passed `121`;
  repeated CLI output and worktree status were stable. Raw/semantic contract SHA-256 values are
  `2ad8da1599bdf76f0f21ad502425ddb93a113a1989bb72914c85a7c8d93c2bf3` and
  `003afabaa0601e7c66bcf9b49840722aee987fb8488a719ccf9eb51a41a19ec0`.
  Indoor/Intel remain unprepared and untrained until an independently reviewed execution child
  reads only the approved raw namespaces and writes a new create-once prepared-v2 namespace.

## 2026-08-12 N0 Executable Host Resource Screen

- Added a strict, source-closed exploratory screen for the exact twelve executable N0 shared cores.
  The frozen workload uses seed `97`, batch `8`, five nodes, six mailbox slots, eight recurrent
  steps, one CPU thread, ten warmups, fifty inference repetitions and twenty full-loss
  forward/backward repetitions on CPU and CUDA. Static counts cover only the named affine, GRU,
  convolution and attention multiply-accumulates; projected int8 weight bytes are a planning value,
  not a linked firmware measurement.
- Independent review replayed config-injection, output-symlink escape, overwrite, non-finite clock,
  negative CUDA delta, seed overflow and mid-run source-drift attacks. The final create-once writer
  anchors each output-directory component with `O_NOFOLLOW`, validates the destination before the
  expensive screen, and preserves an existing result. The public run and dry-plan entry points
  always reload the canonical raw/semantic-pinned config. Fresh focused/adjacent replay passed
  `198`; the independent reviewer replay passed `190` on its selected adjacency.
- The local ignored result is
  `runs/n0/_exploratory/n0_executable_resource_screen_v1.json`, mode `0600`, `48,983` bytes, SHA-256
  `66b4da04126bda8a88cf1e06b3ecbb4fe2b0953b16e0274e279ea171d25a1de8`. It contains exactly
  `12 x {cpu,cuda:0}` rows, binds the i7-13700/RTX-3050 environment and seventeen-file source
  closure, and has `selection_made=false`. All timing and allocator values are finite and
  nonnegative; stdout was byte-identical to the stored JSON.
- On this small fp32 host workload, CPU median inference ranged from about `6.13` to `22.49`
  microseconds per node-step, while CUDA ranged from about `17.05` to `23.99`; launch overhead
  dominates the small GPU inference workload. CUDA full-loss forward/backward medians were flatter
  (`24.75`--`40.02` microseconds per node-step) and become advantageous for larger candidates.
  These are engineering observations for campaign scheduling, not task quality, int8/MCU runtime,
  linked memory, radio, energy, MARL or continuous-role evidence.

## 2026-08-12 N1 Real-Source And Publication Prerequisite

- Added bounded, descriptor-held real-source readers and a create-once publication/audit layer for
  the prospective Indoor/Intel prepared-v2 namespace. Source records are recomputed from canonical
  held files and code-bound whole-source hashes; sealed row identities are checked against pinned
  source offsets and digests. Outer JSON must be strict canonical bytes.
- Independent review drove closure of coordinated source/sealed re-signing, duplicate/trailing JSON,
  parent displacement, hardlink/extra-file, same-size inode replacement and audit-time replacement
  attacks. The final audit checks the exact receipt-bound tree before visible reads and again before
  return without opening sealed payloads. It proves identity at those checks, not filesystem
  immutability after the final check.
- Fresh focused tests passed `59`; all N1 tests passed `214`. Real read-only scans used about
  `36--39 MiB` maximum RSS and failed closed before output: Indoor contains legitimate same-time
  rows from different acquisitions, conflicting with the old global-time grouping; Intel has
  multiple exact timestamps inside some integer epochs, conflicting with epoch-as-global-clock
  aggregation. `--execute` remains disabled and `data/processed/official_v2` has no artifact.
- Independent review returned GO only for this fail-closed prerequisite. No preparation,
  publication, training, validation result or test-value claim was authorized.

## 2026-08-12 N0 UCI Train/Validation Proxy Freeze

- Froze an exploratory quality screen for all twelve exact N0 shared cores with seeds `31/47`,
  `128` matched AdamW updates, complete 60-step UCI PS1--PS6 acquisition cycles, a fixed virtual
  path and previous-step messages. The equal primary loss combines masked reconstruction and
  next-step forecast; role/action heads remain byte-identical and unoptimized.
- The loader verifies pinned prepared/source/split/graph/train-only-normalization evidence, opens
  only `x.npy` and `mask.npy`, and decodes only train/validation cycles. Test payload bytes are
  traversed opaquely to member EOF/CRC, never decoded, selected, summarized or returned; label
  members are not opened. The provisional rule keeps the smallest member within 2% of each
  family's best two-seed validation mean.
- Independent review initially rejected partial resource validation, public replay/source bypass
  flags, a long-run output-parent race and Python bool/int equality in result checks. The final
  version pins the full reviewed resource artifact plus its static projection, exposes no
  production validation bypass, rechecks source closure after deterministic replay, rebinds the
  canonical output parent immediately before create-once publication, and uses exact types and
  canonical comparisons. Fresh focused tests passed `22`; root adjacency passed `220`; reviewer
  adjacency passed `212`. Repeated dry output SHA-256 was
  `007d42fd52984abdb1d89fdb9398b439909db27b9dd37258c0111a6c13240dd3`.
- Independent review returned GO for one exploratory `12 x 2` CPU execution only. No result had
  been created at freeze time; final NAS, test quality, transfer, MARL/role benefit, robustness,
  radio/energy, int8/MCU and paper-complete claims remain denied.
- The first authorized execution at clean commit `7a8169c` completed the 24 training runs but
  stopped before publication: the validator recomputed a reported torch-float32 training loss with
  Python float64 arithmetic and rejected it. No JSON result or shortlist was created. This is an
  infrastructure RED, not evidence for or against any architecture; the retryable exploratory
  screen remains scientifically unobserved.

## 2026-08-12 N0 UCI Proxy Result

- After independently reviewing the float32 validation repair, one clean retry from commit
  `4fcc82e` completed all 24 runs and a full deterministic training replay before create-once
  publication. The ignored mode-`0600` result is
  `runs/n0/_exploratory/n0_uci_proxy_quality_screen_v1.json`, `3,018,770` bytes, file SHA-256
  `fcee054baced36a2efc55197b0a0f5e4939d855e5abeeac44d5145be6763d6f0`; its canonical unsigned
  result SHA-256 is `78642f60bfc7b52e20b1c50a5c31cccf65245ccef8170d3e066be55ee7126b1a`.
- Independent read-only result audit verified exact config/resource/data/environment and 25-file
  source closure joins, 24 x 128 training rows, 24 x 236 validation-cycle rows, byte-identical
  frozen role/action heads, all float32 loss/per-cycle/aggregate/message-ablation arithmetic and
  the provisional shortlist. The loader decoded `1,705` train and `236` validation cycles, decoded
  zero test cycles and opened no label member; `test_metrics_computed=false`.
- Two-seed validation primary means by tier were GRU `0.10362/0.08380/0.07702/0.06595`, TCN-GRU
  `0.10893/0.10311/0.09974/0.09476`, and set-message-GRU
  `0.18888/0.09432/0.08116/0.06352` for micro/small/base/large. The frozen 2% rule therefore
  provisionally retains `gru_mlp_large`, `tcn_gru_large` and `set_message_gru_large`.
- This does not show capacity convergence: base is still `16.77%`, `5.25%` and `27.77%` worse than
  large within the three families, and the final 16-update loss segment still improves by about
  `15.0%`, `4.6%` and `18.5%` for the retained models. Set-large is `3.69%` better than GRU-large
  on this proxy but uses `4.14%` more shared parameters and `29.54%` more full-mailbox affine MACs;
  TCN-large is dominated by GRU-large on this one quality/resource projection.
- Every one of the 24 run-level full-mailbox aggregates beats its same-trained-model zero-mailbox
  ablation. Mean relative gain for the retained models is about `4.24%` GRU, `2.47%` TCN-GRU and
  `20.82%` set-message-GRU. This shows that these trained proxies use prior-step messages on the
  fixed virtual path; it is not a separately trained no-communication baseline and does not prove
  MARL, role, radio, robustness or energy benefit. Two seeds are insufficient for uncertainty;
  set-message micro is notably unstable (`44.8%` seed range relative to its mean).
- Independent result review returned GO only as exploratory train/validation evidence. It does not
  establish a final architecture optimum, test quality, cross-dataset transfer, foundation-model
  value, MCU/int8/runtime/energy evidence or a paper-complete claim.

## 2026-08-12 N1 Real-Timebase v3 Design And Metadata Audit

- Replaced the incompatible prepared-v2 time assumptions with a versioned, still non-executable
  design. Indoor groups by acquisition before chronology and removes all rows at the 50 UTC
  timestamps shared across acquisitions before the outcome-blind split. The canonical metadata
  audit finds 304,920 structural rows, drops 450 ambiguous rows, retains 38 reset groups and 4,098
  windows on the fixed nine-node virtual policy graph.
- Intel now treats integer epoch as diagnostic metadata only. It parses UTC timestamps onto a fixed
  30-second grid, deterministically chooses one row per grid-bin/mote cell, segments only contiguous
  occupied bins and retains complete 512-bin blocks. The canonical audit finds 177 blocks, drops
  2,156 tail bins and freezes 125/26/26 train/validation/test blocks with 3,625/754/754 windows on
  the fixed 54-node coordinate-derived graph. The temporary metadata spool is 65,850,408 bytes and
  is deleted before return; no full-RSS bound is claimed.
- Independent review found that public tuple builders could self-sign fabricated caller metadata
  while carrying the frozen contract identity. The final API makes those objects explicit
  `untrusted_caller_supplied_metadata_fixture` records: they carry no contract raw/semantic or raw
  source identity, set real-source/materialization/training authority false and are rejected by the
  future real-source ingress. Only the canonical no-follow, descriptor-held, whole-file-hash audit
  reports `real_source_bound=true`, while still emitting no preparation plan and authorizing no
  materialization or training.
- Fresh focused tests passed `16`; all N1 tests passed `230`. Indoor and Intel real audits were each
  repeated twice with byte-identical output and no persistent writes; the independent reviewer
  replayed fabricated Indoor and Intel attacks and returned GO for fixture semantics plus canonical
  metadata audit only. Contract raw/semantic SHA-256 values are
  `5e5be999461a72aef6f3644b9aabeea43bb7d7568da3ad93abe91191f546f580` and
  `df3fa8a9fc6d42e76b8b5341574cb56f9fb263a3040d0c05920b1a692bb7a363`.
- No official-v3 plan or artifact exists. Payloads, labels and test semantics were not parsed;
  source-bound plan emission, bounded train/validation materialization, publication and training
  remain separate gates.

## 2026-08-12 N0 Optimization/Capacity Follow-up Review RED

- A frozen exploratory follow-up now specifies exactly the base/large member of each N0 family,
  seeds `31/47/73`, `512` matched CPU updates and validation checkpoints at
  `128/256/384/512`. It remains `execute_authorized=false`; no 18-run result exists.
- Fresh focused and adjacent tests passed `223`, but an independent constructed attack exposed a
  result-integrity defect: the production validator checked schemas, arithmetic, schedules,
  aggregates and an outer result SHA without replaying optimization. Eighteen fabricated histories,
  checkpoint metrics and model-state hashes could be self-consistently re-signed and accepted
  (`FABRICATED_RESULT_ACCEPTED 18 True`).
- The follow-up is therefore REVISE and must not execute yet. Its production validator must replay
  all eighteen frozen runs from canonical data/config/source/resource bindings and compare the
  complete reported rows. For seeds `31/47`, the first 128 updates and checkpoint-128 evidence must
  also exactly reproduce the pinned parent artifact; seed `73` has no parent equality claim.
- The repair split deterministic validation into a separate `213`-line module. Both public
  validators expose only `(result)`, all eighteen runs are replayed under frozen CPU-thread and
  deterministic-algorithm settings, and complete rows are byte-compared before the parent-prefix
  proof. The original fabricated-result, re-signed state/history/checkpoint and parent-prefix
  attacks now fail. Fresh focused tests passed `16`; the selected N0/N1-design adjacency passed
  `254`; dry output SHA-256 remained
  `8103e178fa99d2eb74b2d26cd78457d13bd923373c5343cda9828e8f7d7e0832`.
- Independent review accepted the code/design freeze. A versioned authorized successor has raw and
  semantic SHA-256 values `fe18648f26cf1081890f79ab2af798b679985c8cb660952a3e4ef304c4cb8ad4`
  and `694f09156d3b6d9934621df35a7b8112b990167881b9a50c411bac38ea0e144d`;
  its exact structural diff from the reviewed design is only
  `execution.execute_authorized: false -> true`. The user authorization basis is separately pinned
  by SHA-256 `aa192e651832298d7162967556d7b239ea184971661908ccecc4a33b260e5aaa`.
  The authorized plan canonical SHA-256 is
  `54283435968a33f67b6dd6ecd0a97b58993d17887da9c49d9f8ffce5629f9250`.
  No 18-run result existed at review completion.
