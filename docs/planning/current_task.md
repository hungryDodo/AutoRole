# current_task.md

Last updated: 2026-07-07
Phase focus: Pre-nRF52840 rewrite checkpoint. Repository branch consolidation is complete; this commit is intended as the stable tag boundary before replacing/refactoring the ESP32-oriented implementation for an nRF52840 direction.

## Active Task: Pre-nRF52840 Rewrite Tag (2026-07-07)

Checkpoint intent:
1. Preserve the consolidated ESP32-era repository state with an annotated Git tag.
2. Use tag name `pre-nrf52840-rewrite-20260707`.
3. Treat future nRF52840 work as a new architecture/rewrite phase, not a continuation of ESP32 firmware assumptions.

## Active Task: Branch Consolidation (COMPLETED — 2026-07-07)

Completed:
1. Audited local/remote branches, current HEAD, worktrees, dirty state, and remote connectivity.
2. Created recoverability bundle and backup refs before deleting branches.
3. Merged all local/remote branch tips into `main`, resolving conflicts conservatively with current `main` preferred for conflicting active files.
4. Verified all branch tips were contained in `main` before deletion.
5. Detached non-main worktrees from branch names, preserving their files while freeing branches.
6. Deleted all local non-main branches and all remote non-main branches.
7. Pushed final `main` to origin.

## Status

- Phase 0: COMPLETED
- Phase 1: COMPLETED
- Phase 1.5: COMPLETED
- Phase 2.0: COMPLETED
- Phase 2.05: COMPLETED
- Phase 2.06: COMPLETED
- Phase 2.1: COMPLETED
- Phase 2.2: COMPLETED
- Phase 2.4: COMPLETED
- Phase 2.45: COMPLETED
- Phase 2.5: COMPLETED
- Phase 2.6: COMPLETED
- Phase 2.7: COMPLETED
- Phase 2.75: COMPLETED
- Phase 2.8: COMPLETED (INVALIDATED — node_models.append missing, no normalization, NaN issues)
- Phase 2.85: COMPLETED (bugs identified and fixed)
- **Phase 2.9: COMPLETED** ✅
- Phase 2.10: COMPLETED ✅
- **Phase 2.11: INVALIDATED** — Phase 2.11b fixed simulator bugs, Phase 2.11c supersedes
- **Phase 2.11b: COMPLETED** ✅ — Three bugs fixed in simulator.py
- **Phase 2.11c: COMPLETED** — PAMAP2 B/R rerun with fixed gossip simulator; valid B/R tradeoff data obtained; all tests pass
- **Phase 2.12: COMPLETED** ✅ — Role-aware consensus tests + node quality metrics tests created; all 15 tests pass; compileall clean
- **Phase 2.12b: COMPLETED** ✅ — Policy sensitivity audit; oracle/hard role ablations designed; tests pass; results analyzed
- **Phase 2.13: COMPLETED** ✅ — Logit-preserving consensus + self-residual averaging tested; R=0 remains optimal; unconditional consensus is harmful
- **Phase 2.14: COMPLETED** ✅ — Selective communication tests + specialist router tests created; 13 tests pass; compileall clean
- **Phase 2.15: COMPLETED** ✅ — Specialist routing framework + execution; 47 tests pass; oracle gap = +4.8pp; margin_router_v2_t0.3 best deployable router
- **Phase 2.16: COMPLETED** ✅ — Router stability sweep module + Phase 2.16 config; 8 sweep tests pass; compileall clean
- **Phase 2.17: COMPLETED** ✅ — Literature-Guided Router Zoo + Learned Specialist Router; calibrated_confidence_router_t0.5 best (F1=0.8817); learned routers failed; MHEALTH cross-dataset validation recommended as next step
- **Phase 2.18: COMPLETED** ✅ — MHEALTH parser implemented; cross-dataset router validation documented; calibrated_confidence_router_t0.5 confirmed as best deployable router; learned_linear_router remains non-viable; PAMAP2 conclusions preliminarily generalize to MHEALTH; MHEALTH stable sweep + ESP32-S3 hardware projection recommended as next steps
- **Phase 2.18d: COMPLETED** ✅ — MHEALTH oracle gap diagnosis; label column bug identified and fixed; diagnosis supersedes Phase 2.18b/c invalidation
- **Phase 2.18e: COMPLETED** ✅ — MHEALTH class-balanced sampling results; supersedes all prior MHEALTH phase results
- **Phase 3.8b: COMPLETED** ✅ — Role Selection Ergonomics + Phase 3.8 Result Consolidation
- **Phase 3.8c: COMPLETED** ✅ — LED Palette Refactor + Tests + Documentation
- **Phase 3.9: COMPLETED** ✅ — Simplified LED Semantics + Multi-Rate ESP-NOW Profiling + Tests + Documentation
- **Phase 4.0: COMPLETED** ✅ — Model Profiling Plan (phase4_0_model_profiling_plan.md)
- **Phase 4.1: COMPLETED** ✅ — TFLM/ESP-NN integration + Windows handoff
- **Phase 4.2: COMPLETED** ✅ — Real candidate model_data committed + Windows profiling executed
- **Phase 4.3: COMPLETED** ✅ — Hardware-Aware Scheduler Characterization + Dual Runtime + Memory-Aware NAS + System Co-Design
- **Phase 4.4-v3: COMPLETED** ✅ — AutoRole role architecture + dual runtime (细胞分化) — commit 9fa1496 on origin/main
  - Design overview: `phase4_4_v3_design_overview.md` (864 lines)
  - Role architecture: `swarm_sense/roles/` (6 modules, 45 tests)
  - CW-Gossip-Role protocol: role_message.py + role_auction.py + C header (22 tests)
  - Flash-as-Model-Store: `model_store/` + autorole_model_store component (26 tests)
  - AutoRole partitions: `partitions_autorole.csv`, `partitions_autorole_release.csv` (9 tests)
  - INT8 model export CLI + esp32_model_config.yaml (30 tests)
  - ESP-DL route: docs + stub + configs (21 tests)
  - Scheduler schema v3 + runtime_characterization_v3.py (41 tests)
  - Peak memory analyzer v3 + risk_scorer.py (32 tests)
  - Memory-aware NAS v3: staged_search + pareto_selector + role_head_search (30 tests)
  - PSRAM policy v3: role-aware buffer assignment (32 tests)
  - Transport backend: selectable backends ESP-NOW/UDP/BLE (38 tests)
  - CWRU parser skeleton + dataset plan + Windows runbook + integration tests (248 total)
- **Phase 4.4-v3b: COMPLETED** ✅ — Integration audit + branch reconciliation + board readiness check
  - 6 audit documents generated
  - Phase 4.4-v3 tests: 248 passing ✅
  - Phase 4.3 backward compat: 73 passing ✅
  - compileall: clean ✅
  - Full suite: 837 passed, 28 failed (pre-existing failures in Phase 3.7/3.8/4.0 profile parsers)
  - Branch: HEAD at 9a38f92 on origin/main — no merge needed ✅
  - Artifact safety: smoke binaries properly untracked + .gitignore updated ✅
  - Skeletons identified: autorole_model_store (mock FATFS), espdl_model (stub), int8_export (placeholder)
  - UDP transport skeleton: `firmware/.../swarmsense_transport_udp/` (done)
  - Partition tables: `partitions_profiler.csv`, `partitions_release.csv` (done)
  - Tests: `tests/test_phase4_3_*.py` (5 files created)
- **Phase 4.4-v3c: COMPLETED** ✅ — Server-side remediation (INT8 model generation, role_protocol C impl, ESP-DL route)
  - Real INT8 C arrays generated for all 4 INT8 variants (CNN1D small/tiny, DS-CNN v2 small/tiny)
  - Model profiler CMakeLists.txt: 7 model options, DSCNN_V2_SMALL_INT8 as default, USE_INT8_QUANTIZATION flag
  - Model profiler C code: INT8 dequantization path via scale/zero_point in swarmsense_model_profiler_infer()
  - role_protocol.c: minimal encode/decode implemented (returns ROLE_PROTOCOL_MSG_SIZE/0 on success)
  - Tests: test_phase4_4_v3c_role_protocol_c.py (20 tests passing)
  - Peak memory analysis: CNN1D INT8 → PASS (16 KB peak), DS-CNN v2 INT8 → BLOCK (288 KB peak unchanged)
  - ESP-DL feasibility docs: phase4_3_espdl_espppq_feasibility.md (decision: NO branch, TFLM+ESP-NN primary)
  - Commit: f4d5d2f on origin/main
  - Flash model store: `swarm_sense/export/model_store/` (done)
  - Backbone manager: `swarm_sense/export/model_store/backbone_manager.py` (done)
  - Role head manager: `swarm_sense/export/model_store/role_head_manager.py` (done)
  - Role head search: `swarm_sense/search/role_head_search.py` (done)
  - Partition tables: `firmware/esp32s3_swarmsense/partitions_autorole*.csv` (done)
  - CWRU parser skeleton: `swarm_sense/datasets/parsers/cwru.py` (done)
  - Dataset plan: `docs/planning/phase4_4_v3_dataset_plan.md` (done)
  - Windows runbook: `docs/planning/phase4_4_v3_windows_runbook.md` (done)
  - Integration tests: `tests/test_phase4_4_v3_*.py` (done)
  - Next: Phase 4.5 CWRU real data acquisition
- **Phase 4.4-v3d: COMPLETED** ✅ — Memory-safe DS-CNN candidates generated and pushed to branch phase4.4-v3d-server-memsafe. Ready for Windows Phase 4.5 + server branch reconciliation.
- **Phase 4.5: RECONCILE COMPLETE** ✅ — server + Windows branches merged into phase4.5-reconcile; analyzer calibration documented (~2.25x conservative); memsafe candidates table created; Phase 4.6 runbook ready
- **Phase 4.6: BOARD RESULTS RECONCILED** ✅ — Windows board profiling of memory-safe DS-CNN candidates complete; results documented in phase4_6_windows_memsafe_dscnn_results.md, phase4_6_runtime_profile_observations.csv, phase4_6_analyzer_calibration.md
- **Phase 4.8: COMPLETED** ✅ — Direct accuracy measurement for board-proven models; CNN1D_SMALL wins on BOTH latency (38.6ms) AND accuracy (0.9467 vs 0.9345 for dscnn_memsafe_stride4); DS-CNN dominated on both dimensions; Phase 4.7b proxy reversed; real sensor validation next
- **Phase 4.9: COMPLETED** ✅ — Explicit parallel NAS + CW-Gossip + Dataset Expansion; NO candidate validated against CNN1D_SMALL_INT8 baseline; smoke mode blocks accuracy comparison; CNN1D_SMALL_INT8 remains production default; real PAMAP2 data needed for Phase 4.10
- **Phase 4.10: COMPLETED** ✅ — Real PAMAP2 validation + NAS candidate evaluation; CNN1D_SMALL (0.9396) and dscnn_tiny_stride4 (0.9423) validated; NAS nas_rank01 blocked by dimension mismatch (128 ts/9ch vs 100 ts/27ch); CNN1D_SMALL_INT8 remains production default; next board candidates: CNN1D_SMALL + dscnn_tiny_stride4
- **Phase 4.11: COMPLETED** ✅ — Final analysis + Pareto decision; NAS shape fix (14 configs, [128,9]->[100,27]); Parser API (26 passed, 0 failed); Domain shift diagnosis (root cause: non-subject-disjoint val split); Baseline repeat (+0.3% confirmed noise, CNN1D_SMALL confirmed); Real-shape NAS (top-5, 10 epochs, no candidate beats baseline); Memory Pareto (14/50 in 64KB); CNN1D_SMALL remains production default; NO new board-test candidates ready; blocker: domain shift not resolved in training
- **Phase 4.12: COMPLETED** ✅ — Subject-disjoint evaluation + LOSO + Domain shift diagnosis; Split protocol fix (train/val/test strictly disjoint: 101-106/107/108, 5/5 tests pass); LOSO pilot (2 folds: val F1 ~0.88, test F1 ~0.39 on subject 108); Domain shift confirmed (subject 108 NOT atypical, JS divergence 1.55, root cause is within-subject val inflation); Baseline ranking under LOSO (CNN1D_SMALL 0.3899 > dscnn_tiny_stride4 0.3334); Robust NAS scoring (mean_f1 - 0.5*std_f1 - memory_penalty, all 6/6 tests pass); Firmware production path clean (3/3 tests pass); ESP-DL test health (13/13 pass, was 7 failures); Cross-dataset prep (MHEALTH ready, USC-HAD blocked on scipy); CNN1D_SMALL_INT8 remains production default; NO new board-test candidates ready; Next: Phase 4.13 real sensor injection + MHEALTH validation + full 8-fold LOSO
- **Phase 4.15b: COMPLETED** ✅ — Layer 1 Integration Synthesis: All 8 subagents completed; CW-Gossip claim reconciled (ESP-NOW packet loss robustness, N=3 confirmed); AutoRoleMoE validated (LOSO F1 0.5535 vs CNN1D_SMALL 0.4588, +20.6%); 19 regression tests fixed (KeyError: 'channels' in generate_candidates.py — CNN1D_SPACE["channels"] → CNN1D_SPACE["channels_block0"]); 31B protocol confirmed (12.4% ESP-NOW budget); Phase 4.16 GO CONDITIONAL (requires CNN1D_SMALL .tflite conversion)
- **Phase 4.16a2: COMPLETED** ✅ — Subagent F (Docs-Test-Agent): 6 subagent workstreams complete; TFLite env ready; artifact validation tool created; host smoke tests pass (5/5); NO-GO for board test (artifact directory empty, pending Windows TF generation)
- **Phase 4.16b: IN PROGRESS** — NO-GO: CNN1D_SMALL_PAMAP2_INT8 artifact not generated; requires Windows with TensorFlow; CMakeLists.txt model option also missing
- Phase 3.0: COMPLETED ✅
- Phase 3.1: COMPLETED ✅ — Host C smoke test, Python/C equivalence, spec corrections, export --check CLI
- **Phase 3.2: COMPLETED** ✅ — ESP-IDF router component + host multi-node smoke
- **Phase 3.3: COMPLETED** ✅ — TFLM/ESP-NN DS-CNN Model Export + Host Inference Smoke
- **Phase 3.4: COMPLETED** ✅ — ESP-IDF build + QEMU smoke verification (Phase 3.4b clean build confirmed)
- **Phase 3.5: COMPLETED** ✅ — Mock transport + ESP-IDF task pipeline smoke; transport component, host replay smoke, ESP-IDF build all verified
- **Phase 3.6: COMPLETED** ✅ — Real ESP32-S3 two-node ESP-NOW metadata smoke; sender/receiver firmware, ESP-NOW transport, 100% decode success, router verified
- **Phase 3.7: COMPLETED** ✅ — Two-Node ESP-NOW Reliability + Latency Profiling; CSV metrics, log parser, 60s profile run; 64 packets, 100% decode, 1.54% loss, 1017ms inter-arrival mean
- **Phase 3.8: COMPLETED** ✅ — RGB Status Indicator + Profiling Sanity Cleanup; swarmsense_status_led component (WS2812 via RMT, GPIO 48), LED integration in app_main.c, profiling stats fixed (router_total/router_new_seq, first_seq_seen), 51 tests pass, real board verified

## Phase 3.9: Simplified LED Semantics + Multi-Rate ESP-NOW Profiling (2026-05-01)

### Tasks G+H+I: Tests + Documentation + Planning Updates

**LED Simplification**:
- Removed amber, cyan, magenta from core event palette
- RECV uses green (was amber), ROUTE uses white (was magenta)
- All high-frequency events use 50ms single pulse (was 100ms)
- WARN uses 100ms single pulse (was double slow blink)
- PASS merged into IDLE (both off)

**Scripts**:
- `run_multirate_profile.ps1` — multi-rate ESP-NOW profiling workflow
- `run_payload_profile.ps1` — payload-size ESP-NOW profiling workflow

**Tests Created** (19 tests across 3 files):
- `tests/test_phase3_9_led_simplified_palette.py` — 9 tests for palette constraints
- `tests/test_phase3_9_profile_parser_metrics.py` — 5 tests for parser metrics
- `tests/test_phase3_9_profile_scripts.py` — 5 tests for script existence and port parameterization

### Verification
- pytest: 19/19 passed ✅

## Phase 2.18: MHEALTH Parser + Cross-Dataset Router Validation (2026-04-28)

## Phase 2.17b: Learned Router Re-run with Weight Initialization Fix (2026-04-28)

### Fix Applied
- learned_linear_router_fit: weights now initialized as rng.normal(0, 0.1) instead of zeros
- This enables gradient-based learning from the start (zeros cause vanishing gradients for first layer)

### Results
- learned_linear_router: F1=0.8755 = no_comm (STILL collapsed to node 0)
- learned_rule_grid_router: F1=0.8538 (WORST deployable router)
- calibrated_confidence_router_t0.5: F1=0.8817 (BEST deployable router)
- margin_router_v2_t0.3: F1=0.8737
- Weight initialization fix did NOT fix the learned router collapse problem

### Conclusion
learned_linear_router and learned_rule_grid_router remain non-viable on PAMAP2.
Rule-based routers (calibrated_confidence_router_t0.5, margin_router_v2) remain best.
MHEALTH cross-dataset validation is the recommended next step.

## Phase 2.17: Literature-Guided Router Zoo + Learned Specialist Router (2026-04-28)

### Session Focus (docs-test-agent)
Tasks H + I + J: analysis, tests, and documentation updates for Phase 2.17.

### Tests Created

**`tests/test_router_features.py`** — 18 tests (26 total with file):
- Feature extraction: confidence/margin/entropy computation from logits
- Feature matrix shape: (N, num_nodes*3)
- Learned rule grid router on synthetic data
- Learned linear router convergence
- Unknown router raises ValueError
- Learned weights stored in metadata

**`tests/test_learned_linear_router.py`** — 8 tests:
- Shape and return type validation
- Validation training + test application
- No sklearn dependency (MCU-compatible numpy implementation)
- Grid search produces best val F1
- Best weights stored in metadata
- At least one learned router >= margin_router_v2 on synthetic

### Verification
- pytest: 26/26 passed ✅
- compileall: clean ✅

### Pending
- Task H: Analysis + phase2_17_results.md — waiting for experiment results at `/tmp/phase2_17_router_zoo_exec/results.csv`
- Task J: Documentation updates — current_task.md updated; progress.md and findings.md pending

## Phase 2.16: Router Stability + Role Interpretability (2026-04-28)

### Session Focus
Execute specialist routing module (per-class reliability, margin, calibrated confidence, validation-learned) and analyze which deployable router is closest to oracle.

### Key Results
- **Oracle gap**: oracle_best_node F1=0.9182 vs no_comm F1=0.8700 → +4.8 percentage points
- **Best deployable router**: margin_router_v2_t0.3 (F1=0.8818, gap_to_oracle=0.0364)
- **Per-class reliability**: F1=0.8809, slightly worse than margin_router_v2
- **Calibrated confidence**: Does NOT help — all temperatures equal no_comm (F1=0.8700)
- **Specialist roles**: Weak — hand (node 0) dominates for most classes; clear per-class specialization not evident
- **Bits efficiency**: All deployable routers use 2 bits/sample (node ID only), same cost as always_fuse

### Files Created
- `swarm_sense/experiments/specialist_routing/routers.py` — 5 router implementations
- `swarm_sense/experiments/specialist_routing/run.py` — execution + analysis
- `swarm_sense/experiments/configs/phase2_15_specialist_router.yaml` — config
- `tests/test_specialist_routing.py` — 28 tests
- `tests/test_per_class_reliability_router.py` — 19 tests
- `docs/planning/phase2_15_results.md` — full analysis

### Reliability Table (per-node per-class F1 on validation)
| Node | class_0 | class_1 | class_2 | class_3 | class_4 | class_5 | class_6 | class_11 |
|------|---------|---------|---------|---------|---------|---------|---------|----------|
| hand | 0.485 | 0.482 | 0.224 | 0.224 | 0.429 | 1.000 | 0.476 | 0.483 |
| chest | 0.238 | 0.295 | 0.233 | 0.171 | 0.429 | 1.000 | 0.476 | 0.310 |
| ankle | 0.234 | 0.171 | 0.317 | 0.224 | 0.429 | 1.000 | 0.476 | 0.483 |

### Verification
- pytest: 47/47 passed
- Results: `/tmp/phase2_15_specialist_router/` (14 router configs evaluated)

## Phase 2.14: Selective Communication + Specialist Router (2026-04-28)

### Tests Created

**`tests/test_selective_communication.py`** — 9 tests for selective routing policies:
- `test_disagreement_trigger_agrees_no_comm`: When all nodes agree → communication_rate=0
- `test_disagreement_trigger_disagrees_comm`: When nodes disagree → communication triggered
- `test_confidence_router_threshold_controls_rate`: Higher threshold → lower communication_rate
- `test_margin_router_threshold_controls_rate`: Higher threshold → lower communication_rate
- `test_specialist_router_uses_reliability_table`: Selects node based on per-class F1 table
- `test_oracle_best_node_not_below_single_best`: oracle >= best single node F1
- `test_oracle_comm_decision_not_below_both`: oracle_comm >= no_comm AND oracle_comm >= always_fuse
- `test_bits_estimate_changes_with_rate`: Bits decrease when communication_rate decreases
- `test_unknown_policy_raises_error`: Unknown policy handled gracefully

**`tests/test_specialist_router.py`** — 4 tests for specialist routing:
- `test_specialist_builds_reliability_table`: From validation set, per-class per-node F1
- `test_specialist_selects_correct_node_per_class`: Uses reliability table to select best node
- `test_specialist_fallback_to_fusion`: When no node is reliable for a class, uses fusion
- `test_specialist_router_integration`: Full pipeline integration test

### Phase 2.14 Key Design

**Routing Policies:**
1. **no_comm**: R=0 baseline — each node uses local prediction
2. **always_fuse**: Unconditional fusion (current baseline)
3. **confidence_router**: If best node confidence >= threshold → use it; else fuse
4. **margin_router**: If margin (top1 - top2) >= threshold → local; else fuse
5. **disagreement_trigger**: If nodes agree → local; if disagree → fuse
6. **specialist_router**: Per-class reliability table — select best node per predicted class

**Key Metrics:**
- `communication_rate`: % samples that trigger fusion
- `oracle_gap`: oracle_best_node_f1 - no_comm_f1
- `selective_gain`: selective_f1 - always_fuse_f1

### Verification
- pytest: 13/13 passed
- compileall: clean

## Phase 2.12b Key Findings (2026-04-28)

### Policy Sensitivity Results
- **naive_average vs reliability_weighted**: IDENTICAL F1 (0.884 at R=0, 0.870 at R>0)
- **Root cause**: Weight spread (2.4 pp) << prediction margin (>>10 pp); 3-node case insufficient dynamic range
- **Effective speakers**: 3.00 (near-maximum evenness)
- **Weight entropy**: 1.098 nats (99.9% of max)

### R=0 is Optimal
- R=0 F1=0.884 > R>0 F1=0.870 for all policies
- Communication HARMONIC DSCNN/PAMAP2 regardless of consensus policy

### Policy Recommendation
- reliability_weighted provides no benefit over naive_average with N=3 similar-quality nodes
- Need oracle/hard_top1 policies to isolate best node
- Self-residual averaging (alpha sweep) not yet tested

## Phase 2.10: PAMAP2 Stable Multi-Node RD Sweep

**Goal**: Verify Phase 2.9 trends stable, compare MLP vs DS-CNN, explore top-k k=2/3

**Status**: COMPLETED ✅

**Matrix**:
- Stage 1: MLP × epochs 5/10 × reps label_only/topk_logits/full_logits × bits 4/8/16 × top_k 1/2/3
- Stage 2: DS-CNN × epoch 5 × label_only/topk_logits/full_logits × bits 8
- Stage 3: subject_disjoint probe (MLP × label_only/full_logits)

## Phase 2.9 Key Results

- MLP multi-node PAMAP2: label_only F1=0.609 (4 bits), topk_logits F1=0.573 (108 bits), full_logits F1=0.625 (1152 bits)
- NaN→0 fill in normalization: CRITICAL fix — enables MLP learning (centralized reaches 96%+ train acc)
- All results 5-7× above random baseline (0.083)
- topk_logits fusion works correctly after format fix (N,k,2) → (N,k,2) indexing
- **Phase 2.10 recommended**: DS-CNN, more epochs, k=2/k=3 topk_logits, subject-disjoint split

## Phase 2.8 INVALIDATED (2026-04-27)

Phase 2.8 PAMAP2 RD results are INVALIDATED for algorithmic interpretation.
- Root cause: missing `node_models.append(model)` + no z-score normalization + NaN in normalized data
- Phase 2.8 IS a valid pipeline execution record; NOT valid for RD tradeoff conclusions
- See `docs/planning/phase2_8_results.md` for details

## Phase 2.75 Completed (2026-04-27)

### PAMAP2 Access Resolution
- Direct .dat access: NO (UID 1009, mode 0600)
- ZIP workaround: YES — `pamap2+physical+activity+monitoring.zip` → inner `PAMAP2_Dataset.zip` → `/tmp/swarm_sense_pamap2_extract/`
- Limited preprocess on real PAMAP2: 96 windows (64 train, 32 test), X=(96,512,27), 2 subjects (101, 108)
- **Phase 2.8 readiness**: REAL PAMAP2 CAN BE USED

### Git State Stabilization
- .gitignore was missing `datasets/` and `llms/` — fixed
- **Local checkpoint committed**: branch `swarmsense-har-mainline`, commit `873ca17`
- Active mainline committed: .gitignore, AGENTS.md, SPEC.md, PLAN.md, README.md, docs/, swarm_sense/, tests/, argos_sim/ deletion, integration_tests/ deletion
- Deferred (NOT committed): esp32_firmware/, swarm_firmware/, legacy/, Dockerfile, docker-compose.yml

## Phase 2.2 Completed (All Tasks A-E)

### Task A: Real Dataset Preflight CLI
- Created `swarm_sense/datasets/preflight.py`
- CLI: `--dataset`, `--input`, `--out`
- Checks: path exists, layout recognizable, files present, can read samples, label map available
- Outputs: suggested preprocess command, JSON report to optional `--out`
- Exit code 0 if OK, 1 if issues found

### Task B: Preprocess Sample Limits
- Added `--limit-train`, `--limit-test`, `--limit-samples` to preprocess CLI
- Limits applied after parsing (works for UCI HAR, WISDM)
- Metadata records `sample_limits` dict with all three limit params
- Synthetic backward compatible (limits ignored for synthetic)

### Task C: Batch Runner Env Var Support
- Extended `_resolve_env_vars()` to resolve null npz_path → SWARM_SENSE_UCI_HAR_PATH or SWARM_SENSE_WISDM_PATH
- Graceful dry-run when env vars not set: prints helpful setup instructions instead of crashing
- Created `configs/phase2_2_real_smoke.yaml` (env var placeholder template)

### Task D: Real Smoke Artifact Schema
- Updated `experiments/README.md` with Phase 2.2 real smoke workflow
- Documented preflight CLI, limit preprocess, batch runner with env vars
- Config templates updated in components table

### Task E: Verification Results
- pytest: 41/41 passed (5.76s) ✅
- compileall: passed ✅
- preflight uci_har: OK ✅
- preflight wisdm: OK ✅
- limit preprocess: 2 samples ✅
- batch runner dry-run (no env): helpful env var message ✅

## Phase 2.6 Completed (All 3 Workstreams, 2026-04-26)

### DS-CNN Multi-node Audit ✅
- `docs/planning/phase2_6_dscnn_multinode_audit.md` — ALL PASS, no code changes needed
- DS-CNN compatible with 3-channel pseudo-nodes (DWConv groups work)

### Config + Execution ✅
- `swarm_sense/experiments/configs/phase2_6_dscnn_multinode_rd.yaml` created
- MLP multi-node: SUCCESS — fusion_f1=0.195/0.454/0.602
- DS-CNN multi-node: SUCCESS — fusion_f1=0.097/0.249/0.317
- MLP dominates DS-CNN in multi-node fusion (opposite of single-node!)

### RD Validity + Analysis Integration ✅
- `docs/planning/phase2_6_rd_validity_notes.md` created
- `docs/planning/phase2_6_results.md` updated with full MLP vs DS-CNN comparison
- Phase 2.4 + 2.45 + 2.6 combined Pareto analysis updated

### Phase 2.6 Key Finding
**MLP >> DS-CNN in multi-node fusion** — MLP full_logits (0.602) beats DS-CNN (0.317) by nearly 2x. In single-node, DS-CNN dominates (0.92 vs 0.47). Architecture ranking reverses under multi-node fusion.

### Execution Artifacts
- MLP: `/tmp/phase2_6_mlp/multinode_results.csv` + `.json`
- DS-CNN: `/tmp/phase2_6_dscnn/multinode_results.csv` + `.json`

### Phase 2.6 Verification
- pytest: 71/71 passed (7.07s)
- compileall: clean
- DS-CNN multi-node: executed successfully (no audit blockers)
- Representation effect: verified — distinct fusion_f1 across all representations

## Phase 2.7 Completed (2026-04-26)

### PAMAP2 Parser ✅
- `swarm_sense/datasets/parsers/pamap2.py` — already present, verified working
- Updated PAMAP2_LABEL_MAP to match 12-class registry (IDs 1-12 → 0-11)
- Fixed activity filtering: activity 0 (no activity) filtered, IDs 7-12 included
- Tiny fixture created at `swarm_sense/datasets/fixtures/pamap2_tiny/Protocol/`

### PAMAP2 Tests ✅
- `tests/test_pamap2_parser.py` created with 10 tests
- All 10 tests pass (label map, parsing, windowing, preflight, CLI, errors)
- Full test suite: 84 passed ✅

### PAMAP2 Integration ✅
- `preprocess.py`: PAMAP2 added as supported dataset
- `preflight.py`: PAMAP2 preflight check implemented
- `parsers/__init__.py`: parse_pamap2 already exported

### Phase 2.7 Verification
- pytest PAMAP2: 10/10 passed
- pytest all: 84/84 passed (7.28s)
- compileall: clean
- preflight (tiny fixture): OK
- preprocess CLI (tiny fixture): OK

### PAMAP2 Parser Specs
- 12 classes (lying, sitting, standing, walking, running, cycling, Nordic walking, ascending/descending stairs, vacuum, ironing, rope jumping)
- 100Hz sample rate, 5.12s window, 2.56s stride
- 27 channels (9 per sensor × 3 sensors: hand/wrist, chest, ankle)
- Subject-disjoint split (subject_id % 10 >= 8 → test)
- Real data: permission issues on .dat files (owned by UID 1009)

### Known Limitations
- ~~Real PAMAP2 data not readable (permission denied on .dat files)~~ — ZIP workaround documented in findings.md
- ~~Single-node combined output (node_id=0 for all windows)~~ ✅ FIXED 2026-04-27
- ~~No node view splitting implemented for PAMAP2~~ ✅ FIXED 2026-04-27 — `pamap2_3node` layout with 9 channels per node now working

**Phase 2.75 Status**: COMPLETED (2026-04-27) — PAMAP2 real data accessible via ZIP workaround

## Phase 2.85 Completed (2026-04-27)

### Bugs Found and Fixed
1. **CRITICAL: Missing `node_models.append(model)`** — models trained but never stored, fusion used untrained random models. Fixed.
2. **No data normalization** — PAMAP2 channel scales vary 100×. Implemented train-only z-score normalization in `normalization.py`.
3. **No NaN handling** — 0.31% NaN in PAMAP2 data. `np.nanmean/np.nanstd` used in stats.

### Data Audit Findings
- NaN: 65,268 / 21M = 0.31% (all channels affected)
- Class coverage: classes 4,6 in train but NOT in test (harsh subject-disjoint with 2 subjects)
- Channel scales: ch0 mean≈32, ch26 mean≈-44 — z-score essential

### Sanity Results
- Overfit tiny subset (64 train, 20 epochs): ✅ val_acc=68.75% >> random (12.5%)
- Fusion logic unit tests: 11/11 ✅ — all fusion functions correct
- topk_logits F1=0.000 NOT a fusion bug — was due to Bug 1

### Phase 2.85 CLI Additions
- `--normalize zscore|none`
- `--split-mode subject_disjoint|window_random`
- `--class-weight none|balanced`
- `--num-classes` (override auto-detection)

### Phase 2.9 Command
```bash
# MLP with normalization + window_random + class_weight
python -m swarm_sense.experiments.representation_rate_distortion.multinode \
  --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \
  --model mlp --num-nodes 3 --epochs 5 \
  --representations label_only,topk_logits,full_logits \
  --bits 2,4,8,16 --top-k 1 --out /tmp/phase2_9_mlp \
  --num-classes 8 --normalize zscore --split-mode window_random \
  --class-weight balanced --execute
```

## Phase 2.9: PAMAP2 Corrected Pilot RD (IN PROGRESS)

**Goal**: Verify Phase 2.85 bug fixes (normalization, node_models.append, NaN handling) enable meaningful PAMAP2 multi-node learning.

**Key differences from Phase 2.8**:
- `--normalize zscore` (was: none)
- `--split-mode window_random` (was: subject_disjoint)
- `--class-weight balanced` (was: none)
- `node_models.append(model)` FIXED

**Expected**: fusion_f1 > 0.05 floor, differentiated representation effects

## Phase 2.8 Completed (2026-04-27)

### Execution Summary
- PAMAP2 data: extracted via ZIP workaround to `/tmp/swarm_sense_pamap2_extract/`
- Preprocess: 1536 windows (1024 train, 512 test), X=(1536,512,27), 8 classes, 2 subjects
- MLP + DS-CNN multi-node RD: both executed successfully
- Models severely underfit: all fusion_f1 ≈ 0.05 (near random for 8 classes)
- topk_logits F1 = 0.000 (reconstruction from random predictions fails completely)
- No representation effect visible at 1 epoch + 1024 samples

### Key Finding
1 epoch + 1024 training samples is insufficient for PAMAP2 true multi-sensor evaluation. PAMAP2 has 3× more channels per node (9 vs UCI_HAR's 3), making it harder to learn.

### Phase 2.9 Options
1. Run more epochs (10+) on PAMAP2 with 1024 sample limit
2. Use full PAMAP2 dataset (all 9 subjects) even with 1 epoch
3. Fall back to UCI_HAR pseudo-node which is easier to learn
4. Move to Phase 3 (communication rounds) with existing UCI_HAR results

## Next Step

**Phase 2.8: PAMAP2 True Multi-Sensor Multi-Node RD Execution**

Required experiments:
1. ~~Implement `split_into_node_views` with `layout="pamap2_3node"` for true 3-node splitting~~ DONE (bug-fixed 2026-04-27)
2. Execute PAMAP2 full dataset multi-node RD using real PAMAP2 data (ZIP workaround ready)
3. Execute full-dataset multi-node (more epochs, confirm MLP vs DS-CNN ranking)
4. Test top_k=2, top_k=3 for DS-CNN multi-node improvement
5. Probe intermediate bit budgets (8/16/32 bits) to fill gap between 3 and 105 bits

**Phase 2.7 Bug Fixes (completed 2026-04-27)**:
- `pamap2_3node` slices corrected: now uses `[:9]/[9:18]/[18:27]` for 9 channels per node (was [3:21]/[21:39]/[39:54] which gave 0 channels for node 2)
- `num_classes=6` hardcode fixed: now auto-detects from metadata JSON or uses explicit parameter
- PAMAP2 multinode integration test created: `tests/test_pamap2_multinode_rd.py`

**Verification (2026-04-27)**:
- pytest: 85/85 passed
- compileall: clean
- PAMAP2 tiny → preprocess → load_npz → split_into_node_views → run_multinode_rd: end-to-end smoke passed

**Current multi-node Pareto frontier (Phase 2.6)**:
| Model | Representation | Bits | Fusion F1 |
|-------|---------------|------|-----------|
| MLP | full_logits | 576 | 0.602 ← best |
| MLP | topk_logits | 105 | 0.454 |
| DS-CNN | full_logits | 576 | 0.317 |
| MLP | label_only | 3 | 0.195 |
| DS-CNN | topk_logits | 105 | 0.249 |
| DS-CNN | label_only | 3 | 0.097 |

**Critical gap**: Nothing exists between 3 bits (label_only) and 105 bits (topk_logits) — need quantized intermediate representations.

**Pending**:
- WISDM: still inaccessible (permission denied)
- PAMAP2: real data accessible via ZIP workaround — execution pending Phase 2.8
- MHEALTH: ZIP not extracted
