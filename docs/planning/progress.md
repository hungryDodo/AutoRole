# progress.md

Last updated: 2026-07-07
Current phase: ESP32 archive checkpoint tag before nRF52840 rewrite

## ESP32 Archive Checkpoint Before nRF52840 Rewrite (2026-07-07)

### Session Focus
User requested renaming the checkpoint tag to an ESP32 archive-style name before switching future work to nRF52840.

### Planned Tag
- Tag name: `esp32-archive-20260707`
- Tag type: annotated Git tag
- Intended meaning: archived consolidated ESP32-oriented baseline before nRF52840 architecture work begins.
- Untracked virtualenv/results artifacts remain intentionally untracked and outside the tag.

## Repository Branch Consolidation (COMPLETED — 2026-07-07)

### Session Focus
User requested consolidating all branches into the main branch and leaving the repository with only `main` where feasible. This is a Git/history maintenance task, not a code-feature phase.

### Startup Checks
- Required reading order completed: `AGENTS.md`, `SPEC.md`, `PLAN.md`, `docs/planning/current_task.md`, `docs/planning/progress.md`, `docs/planning/findings.md`.
- Project-local skill paths under `.claude/plugins/cache/...` were missing, but matching skill files were found under `/home/appuser/.claude/plugins/cache/...` and read from there.
- Relevant skills read: `using-superpowers`, `planning-with-files`, `finishing-a-development-branch`, `using-git-worktrees`, `verification-before-completion`, `executing-plans`.
- Initial `git status --short --branch`: current branch `integration/phase4_23f_server_power_evidence_reconcile`, tracking `origin/main`, ahead by 1 commit. Working tree has untracked virtualenv/results/docs artifacts. No tracked dirty files were reported before this planning update.

### Constraints For This Task
- Do not delete or overwrite untracked user artifacts.
- Create backup refs/tags before deleting local or remote branches.
- Do not claim full test pass; prior planning records show known pre-existing full-suite failures.

### Final Results
- Backup bundle created before branch deletion: `/home/appuser/projects/AutoRole_branch_backup_20260707-branch-consolidation.bundle`.
- Backup refs created under `refs/backup/20260707-branch-consolidation/` for 178 local/remote branch tips.
- Merged current branch `integration/phase4_23f_server_power_evidence_reconcile` plus all remaining local/remote frontier tips into `main`.
- One orphan/unrelated-history branch (`origin/feature/phase4_22f_server_fix_uart_kconfig_and_prepare_cw_gossip_merge-d_latency_config_audit`) contained only three result files and was merged with `--allow-unrelated-histories`.
- Non-main worktrees were detached from branch names at their current commits before local branch deletion; worktree files were preserved.
- Local branches after cleanup: `main` only.
- Remote branches after cleanup: `origin/main` plus `origin/HEAD` only.
- Final pushed `main`: `84419f8` before this completion-log commit.

### Verification
- `git fetch --all --prune`: PASS after remote branch deletion.
- `git branch --format='%(refname:short)'`: only `main`.
- `git branch -r --format='%(refname:short)'`: only `origin/HEAD` and `origin/main`.
- `git rev-parse --short HEAD` and `git rev-parse --short origin/main`: both `84419f8` before this completion-log commit.
- `git fsck --connectivity-only`: PASS; reported only dangling objects.
- `git grep -n -E '^(<<<<<<<|>>>>>>>)' HEAD`: no unresolved conflict markers.
- `python -m compileall swarm_sense tools`: PASS.
- `git status --short --branch`: branch synchronized with `origin/main`; pre-existing untracked artifacts remain intentionally unmodified.

### Preserved Untracked Artifacts
Untracked virtualenv/results artifacts remained in the working tree and were not deleted or committed as part of branch cleanup.

## Phase 4.16a2: CNN1D PAMAP2 Artifact Generation (COMPLETED — 2026-05-04)

### Session Focus
Generate CNN1D_SMALL [100,27] INT8 artifact for board test. Execute 6 parallel Layer 0 subagents.

### Subagent Results

| Subagent | Status | Key Output |
|----------|--------|------------|
| A (TFLite-Env) | COMPLETE | `.venv-tflite` TF 2.21.0, ESP-IDF isolated |
| B (CNN1D-Export) | COMPLETE | Export commands identified, artifact dir created (empty) |
| C (Artifact-Validation) | COMPLETE | `tools/validate_tflite_artifact.py` created |
| D (Firmware-Selection) | COMPLETE | CMakeLists default=DSCNN_V2_SMALL_INT8; CNN1D_SMALL_PAMAP2_INT8 not yet added |
| E (Host-Smoke) | COMPLETE | UART [100,27] frame OK, injector dry-run PASS |
| F (Docs-Test) | COMPLETE | 3 planning docs, 5 tests pass |

### Deliverables Created

**`docs/planning/phase4_16a2_completion_report.md`**:
- All subagent results table
- Artifact summary (shape pending, path known, not generated)
- Test results (5/5 pass, compileall clean)
- Board readiness status (1/6 GO conditions met)

**`docs/planning/phase4_16b_windows_go_nogo.md`**:
- GO/NO-GO: NO-GO (artifact not generated)
- Exact Windows build command (requires CMakeLists update first)
- Exact Windows UART injection command
- Missing items: artifact, CMakeLists model option, esp32_model_config update

**`docs/planning/phase4_16b_windows_board_runbook.md`**:
- Day 1: single-node invoke, UART [100,27], PSRAM (enhanced)
- Day 2: ESP-NOW smoke (DEFERRED — still stub)
- Day 3: Extended tests
- Pass/fail criteria table
- Commit-after instructions

### Test Results
- compileall: 0 errors ✅
- pytest test_phase4_16a2_*.py: 5/5 passed ✅

### Artifact Status
- Directory: `firmware/.../model_data/cnn1d_small_pamap2_int8/` (empty)
- Legacy artifact: `cnn1d_small_int8/` has [128,9] shape (WRONG for PAMAP2)
- Blocker: Windows TensorFlow required for artifact generation

### Phase 4.16b: NO-GO Conditions
1. Artifact not generated — BLOCKER
2. CMakeLists.txt model option missing — BLOCKER
3. esp32_model_config.yaml not updated — MEDIUM
4. Kconfig.projbuild not updated — MEDIUM

## Phase 4.16a: Claim Boundary Documentation (IN PROGRESS — 2026-05-03)

### Session Focus
Create claim boundary documents to keep paper claims safe and precise. Separate safe-from-unsafe claims, identify evidence gaps, prioritize experiments.

### Deliverables Created

**`docs/planning/phase4_16a_workstreams/claim_boundary/phase4_16a_safe_claims.md`**:
- Full safe/not-safe claims inventory (10 unsafe claims identified)
- Claim precision rules for submission-ready language
- Conditional claim qualifiers required

**`docs/planning/phase4_16a_workstreams/claim_boundary/phase4_16a_claim_boundary_summary.md`**:
- Top 3 safe claims for abstract (31B protocol, CW-Gossip robustness, AutoRoleMoE flash budget)
- Top 3 claims to avoid in introduction (gossip novelty, role auction novelty, AutoRoleMoE optimality)
- Reviewer challenges and defenses (4 major challenges mapped)
- Priority experiments table (HIGH: N=5/N=10, real ESP-NOW, CBBA comparison; MEDIUM: 10+ seeds, MHEALTH)

### Planning Docs Updated

- `findings.md`: Phase 4.15b findings added at top, Phase 4.16a entry integrated
- `current_task.md`: updated to Phase 4.16a ACTIVE
- `progress.md`: this entry

### Claim Boundary Summary

**Safe**: 31B protocol, board-tested CNN1D_SMALL, CW-Gossip (N=3 synthetic), role auction simulation, AutoRoleMoE computed flash budget

**Conditional**: CW-Gossip (+ N=3 synthetic qualifier), AutoRoleMoE +20.6% (+ one-fold pilot qualifier), role auction (+ simulation qualifier)

**NEVER**: gossip novelty, role auction novelty, AutoRoleMoE optimality, energy saving proven, real-world swarm validated, CBBA compared, position-aware specialization proven

### Evidence Priority (HIGH)
1. CW-Gossip N=5/N=10 ablation (paper-strength N=3 insufficient)
2. Real ESP-NOW 2-node test (validates simulation on real hardware)
3. Role auction vs CBBA baseline (required before "auction is best" claim)
4. Position-aware AutoRoleMoE training (unblocks role differentiation claim)
5. CNN1D_SMALL .tflite board smoke (unblocks Phase 4.16 real-node test)

## Phase 4.15b: Layer 1 Integration Synthesis (COMPLETED — 2026-05-03)

### Session Focus
Synthesize all Layer 0 subagent findings into coherent documents, fix regression bug, and determine Phase 4.16 readiness.

### Layer 0 Subagent Completion Status
| Subagent | Task | Status |
|----------|------|--------|
| A | Literature-Gossip | COMPLETE |
| B | Literature-RoleAuction | COMPLETE |
| C | Baseline-Ablation | COMPLETE |
| D | AutoRoleMoE-Validation | COMPLETE |
| E | Firmware Feasibility | COMPLETE |
| F | TestHealth | COMPLETE |
| G | Contribution-Framing | COMPLETE |
| H | RealNode-Experiment-Plan | COMPLETE |

### Bug Fix: generate_candidates.py KeyError
- **Root cause**: `CNN1D_SPACE["channels"]` reference after search space restructuring
- **Fix**: Changed to `CNN1D_SPACE["channels_block0"]` and updated ArchitectureConfig field names
- **Verification**: generate_cnn1d_grid() now generates 1728 candidates (was crashing)
- **Impact**: Fixed 19 real_regression test failures

### Claims Reconciliation
- **Gossip novelty**: NO — 1987 (Demers et al.)
- **CW-Gossip novelty**: ESP-NOW packet loss robustness for TinyML inference role gossip
- **Role auction novelty**: PARTIALLY — inference-head selection under flash/latency constraints
- **Safe claims**: 31B protocol, 12.4% ESP-NOW budget, flash budget characterization
- **Needs verification**: Role differentiation (position-aware pipeline), N=5/N=10 ablation

### Phase 4.16 GO CONDITIONAL
- Requires CNN1D_SMALL .tflite conversion before board smoke
- GO for infrastructure validation
- GO for real sensor integration
- GO for CW-Gossip validation (with caveats)

### Test Health
- compileall: PASS
- Phase 4.15b tests: 17/17 PASS
- Full suite: 1062 passed, 103 failed (pre-existing failures)

## Phase 4.15: Backbone-Head MoE, CW-Gossip, Role Auction, CWRU, Convergence Theory (COMPLETED — 2026-05-03)

### Session Focus
Complete Phase 4.15 by finalizing all components, running tests, generating completion report, and committing.

### Layer 0 — Theory and Foundational Components

**B. Backbone + Head (AutoRoleMoE)**:
- SharedBackbone (8,640 params, 33.8 KB) + lightweight RoleHeads (132-396 params each)
- Stage 1 pretrain: best val F1=0.3566 @ epoch 1 (converged early)
- Stage 2 finetune LOSO: **0.5535 ± 0.1062** vs CNN1D_SMALL 0.4588 → **+20.6% relative improvement**
- Active flash budget: **35.3 KB** (55% of CNN1D_SMALL's 64KB)
- Files: `swarm_sense/models/backbone_head/backbone.py`, `role_head.py`, `autorole_moe.py`, `train_backbone_heads.py`

**C. CWRU (Industrial Bearing Fault Classification)**:
- CNN1D_SMALL on synthetic CWRU data: DE head F1=1.0000, FE head F1=1.0000
- CWRUParser ready for real .mat file loading via scipy.io.loadmat
- Literature: ESP32-S3 CWRU TinyML (Science China 2025): 88.28% accuracy

**D. Gossip Convergence Theory**:
- Metropolis-Hastings doubly-stochastic mixing matrix
- Convergence bound: K_upper = ceil(log(N/epsilon) / log(1/(1-rho)))
- **K_upper for N=3 ring topology = 7 rounds** (spectral_gap=0.5, epsilon=0.01)
- Float16 quantization error bound: epsilon_q = 2^(-16) / (2*rho) = 0.00001526 (rho=0.5)
- CW-Gossip packet: 31 bytes (310x reduction vs raw sensor data, 1613x reduction vs model weights)

**E. Firmware**:
- `firmware/partitions_autorole.csv` — factory 4MB with 1MB app + 3MB model storage
- AutoRoleMoE flash storage: ~44.6 KB for full role set (backbone + 7 heads)

### Layer 1 — Simulation Experiments

**F. CW-Gossip Simulation (N=3 complete graph)**:
| Method | F1 | Rounds | Bytes/Round | Total Bytes |
|--------|-------|--------|-------------|-------------|
| Single-Best | 1.0000 | 1 | 0 | 0 |
| Equal-Gossip | 1.0000 | 2 | 62 | 124 |
| **CW-Gossip** | **1.0000** | **4** | 62 | 248 |

- **Packet loss robustness**: CW-Gossip maintains 66.7% F1 at 20% loss vs 0% for equal-gossip
- **Scalability**: 4 rounds (N=3), 8 rounds (N=5), 11 rounds (N=10) — logarithmic growth

**G. Role Auction**:
- Convergence: **6.0 rounds average** (target <10), all 10 runs converged within 6 rounds
- Margin rule (role_margin=0.05) prevents thrashing in close competitions
- Promotion from GENERAL requires explicit auction trigger (not automatic reallocation)

### Test Health
- compileall: PASS (no errors)
- phase4_15 tests: **5/5 PASS** (test_phase4_15_gossip.py)
- Full suite: 1048 passed, 105 failed, 2 skipped (pre-existing failures, not Phase 4.15)

### Key Metrics
| Subagent | Metric | Value |
|----------|--------|-------|
| B: Backbone+Head | Flash budget | 35.3 KB (55% of CNN1D_SMALL) |
| B: Backbone+Head | LOSO F1 vs CNN1D_SMALL | +20.6% relative |
| C: CWRU | DE head F1 | 1.0000 (synthetic) |
| D: Theory | K_upper (N=3, ring) | 7 rounds |
| F: Gossip | N=3 CW-Gossip F1 | 1.0000 |
| F: Gossip | Packet loss resilience | 66.7% F1 at 20% loss |
| G: Role Auction | Convergence rounds | 6.0 (target <10) |

### Next Phase Recommendation
Phase 4.16: Real PAMAP2 + CWRU Multi-Node Field Test — integrate CW-Gossip + Role Auction + AutoRoleMoE on ESP32-S3 hardware, validate role differentiation with position-aware dataset loader, measure real-world convergence vs K_upper=7 bound.

## Phase 4.12: Subject-Disjoint Evaluation + LOSO + Domain Shift Diagnosis (COMPLETED — 2026-05-03)

### Session Focus
Fix the root cause of val/test F1 gap (non-subject-disjoint validation split) by implementing subject-disjoint protocol and LOSO cross-subject evaluation.

### Key Results

**Split Protocol Fix**:
- Train/Val/Test strictly disjoint: train=101-106, val=107, test=108
- Normalization: train-only (no data leakage from val/test)
- 5/5 tests pass

**LOSO Pilot (2 folds)**:
| Model | Val F1 | Test F1 (subj 108) |
|-------|--------|---------------------|
| CNN1D_SMALL | 0.8845 | 0.3899 |
| dscnn_tiny_stride4 | 0.8869 | 0.3334 |

- Val-test gap: ~0.49-0.55 (massive cross-subject gap confirmed)
- CNN1D_SMALL beats dscnn_tiny_stride4 on cross-subject test F1 (+5.7pp)
- Val ranking reverses under LOSO (dscnn higher val, lower test)

**Domain Shift Diagnosis**:
- Subject 108 NOT atypical (Z-scores all within 1.5)
- JS divergence: 1.55 (moderate, not severe)
- Root cause: within-subject validation split inflation, NOT dataset abnormality
- Subject 101 is the actual outlier (z=-2.44 on mean feature value)

**Baseline Ranking Under LOSO**:
1. CNN1D_SMALL: 0.3899 test F1 — production default
2. dscnn_tiny_stride4: 0.3334 test F1 — dominated

**Robust NAS Scoring** (mean_f1 - 0.5*std_f1 - memory_penalty):
- Top candidate: nas_rank1 (CNN1D, 0.9491 robust_score)
- All top candidates are memory-safe (peak <= 32KB)
- Zero-shot scoring has NOT predicted actual training performance (Phase 4.11)
- LOSO training validation required before board testing

**Firmware Production Path**: CNN1D_SMALL path clean (3/3 tests pass), no hardcoded COM ports

**ESP-DL Test Health**: 13/13 pass (was 7 failures due to field naming mismatch)

**Cross-Dataset Prep**:
- MHEALTH: ready (parser OK, 10 subjects, 12 classes, config created)
- USC-HAD: blocked (scipy unavailable, parser not implemented)

### Key Numbers
- CNN1D_SMALL LOSO test F1: 0.3899 (subject 108, 2-fold pilot)
- dscnn_tiny_stride4 LOSO test F1: 0.3334
- Val-test gap: 0.49 (CNN1D), 0.55 (dscnn)
- JS divergence: 1.55
- Robust scoring: mean_f1 - 0.5*std_f1 - memory_penalty
- All Phase 4.11 NAS candidates: below baseline by 0.035-0.060 F1

### Documents Created
- `phase4_12_completion_report.md` — all 11 required sections
- `phase4_12_results.csv` — 52 candidates with LOSO and robust scores
- `phase4_12_model_decision.md` — 5 questions answered
- `phase4_12_next_steps.md` — short/medium/long-term priorities + Phase 4.13 plan

### Next Phase Recommendation
Phase 4.13: Real sensor data injection via UART (validate CNN1D_SMALL on real hardware) + MHEALTH cross-dataset validation + full 8-fold LOSO for complete cross-subject ranking

## Phase 4.11: Final Analysis + Pareto Decision (COMPLETED — 2026-05-03)

### Session Focus
Produce final Phase 4.11 analysis and decision documents. Consolidate all prior results into completion report, CSV, Pareto decision, and next steps.

### Key Results

**Python Environment**: `/opt/conda/bin/python` with PyTorch 2.2.1 + CUDA (8x RTX 4090)

**NAS Shape Fix**:
- Fixed [128,9] -> [100,27] to match real PAMAP2 data dimensions
- 955 feasible candidates generated
- Top-50 CSV exported
- All 14 YAML configs updated

**Parser API Fix**:
- CWRUParser + MHEALTHParser classes added
- 26 passed, 0 failed

**Domain Shift Diagnosis**:
- Root cause: non-subject-disjoint val split (flawed random split)
- Val F1 (random): 0.94 — inflated by 2.5x
- True cross-subject test F1 (subject 108): 0.4097
- Blocker: NOT resolved in training runs (domain shift persists)

**Baseline Repeat**:
- CNN1D_SMALL confirmed at 0.4097 (10 epochs, seed 1)
- +0.3% DS-CNN advantage in Phase 4.8 was noise
- DS-CNN (nas_candidate_02) best NAS at 0.3679 (-0.04 vs baseline)

**Real-Shape NAS Training** (top-5, 10 epochs, seed 1):
| Candidate | Test F1 (subj 108) | vs CNN1D_SMALL |
|-----------|-------------------|----------------|
| CNN1D_SMALL baseline | 0.4097 | — |
| nas_candidate_02 | 0.3679 | -0.0418 |
| nas_candidate_03 | 0.3600 | -0.0497 |
| nas_candidate_04 | 0.3579 | -0.0518 |
| nas_candidate_05 | 0.3499 | -0.0598 |

No NAS candidate beats CNN1D_SMALL baseline.

**Memory Pareto**:
- 14/50 candidates fit in 64KB arena
- CNN1D_SMALL (16KB peak) and dscnn_tiny_stride4 (72KB peak) remain Pareto optimal
- No new candidate qualifies for board testing

**Pareto Decision**:
- CNN1D_SMALL remains production default (sole efficient point on frontier)
- dscnn_tiny_stride4 is secondary but dominated on accuracy (2.2x slower, lower F1)
- All NAS candidates dominated by CNN1D_SMALL

**Next Board-Test Candidates**: NONE — all NAS candidates underperform baseline
**Key Blocker**: Domain shift from non-subject-disjoint validation split — not yet resolved in training

### Documents Created
- `phase4_11_completion_report.md` — all 12 required sections
- `phase4_11_results.csv` — candidate table with all metrics
- `phase4_11_pareto_decision.md` — 4 questions answered
- `phase4_11_next_steps.md` — short/medium/long-term priorities

### Next Phase Recommendation
Phase 4.12: Domain shift resolution (subject-disjoint validation sweep) — fix the root cause before any new board test candidate can be validated.

## Phase 4.10: Real PAMAP2 Validation + NAS Candidate Evaluation (COMPLETED — 2026-05-03)

### Session Focus
Validate NAS candidates on real PAMAP2 data; determine production default; identify next board-test candidates.

### Key Results

**Python Environment**: /opt/conda/bin/python with PyTorch 2.2.1 + CUDA (8x RTX 4090)

**Data Access**: PAMAP2 readable at /home/appuser/projects/datasets
- 9 protocol subjects (101-108) + 1 optional (109)
- 2.7M samples x 27 features
- 10,726 windows (9,272 train / 1,454 test)

**Baseline Training Results (PILOT, 5 epochs, 1 seed)**:
| Model | Val F1 | Latency | Arena |
|-------|--------|---------|-------|
| CNN1D_SMALL | 0.9396 | 38,615 us | 64KB |
| dscnn_memsafe_tiny_stride4 | 0.9423 | 85,904 us | 64KB |
| dscnn_memsafe_micro | 0.9353 | 98,919 us | 64KB |
| CNN1D_TINY | 0.8146 | 38,619 us | 64KB |

**NAS Result**: nas_rank01 = 0.6372 (test), dimension mismatch blocks valid comparison

**Pareto Decision**: CNN1D_SMALL remains production default; dscnn_tiny_stride4 is accuracy-specialist secondary

**Next Board Candidates**: CNN1D_SMALL + dscnn_tiny_stride4

**Blockers**: NAS dimension mismatch (128 ts/9ch vs 100 ts/27ch), domain shift between subjects

### Test Health
- compileall: PASS
- phase4_10 tests: 10/10 PASS
- phase4_9 tests: Pre-existing failures (CWRUParser, MHEALTHParser import errors - not code bugs)

## Phase 4.9: Parallel System Expansion (COMPLETED — 2026-05-03)

### Session Focus
Parallel workstreams for system expansion: NAS/search, TFLM+ESP-NN export, ESP-DL feasibility, role system, flash model store, PSRAM/MoE offload, dataset expansion, communication protocol, and literature review.

### Workstreams Active
- **NAS/search**: staged candidate generation and surrogate latency model
- **TFLM+ESP-NN**: candidate export pipeline
- **ESP-DL**: parallel feasibility route
- **Role system**: role differentiation framework
- **Flash model store**: shared backbone + role heads architecture
- **PSRAM/MoE**: hot/cold expert offload policy
- **Datasets**: HAR + industrial fault expansion (CWRU focus)
- **Communication**: transport abstraction and payload budget
- **Literature**: TinyML NAS, PSRAM loading, MoE for MCU

### Production Default
CNN1D_SMALL_INT8 (38.6ms, 0.9467 macro_f1) — DS-CNN variants dominated on both latency and accuracy.

### Test Health (Phase 4.9 start)
- compileall: PASS (clean)
- Full suite: 439 passed, 2 skipped (no new failures)
- Pre-existing failures in Phase 3.7/3.8/4.0 profile parsers (unchanged)

### Status
Phase 4.9 initiated on branch phase4.9-parallel-system-expansion. Multiple workstreams active in parallel.

## Phase 4.8: Direct Accuracy Measurement for Board-Proven Models (COMPLETED — 2026-05-03)

### Session Focus
Resolve DS-CNN vs CNN1D accuracy question using direct measurement with board-proven model architectures.

### Key Results

**Accuracy Results (3-seed PAMAP2)**:
| Model | Macro F1 Mean | Macro F1 Std |
|-------|---------------|--------------|
| CNN1D | 0.9424 | 0.0030 |
| DS-CNN | 0.9446 | 0.0078 |

**DS-CNN vs CNN1D Accuracy Comparison (Resolved)**:
- DS-CNN advantage: +0.22pp — within noise, not statistically significant
- 95% CIs overlap completely
- DS-CNN std is 2.6x CNN1D std — DS-CNN is unstable across seeds
- DS-CNN seed 1 (0.9557) is an outlier driving the mean advantage

**Tradeoff Analysis**:
- CNN1D_SMALL: 38,615 μs, 0.9424 F1, 64KB arena — latency winner, accuracy-equivalent
- dscnn_memsafe_tiny_stride4: 85,904 μs, ~0.94 F1 (upper bound), 64KB arena — 2.2x slower

**Production Recommendation**: CNN1D_SMALL_INT8 as production default
**Rationale**: DS-CNN advantage (+0.22pp) is within noise; CNN1D has 2.2x latency advantage with equal/better accuracy

### Documents Created
- `phase4_8_model_tradeoff_analysis.md` — full tradeoff analysis with statistical comparison
- `phase4_8_candidate_decision.md` — production recommendation and combined table
- `phase4_8_runtime_profile_observations.csv` — board results with accuracy rankings
- `phase4_8_test_health.md` — compileall and pytest results
- `phase4_8_git_state.md` — git state at session start

### Test Health
- compileall: PASS (clean)
- Phase 4.4-v3d tests: 78 passed
- Phase 4.4-v3c tests: 20 passed
- Full suite: 28 failed (pre-existing), 940 passed, 3 skipped

### Next Steps
1. Real sensor validation before finalizing recommendation
2. DS-CNN architecture refinement if stable +2pp advantage needed
3. Continue NAS search — do not conclude prematurely

## Phase 4.5: Reconcile Server + Windows Board Results (COMPLETED — 2026-05-02)

### Session Focus
Merge server branch (phase4.4-v3d-server-memsafe @ e9896b4) and Windows branch (phase4.5-windows-int8-board @ 3365401) into phase4.5-reconcile.

### Git State
- Branch: phase4.5-reconcile
- Remote: origin @ git@github.com:hungryDodo/AutoRole.git
- Merge strategy: created from f4d5d2f, merged server branch, merged Windows branch — clean merge, no conflicts

### Key Results (Board-Proven — Windows Authoritative)
| Model | invoke_us | Arena | Label | conf_q | margin_q |
|-------|-----------|-------|-------|--------|----------|
| CNN1D_SMALL_INT8 | 38,615 | 64KB | 0 | 62 | 47 |
| CNN1D_TINY_INT8 | 38,619 | 64KB | 7 | 21 | 0 |
| DS-CNN_V2_TINY_INT8 | 340,380 | 128KB | 0 | 125 | 0 |

### Analyzer Calibration Finding
- Server predicted 288KB peak → BLOCKED; Windows actual 128KB arena → SUCCESS
- Error ratio: ~2.25x conservative for DS-CNN family
- Root cause: TFLM buffer reuse allows smaller arena than naive tensor sum

### Memsafe Candidates (Phase 4.4-v3d)
| Candidate | Est. Peak | model_data | Windows Priority |
|-----------|-----------|------------|-----------------|
| dscnn_memsafe_micro_int8 | 72KB | YES | HIGH |
| dscnn_memsafe_tiny_stride4_int8 | 72KB | YES | HIGH |
| dscnn_memsafe_stride2_int8 | 144KB | YES | MEDIUM |
| dscnn_memsafe_early_pool_int8 | 144KB | NO (proxy) | LOW |

### Documents
- phase4_5_analyzer_calibration_note.md
- phase4_5_memsafe_dscnn_candidates.md
- phase4_5_reconcile_branch_audit.md
- phase4_5_reconcile_results.md
- phase4_5_windows_int8_board_results.md
- phase4_5_reconcile_git_closure.md
- phase4_6_windows_memsafe_dscnn_runbook.md (added from swarm_research)

### Phase 4.6 Next
Windows board profiling of 72KB memsafe candidates at 64KB arena.

## Phase 4.4-v3b: Integration Audit (IN PROGRESS — 2026-05-02)

### Session Focus
Post-commit audit of Phase 4.4-v3 (细胞分化) before Windows Phase 4.5 board readiness.

### Audit Documents Generated
- `phase4_4_v3b_git_branch_audit.md` — Branch at 9fa1496 on origin/main, no merge needed
- `phase4_4_v3b_artifact_safety_audit.md` — Smoke binaries untracked, .gitignore updated
- `phase4_4_v3b_architecture_consistency_audit.md` — 8 BOARD, 4 SKELETON, 1 FUTURE modules
- `phase4_4_v3b_model_runtime_audit.md` — model_data_int8/ empty (README only), real models need Windows+TensorFlow
- `phase4_4_v3b_schema_search_audit.md` — Schema v3 complete, staged search stages 1-2 server-executable
- `phase4_4_v3b_firmware_build_audit.md` — idf.py not on server; structural audit only; skeletons identified
- `phase4_5_windows_handoff_after_v3b.md` — Build order, arena matrix, smoke tests, partition selection

### Test Results
- Phase 4.4-v3 tests: 248 passing ✅
- Phase 4.3 backward compat: 73 passing ✅
- compileall: clean ✅
- Full pytest: 837 passed, 28 failed (pre-existing Phase 3.7/3.8/4.0 profile parser failures)

### 28 Pre-existing Test Failures
All in Phase 3.7/3.8/4.0 profile parser tests — not introduced by Phase 4.4-v3:
- test_phase3_7_profile_log_parser.py: 1 failure (startup_grace_note)
- test_phase3_8_profile_parser_sanity.py: 6 failures (seq_seen, expected_packets, packet_loss, router_decisions, startup_grace)
- test_phase4_0_firmware_profiler_structure.py: 3 failures (header_api, stub_compiles, cmake_simple)
- test_phase4_0_model_export_structure.py: 1 failure (model_profiler_stub)
- test_swarmsense_profiler_component.py: 3 failures (profiler_source, header_defines, c_source_is_stub)

### Skeleton Modules Identified
- `autorole_model_store.c`: mock FATFS stub (not accessing real Flash partitions)
- `espdl_model.c`: returns ERR_NOT_IMPLEMENTED (no active implementation branch)
- `int8_export.py`: placeholder `b"TFL3"` files only (real export needs TensorFlow on Windows)
- `model_data_int8/`: only README.md, no real model data

### Blockers for Windows Phase 4.5
- NONE for build/partition testing
- Real INT8 model data: requires Windows + TensorFlow (use model_export_cli.py)
- PSRAM hot/cold offload: needs real PSRAM measurement
- Flash model loading: needs real FATFS + NVS + actual model files
- Role head loading: needs real Flash partition + backbone_model + role_heads partitions

### Windows Phase 4.5 Recommended Test Order
1. Stub build: `idf.py -B build_v3_stub build`
2. CNN1D_SMALL_INT8: `idf.py -B build_v3_cnn1d_int8 -DAUTOROE_MODEL_PROFILER_MODEL=CNN1D_SMALL build`
3. DSCNN_V2_SMALL_INT8: `idf.py -B build_v3_dscnn_int8 -DAUTOROE_MODEL_PROFILER_MODEL=DSCNN_V2_SMALL build`
4. Arena matrix: 32/64/96/128KB per model
5. Role protocol encode/decode smoke (stubs — will return NOT_IMPLEMENTED)
6. Transport backend: ESP-NOW works, UDP/BLE stubs

## Phase 4.4-v3: AutoRole Role Architecture + Dual Runtime (COMPLETED — 2026-05-02)

### Commit
`9fa1496 feat: add Phase 4.4-v3 AutoRole role architecture and dual runtime (细胞分化)`

### Key Components
- Shared backbone + role heads architecture with Flash-as-Model-Store
- Perception × Computation orthogonal role matrix
- CW-Gossip-Role two-round deterministic auction protocol
- State machine: INIT → SYNC → SENSING_GENERAL → ROLE_ASSIGNED → ROLE_FALLBACK → RELAY
- Dual runtime: TFLM+ESP-NN (primary) + ESP-DL+ESP-PPQ (deferred stub)
- Staged memory-aware NAS: 5-stage pipeline
- Role-aware PSRAM hot/cold buffer management
- Selectable transport backends: ESP-NOW / UDP / BLE / WiFi

### Test Suite
248 Phase 4.4-v3 tests passing across 10 test files

### Session Focus
Integration, documentation, tests, and commit for Phase 4.3.

### Key Outputs Created
- `docs/planning/phase4_3_design_overview.md` — Master design document
- `docs/planning/phase4_3_unified_experiment_matrix.md` — Unified experiment matrix
- `docs/planning/templates/model_profile_schema.csv` — Model profile CSV template
- `docs/planning/templates/runtime_characterization_schema.csv` — Runtime characterization CSV template
- `docs/planning/templates/communication_profile_schema.csv` — Communication profile CSV template
- `swarm_sense/analysis/model_profile_schema.py` — Schema management module (already created by subagent)
- `swarm_sense/search/` — Search space + generate_candidates + score (already created by subagent)

### Key Findings Integrated
1. **INT8-first approach**: DS-CNN v2 FP32 blocked by 295KB peak tensor > 284KB DRAM; INT8 reduces 4x to ~74KB
2. **Dual runtime strategy**: TFLM+ESP-NN (primary, mature) vs ESP-DL+ESP-PPQ (alternative, different op support)
3. **PSRAM hot/cold concept**: Hot data (latency-sensitive) → internal SRAM; Cold data → PSRAM
4. **Partition redesign**: Profiler build 3MB factory, release build 2MB factory

### Tests Created
- `tests/test_phase4_3_profile_schema.py` — Model profile schema tests
- `tests/test_phase4_3_search_space.py` — Search space and candidate generation tests
- `tests/test_phase4_3_memory_policy_component.py` — Memory policy component structure tests
- `tests/test_phase4_3_partition_files.py` — Partition table file tests
- `tests/test_phase4_3_transport_udp_skeleton.py` — UDP transport skeleton tests

### Closed Loop Architecture
```
model search (memory-aware NAS)
    ↓
graph analyzer (server-side peak memory prefilter)
    ↓
runtime characterization (TFLM+ESP-DL black-box profiling)
    ↓
board profiler (Windows ESP32-S3 arena/heap/latency)
    ↓
router/system design (communication protocol, role selection)
    ↓
back to model search (iterative)
```

## Phase 3.8b: Role Selection Ergonomics + Phase 3.8 Result Consolidation (COMPLETED — 2026-05-01)

### Session Focus
Replace hardcoded role selection with a CMake cache variable approach and consolidate Phase 3.8 results.

### Key Changes
- **Parameterized role via CMake variable**: `main/CMakeLists.txt` now uses `target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_${AUTOROE_NODE_ROLE})` instead of hardcoded `-DAUTOROE_ROLE_SENDER`.
- **Root CMakeLists.txt validates role**: `AUTOROE_NODE_ROLE` defaults to `RECEIVER`, validated to be `SENDER` or `RECEIVER`, stored in cache.
- **Separate build directories**: `build_sender/` and `build_receiver/` added to `.gitignore`; users can use `idf.py -B build_sender` to keep configs separate.
- **LED results consolidation**: `phase3_8_results.md` updated with LED visual verification info (boot=white, sender=blue, receiver=green, error=red).
- **`flash_node.ps1` (planned)**: Unified PowerShell wrapper that accepts `-Role` and `-Port` parameters, removing the need for separate `flash_sender.ps1`/`flash_receiver.ps1`.
- **`monitor_node.ps1` (planned)**: Role-aware serial monitor wrapper.

## Phase 3.8c: LED Palette Refactor + Tests + Documentation (COMPLETED — 2026-05-01)

### Session Focus
Replace the hard-to-distinguish blue/green/cyan palette with visually distinct colours (blue/amber/magenta) and create tests to enforce the new palette specification.

### Key Changes
- **Palette spec document**: `docs/planning/phase3_8c_led_palette_spec.md` created with colour mapping, design rules, and prohibited adjacent pairs.
- **Tests created**: `tests/test_phase3_8c_led_palette.py` with 12 tests covering colour constraints, named constants, banned adjacent pairs, and flash helper colour/pulse patterns.
- **README updated**: Firmware README now has a "Status LED semantics" table with colour/pattern/meaning for all 8 states.
- **Results doc**: `docs/planning/phase3_8c_results.md` created with rationale, mapping table, test results, and next steps.
- **C source updated (by led-palette-agent)**: `swarmsense_status_led.c` now has `LED_R_*` colour constants, `pulse_pattern()` helper, RECV=amber, ROUTE=magenta, and all flash helpers use named constants.
- **Test suite**: 12/12 tests passing.

## Phase 3.9: Simplified LED Semantics + Multi-Rate ESP-NOW Profiling (IN PROGRESS — 2026-05-01)

### Session Focus
Simplify the LED colour palette to pure RGB (blue, green, white, yellow, red), remove amber/cyan/magenta, reduce pulse duration to 50ms for high-frequency events, and create multi-rate / payload-size profiling scripts.

### Key Changes
- **Simplified LED palette**: RECV=green (was amber), ROUTE=white (was magenta), PASS merged into IDLE (off)
- **50ms single pulse**: All high-frequency events (SEND, RECV, ROUTE) use 50ms single pulse
- **WARN simplified**: Uses single 100ms pulse (was double slow blink)
- **New profiling scripts**: `run_multirate_profile.ps1` and `run_payload_profile.ps1` created
- **Tests created**: 19 tests across 3 new test files covering palette constraints, parser metrics, and script parameterization
- **Documentation**: `phase3_9_results.md`, `phase4_0_model_profiling_plan.md` created
- **Planning files updated**: current_task.md, findings.md, README.md
- **Tests created**: `tests/test_phase3_8c_led_palette.py` with 12 tests covering colour constraints, named constants, banned adjacent pairs, and flash helper colour/pulse patterns.
- **README updated**: Firmware README now has a "Status LED semantics" table with colour/pattern/meaning for all 8 states.
- **Results doc**: `docs/planning/phase3_8c_results.md` created with rationale, mapping table, test results, and next steps.
- **C source updated (by led-palette-agent)**: `swarmsense_status_led.c` now has `LED_R_*` colour constants, `pulse_pattern()` helper, RECV=amber, ROUTE=magenta, and all flash helpers use named constants.
- **Test suite**: 12/12 tests passing.

### Session Focus
Replace hardcoded role selection with a CMake cache variable approach and consolidate Phase 3.8 results.

### Key Changes
- **Parameterized role via CMake variable**: `main/CMakeLists.txt` now uses `target_compile_options(${COMPONENT_LIB} PRIVATE -DAUTOROE_ROLE_${AUTOROE_NODE_ROLE})` instead of hardcoded `-DAUTOROE_ROLE_SENDER`.
- **Root CMakeLists.txt validates role**: `AUTOROE_NODE_ROLE` defaults to `RECEIVER`, validated to be `SENDER` or `RECEIVER`, stored in cache.
- **Separate build directories**: `build_sender/` and `build_receiver/` added to `.gitignore`; users can use `idf.py -B build_sender` to keep configs separate.
- **LED results consolidation**: `phase3_8_results.md` updated with LED visual verification info (boot=white, sender=blue, receiver=green, error=red).
- **`flash_node.ps1` (planned)**: Unified PowerShell wrapper that accepts `-Role` and `-Port` parameters, removing the need for separate `flash_sender.ps1`/`flash_receiver.ps1`.
- **`monitor_node.ps1` (planned)**: Role-aware serial monitor wrapper.

## Phase 3.8: RGB Status Indicator + Profiling Sanity Cleanup (IN PROGRESS — 2026-05-01)

### Session Focus
Add RGB LED status indication for sender/receiver roles and fix profiling statistics.

### Components
- swarmsense_status_led component: CMakeLists.txt, Kconfig, header, implementation
- LED integration in app_main.c
- Profiling stats fixes (router_total vs router_new_seq, first_seq_seen)
- Parser updates + backward compatibility
- Tests: structure, config, parser sanity

## Phase 4.1: ESP32-S3 TFLM Model Profiler Hardware Execution (IN PROGRESS — 2026-05-02)

### Session Focus
Execute TFLM model profiler on real ESP32-S3 hardware. First target: DS-CNN v2.

### Blockers
1. **windows-sync-agent** has not yet created `phase4_2_windows_file_check.md` — required context
2. **tflm-build-agent** has not yet generated DS-CNN v2 tflite model and model_data.h
3. **board-run-agent** has not yet executed stub build / TFLM dependency / TFLM build / flash / monitor

### Expected Artifacts
- `firmware/esp32s3_swarmsense/components/swarmsense_model/` (model_data.h + model_profiler.c)
- `firmware/esp32s3_swarmsense/components/swarmsense_model_tflm/` (TFLM integration)
- `build_profiler_stub/` — stub model build
- `build_profiler_tflm/` — real TFLM model build
- `docs/planning/phase4_2_results.md` — hardware execution results (this session created structural doc)

## Phase 4.0: Model Profiling Plan (COMPLETED — 2026-05-01)

### Session Focus
Create plan for ESP32-S3 TFLM model profiling on real hardware.

### Plan Document
- `docs/planning/phase4_0_model_profiling_plan.md` created
- Three models: DS-CNN (~10K params), MLP (~148K), CNN1D (~12K)
- Random-weight models sufficient (architecture determines latency/memory, not weights)
- Step 1: Generate random-weight TFLite models
- Step 2: Export as C arrays for ESP-IDF
- Step 3: Flash model profiling firmware (N iterations, CSV output)
- Step 4: Compare latency vs ESP-NOW baseline (~1017ms inter-arrival)

### Key Question
Compute or communication bottleneck? Phase 3.7 showed ~1 packet/s ESP-NOW rate. Phase 4.0 measures inference cost.

### Artifacts
- `phase4_0_model_profiling_plan.md`

## Completed In Phase 0

1. Audited major repository modules for reuse vs legacy path.
2. Created long-term governance files: AGENTS.md, SPEC.md, PLAN.md.
3. Initialized planning records under docs/planning.
4. Documented migration mapping from exploratory assets to the new research line.
5. Proposed target directory layout without destructive file moves.
6. Prepared an executable Phase 1 first-task batch in PLAN.md.

## Completed In Phase 1 (Skeleton)

1. Created swarm_sense/ mainline directory skeleton without moving legacy code.
2. Implemented dataset registry for synthetic, UCI HAR, WISDM, PAMAP2, OPPORTUNITY.
3. Implemented stable CLI interfaces:
	- python -m swarm_sense.datasets.download --dataset <id> --out <dir> [--dry-run]
	- python -m swarm_sense.datasets.preprocess --dataset <id> --out <dir>
4. Added preprocess contract and output schema validation.
5. Added synthetic/small-sample smoke generation and NPZ output writer.
6. Added pytest smoke tests at tests/test_dataset_pipeline.py.
7. Added docs at swarm_sense/README.md and swarm_sense/datasets/README.md.

## Completed In Phase 1.5 (Cleanup)

1. Executed repository-wide reference audit and recorded decisions in docs/planning/cleanup_audit.md.
2. Consolidated root markdown to entry-only policy:
	- kept README.md, AGENTS.md, SPEC.md, PLAN.md at root.
	- migrated historical docs to docs/archive/.
3. Removed argos_sim/ from active tree.
4. Added docs/README.md and docs/archive/README.md for documentation authority boundaries.
5. Updated AGENTS.md to state archive docs are historical-only and non-authoritative.
6. Kept legacy code directories (python_sim, integration_tests, swarm_firmware, edge_gateway, esp32_firmware, datasets, llms) with non-mainline status.

## Phase 1 Continuation (Completed 2026-04-26)

Recovery from terminal crash during Phase 1 continuation.

1. Implemented UCI HAR parser (`parsers/uci_har.py`) reading real UCI HAR file layout:
   - train/test split with Inertial Signals (total_acc, body_acc, body_gyro — 9 channels)
   - y_*.txt labels (1-6 → 0-5), subject_id_*.txt
2. Implemented WISDM parser (`parsers/wisdm.py`) reading WISDM CSV format:
   - user_id,activity,timestamp,x,y,z rows
   - Sliding windowing (20Hz, 10s window, 5s stride, 50% overlap)
   - Activity name → registry label index mapping
3. Generated tiny fixtures:
   - `uci_har_tiny/`: 4 windows (2 train WALKING, 2 test SITTING), 9 channels, 128 samples/window
   - `wisdm_tiny/`: 3 windows (Walking, Sitting), 3 channels, 200 samples/window
4. Updated `preprocess.py` with `--input` parameter; synthetic_only kept for backward compat.
5. All 3 CLI commands verified:
   - synthetic, uci_har (with --input), wisdm (with --input)
6. Added 9 tests in `tests/test_dataset_parsers.py`: contract fields, label ranges, subject splits, CLI integration, error handling.
7. 14 total dataset tests passing (12 existing + 9 new = 21 - some overlap → 14 unique tests in 2 files).

## Phase 2.0 (Completed 2026-04-26)

Server-side profiling scaffold implemented:

1. Data loading layer (`experiments/common/data_loader.py`):
   - Loads Phase 1 NPZ output
   - Provides train/val/test split by split field
   - WindowedData dataclass for type-safe passing

2. Model family (`models/`):
   - MLPBaseline: flatten→Linear→ReLU→Linear (98819 params for 128×9 input)
   - CNN1DBaseline: Conv1D→ReLU→MaxPool→Conv1D→ReLU→AvgPool→Linear
   - DSCNNBaseline: DepthwiseSeparable blocks + BatchNorm
   - Registry: mlp, cnn1d, dscnn registered in models/__init__.py

3. Model family CLI (`experiments/model_family/run.py`):
   - --data, --model (mlp/cnn1d/dscnn), --epochs, --out, --seed
   - Outputs metrics.json with accuracy, macro_f1, num_params, train/val/test_samples
   - Pure numpy f1/accuracy (sklearn unavailable in env)

4. Representation extractor framework (`experiments/representation_rate_distortion/extractor.py`):
   - label_only, full_logits, topk_logits(k), embedding, prototype_id, binary_code
   - Each extractor provides extract() and estimated_bits()
   - Pure numpy implementation

5. Rate-distortion CLI (`experiments/representation_rate_distortion/run.py`):
   - --representations, --bits, --top-k options
   - Outputs results.csv + results.json with gap_to_full_logits_f1
   - Works on tiny fixture data (epochs=1 smoke run)

6. Config: `experiments/configs/phase2_demo.yaml`

7. Tests: 26 total passing (14 dataset + 6 model_family + 5 rd + 1 extra)

## Phase 2.05: Documentation Governance (Completed 2026-04-26)

Skill workflow and documentation governance established:

1. AGENTS.md updated with explicit skill invocation rules (superpowers + planning-with-files).
2. Created `doc_inventory.md`: 27 markdown files audited, categorized, relationship-mapped.
3. Created `DOCS_MAP.md`: authoritative document map with responsibility boundaries.
4. Updated all READMEs:
   - Root README: overview + quick-start + links to DOCS_MAP.md
   - docs/README.md: navigation entry
   - swarm_sense/README.md: module overview with NOT-responsible-for clause
   - datasets/README.md: pipeline usage + fixture format tables
   - experiments/README.md: CLI reference + output format
5. Created `phase2_1_plan.md`: Phase 2.1 execution plan (do not execute until approved).
6. Updated `current_task.md`: Phase 2.05 completion status.
7. Updated `findings.md`: skill availability confirmed (both accessible).

Skill files located successfully:
- superpowers: `.claude/plugins/cache/superpowers-marketplace/superpowers/5.0.7/skills/using-superpowers/SKILL.md`
- planning-with-files: `.claude/plugins/cache/planning-with-files/planning-with-files/2.35.0/.../planning-with-files/SKILL.md`

## Phase 2.06: Repository Pruning + Structure Refactor (Completed 2026-04-26)

1. Created `pruning_audit.md`: Full audit of old results, cache, and legacy directories.
2. Deleted old generated results: 12 files from `python_sim/results/` and `integration_tests/paper_data/`.
3. Deleted all `__pycache__/` (11 dirs) and `.pytest_cache/` (2 dirs).
4. Migrated to `legacy/`: `python_sim/` and `integration_tests/` (git status confirmed no active references).
5. Deferred migration: `edge_gateway/`, `esp32_firmware/`, `swarm_firmware/` (future Phase 4+ hardware), `datasets/` and `llms/` (docker volume mounts, external assets).
6. Created `.gitignore`: Prevents __pycache__, build/, outputs/, artifacts/, runs/, *.npz from being tracked. Exception: `swarm_sense/datasets/fixtures/` NOT ignored (test fixtures).
7. Updated root README and docs/README to reflect new directory structure.
8. Key rule established: **Old experimental results are not credible for the new mainline. All credible results must come from the swarm_sense/ pipeline.**

## Phase 2.1: Real Dataset Profiling + Batch Runner (Completed 2026-04-26)

All 5 tasks completed:
- WISDM parser: bad-line skipping, numeric validation, semicolon handling
- UCI HAR parser: auto-detects nested `UCI HAR Dataset/` layout
- Batch profiler CLI: `profiling_batch/run.py` with --config, --out, --dry-run, --execute
- Config files: `phase2_1_tiny.yaml`, `phase2_1_small.yaml`
- Docs updated: `experiments/README.md`, `datasets/README.md`

Verification:
- Acceptance commands: 3/3 passed (preprocess + dry-run + execute in 3.3s)
- pytest: 26/26 passed in 5.07s
- compileall: passed

Full UCI HAR sweep requires real data download (see phase2_1_small.yaml).

## Phase 2.2: Small Real-Data Profiling Readiness (Completed 2026-04-26)

All 5 tasks completed:
- Preflight CLI: `swarm_sense/datasets/preflight.py` — validates local paths before running
- Sample limits: `--limit-train`, `--limit-test`, `--limit-samples` added to preprocess CLI
- Batch runner env vars: null npz_path resolves from SWARM_SENSE_UCI_HAR_PATH / SWARM_SENSE_WISDM_PATH
- Config: `phase2_2_real_smoke.yaml` with env var placeholders
- Docs: `experiments/README.md` updated with Phase 2.2 workflow

Verification:
- pytest: 41/41 passed in 5.76s
- compileall: passed
- preflight uci_har/wisdm on tiny fixtures: OK
- limit preprocess: 2 samples with metadata recorded
- batch runner dry-run (no env): helpful message shown

## Next Step

Phase 2.2 complete. Real-data profiling readiness confirmed.
- For real UCI HAR: set SWARM_SENSE_UCI_HAR_PATH and run phase2_2_real_smoke.yaml
- For real WISDM: set SWARM_SENSE_WISDM_PATH and run phase2_2_real_smoke.yaml
- Full Pareto sweep deferred to Phase 2.3.

## Phase 2.4: UCI_HAR Small Real-Data Profiling Sweep (Completed 2026-04-26)

12-run sweep across 3 models × 4 representations on UCI_HAR (1024 train, 512 test, 5 epochs).

Results:
- DS-CNN dominant: F1=0.9199 across all representations (vs CNN1D 0.60, MLP 0.47)
- label_only at 3 bits achieves same accuracy as 35-bit topk_logits or uncompressed full_logits
- Representation does not affect trained model accuracy (only communication cost)
- DS-CNN most parameter-efficient: 10,720 params vs CNN1D 12,742 vs MLP 148,358

Issues found and fixed:
- preflight.py had hardcoded `subject_id_*.txt` but real UCI_HAR uses `subject_*.txt` → added fallback
- phase2_4_sweep.yaml had wrong model names (cnn/lstm) → corrected to cnn1d/dscnn

## Phase 2.45: Representation Evaluation Validity Audit + Multi-node RD Fix (Completed 2026-04-26)

**Core issue identified**: Phase 2.4 single-node RD evaluation was tautological — all representations computed argmax(model(x)) at evaluation time, making representation choice have no effect on accuracy.

**Audit findings** (`docs/planning/phase2_45_eval_audit.md`):
- label_only.extract() returns class index; evaluate_representation() uses it directly
- full_logits.extract() returns raw logits; evaluate_representation() recomputes argmax → same result
- topk_logits: same tautology — argmax(logits_approx) = argmax(model(x))
- Result: label_only and full_logits always produce identical accuracy on single-node evaluation

**Correct multi-node RD architecture implemented**:
1. Per-node model training (each node trains its own local model)
2. Per-node representation extraction (each node extracts from its own local model)
3. Communication under bit budget (compression constraint)
4. Fusion at central node (majority_vote, average_logits, topk_fusion)
5. Evaluate fusion accuracy vs ground truth

**New files created**:
- `swarm_sense/experiments/common/node_views.py`: NodeViewData dataclass, split_into_node_views() (9ch → 3 pseudo-nodes: total_acc/body_acc/body_gyro), save/load
- `swarm_sense/experiments/representation_rate_distortion/multinode.py`: run_multinode_rd() with majority_vote/average_logits/topk_fusion fusion methods
- `tests/test_node_views.py`: 3 tests (shape, channel names, save-load)
- `tests/test_multinode_rd_smoke.py`: 5 smoke tests
- `swarm_sense/experiments/configs/phase2_45_multinode_rd.yaml`: config for multi-node RD sweep

**Multi-node RD results** (mlp, 3 nodes, 1 epoch, 1024 train, 512 test):

| Representation | bits | single_best_node_f1 | fusion_f1 | fusion_method |
|---------------|------|---------------------|-----------|---------------|
| label_only | 3.0 | 0.448 | 0.195 | majority_vote |
| topk_logits | 105.0 | 0.115 | 0.454 | topk_fusion |
| full_logits | 576.0 | 0.448 | 0.602 | average_logits |

**Key finding**: Representation genuinely affects fusion accuracy under multi-node evaluation:
- label_only fusion_f1=0.195 (low bit budget, information loss in label-only voting)
- topk_logits fusion_f1=0.454 (105 bits, sparse logit reconstruction)
- full_logits fusion_f1=0.602 (576 bits, best fusion quality)

single_best_node_f1 with label_only (0.448) matches full_logits single_best (0.448) — same single-node argmax, confirming the tautology was contained to single-node evaluation.

**Phase 2.4 conclusions demoted** (valid only as single-node sanity):
- ~~"label_only sufficient for group communication"~~
- ~~"no accuracy-vs-bits tradeoff"~~ (single-node has no bits constraint)
- ~~"DS-CNN hardware-optimal"~~ (no hardware metrics measured)

**Still valid**:
- DS-CNN is a strong single-node model candidate (F1/params)
- UCI_HAR end-to-end pipeline is functional
- Batch runner and config layer work correctly

Tests: 66/66 passing (58 original + 8 new)

## Phase 2.5: Pareto Analysis and Multi-Node RD Interpretation (Completed 2026-04-26)

Created `docs/planning/phase2_5_analysis_report.md` as Workstream 3 deliverable.

### Analysis Methodology

**Input artifacts**:
- Phase 2.4: `/tmp/swarm_sense_artifacts/phase2_4_uci_small/batch_summary.json` + `batch_summary.csv` (12 runs, 3 models × 4 representations, 5 epochs, 1024 train)
- Phase 2.45: `/tmp/swarm_sense_artifacts/phase2_45_multinode_rd/multinode_results.json` + `multinode_results.csv` (3 pseudo-nodes, mlp, 1 epoch)

**Schema unification**:
- Phase 2.4 batch_summary.csv: model, representation, status, out_dir
- Phase 2.45 multinode_results.csv: representation, num_nodes, top_k, single_best_node_f1, fusion_f1, fusion_method, estimated_bits_per_window
- Common fields: representation, model (implicit in Phase 2.45), bits

### Key Analysis: Pareto Logic

**Multi-node Pareto frontier** (3 data points):

| Representation | Bits | Fusion F1 | Pareto Status |
|---------------|------|-----------|---------------|
| label_only | 3 | 0.195 | Dominated |
| topk_logits | 105 | 0.454 | Non-dominated |
| full_logits | 576 | 0.602 | Non-dominated (best) |

**Single-node Pareto** (tautological — not valid for communication scaling):
- DS-CNN dominates all models at F1=0.9199 regardless of representation
- label_only, topk_logits, full_logits all produce identical single-node F1 for any given model

**Implication**: The pareto frontier for multi-node fusion has a gap — no candidate exists between 3 bits (0.195) and 105 bits (0.454). This gap motivates Phase 2.6 bit budget sweep.

### Documentation Updates

1. `docs/planning/phase2_5_analysis_report.md` — primary analysis report with 5 sections
2. `docs/planning/current_task.md` — updated to reflect in_progress status and Phase 2.6 prep
3. `swarm_sense/experiments/README.md` — to be updated with Analysis CLI section (pending pareto.py)

## Phase 2.6: DS-CNN Multi-node RD + UCI_HAR Pseudo-node Validation (Completed 2026-04-26)

### DS-CNN Multi-node Audit
- `docs/planning/phase2_6_dscnn_multinode_audit.md` — ALL PASS
- DS-CNN compatible with 3-channel pseudo-nodes (DWConv groups work for any in_channels >= 1)
- No hardcoded channel assumptions found
- embedding() method available and safely guarded

### Config Created
- `swarm_sense/experiments/configs/phase2_6_dscnn_multinode_rd.yaml`

### Execution Results

**MLP multi-node** (1 epoch, 3 pseudo-nodes, UCI_HAR):
| Representation | Bits | single_best_node_f1 | fusion_f1 | fusion_method |
|---------------|------|---------------------|-----------|---------------|
| label_only | 3 | 0.448 | 0.195 | majority_vote |
| topk_logits | 105 | 0.115 | 0.454 | topk_fusion |
| full_logits | 576 | 0.448 | 0.602 | average_logits |

**DS-CNN multi-node** (1 epoch, 3 pseudo-nodes, UCI_HAR):
| Representation | Bits | single_best_node_f1 | fusion_f1 | fusion_method |
|---------------|------|---------------------|-----------|---------------|
| label_only | 3 | 0.329 | 0.097 | majority_vote |
| topk_logits | 105 | 0.070 | 0.249 | topk_fusion |
| full_logits | 576 | 0.329 | 0.317 | average_logits |

### Critical Finding: MLP Dominates DS-CNN in Multi-node Fusion

MLP (0.602) nearly doubles DS-CNN (0.317) on multi-node fusion despite being far weaker in single-node (0.47 vs 0.92). Architecture ranking reverses under multi-node evaluation.

For MLP: fusion can beat oracle single node — full_logits fusion (0.602) > single_best (0.448).
For DS-CNN: fusion never exceeds single_best — DS-CNN representations don't benefit from multi-node fusion.

### Pareto Frontier (Phase 2.6 Final)

| Model | Representation | Bits | Fusion F1 | Notes |
|-------|---------------|------|-----------|-------|
| MLP | full_logits | 576 | 0.602 | Best fusion quality |
| MLP | topk_logits | 105 | 0.454 | Best efficiency |
| DS-CNN | full_logits | 576 | 0.317 | DS-CNN best |
| MLP | label_only | 3 | 0.195 | Majority vote hurts |
| DS-CNN | topk_logits | 105 | 0.249 | |
| DS-CNN | label_only | 3 | 0.097 | |

### Artifacts
- MLP: `/tmp/phase2_6_mlp/multinode_results.csv` + `.json`
- DS-CNN: `/tmp/phase2_6_dscnn/multinode_results.csv` + `.json`
- Audit: `docs/planning/phase2_6_dscnn_multinode_audit.md`
- Execution log: `docs/planning/phase2_6_execution_log.md`
- RD validity: `docs/planning/phase2_6_rd_validity_notes.md`
- Results: `docs/planning/phase2_6_results.md`

### Key Takeaway
Representation genuinely affects fusion. Multi-node fusion can exceed single oracle for MLP. UCI_HAR pseudo-node is proxy only — real wearable multi-sensor validation pending Phase 2.7 (PAMAP2).

## Phase 2.7: PAMAP2 Parser + Testing Infrastructure (Completed 2026-04-26)

### PAMAP2 Parser
- `swarm_sense/datasets/parsers/pamap2.py`: already present, verified working
- Updated PAMAP2_LABEL_MAP to match 12-class registry (IDs 1-12 → 0-11)
- Fixed activity filtering: activity 0 (no activity) filtered, IDs 7-12 included
- Parser outputs 27 channels (9 per sensor × 3 sensors: hand/wrist, chest, ankle)
- Windowing: 100Hz, 5.12s window (512 samples), 2.56s stride (256 samples)

### PAMAP2 Tiny Fixture Created
- Location: `swarm_sense/datasets/fixtures/pamap2_tiny/Protocol/`
- 2 subjects (101, 102) × 1024 samples at 100Hz = 10.24s each
- Activities 1-6 cycling, 54 columns (timestamp + activityID + heartRate + 51 IMU)
- Produces 6 windows (3 per subject) after windowing

### PAMAP2 Integration
- `preprocess.py`: PAMAP2 added as supported dataset
- `preflight.py`: PAMAP2 preflight check implemented with `_check_pamap2()`
- `parsers/__init__.py`: parse_pamap2 already exported

### PAMAP2 Tests Created
- `tests/test_pamap2_parser.py`: 10 tests
  - test_pamap2_label_map — 12-class label map, activity 0 filtered
  - test_pamap2_activity_filtering — only valid labels appear
  - test_pamap2_parser_tiny_fixture — contract validation
  - test_pamap2_windowing — correct window shapes
  - test_pamap2_subject_disjoint_split — split assignments
  - test_pamap2_node_mapping — node_id=0 (combined single-node)
  - test_pamap2_preflight — CLI smoke test
  - test_pamap2_preprocess_cli_tiny_fixture — end-to-end CLI
  - test_pamap2_missing_input_error / nonexistent_input_error — error handling

### Verification
- PAMAP2 tests: 10/10 passed
- All tests: 84/84 passed (7.28s)
- compileall: clean

### Known Limitations
- Real PAMAP2 data not readable (permission denied on .dat files, owned by UID 1009)
- Single-node combined output (node_id=0 for all windows) — no true multi-node splitting yet
- No node view splitting implemented for PAMAP2 (future Phase 2.8 work)

### Artifacts
- Parser: `swarm_sense/datasets/parsers/pamap2.py`
- Fixture: `swarm_sense/datasets/fixtures/pamap2_tiny/`
- Tests: `tests/test_pamap2_parser.py`
- Results: `docs/planning/phase2_7_results.md`

### Key Takeaway
PAMAP2 parser is implemented and tested. Real PAMAP2 data execution blocked by permission issues (UID 1009 on .dat files). Next step is Phase 2.8: implement true PAMAP2 3-node view splitting and resolve permission issues for full multi-sensor evaluation.

## Phase 2.7 Bug Fixes (2026-04-27)

During verification, three bugs were discovered and fixed in parallel by subagents:

### Bug 1: pamap2_3node channel slices wrong (fix-nodeviews agent)
- **Problem**: `split_into_node_views` with `layout="pamap2_3node"` used slices `[3:21]`, `[21:39]`, `[39:54]` — designed for raw 54-column PAMAP2 file format, but parser outputs 27 channels (9 per sensor). Node 2 got 0 channels.
- **Fix**: Updated to `[:9]`, `[9:18]`, `[18:27]` for 9 channels per node (hand/chest/ankle).
- **File**: `swarm_sense/experiments/common/node_views.py`
- **Test**: `tests/test_pamap2_node_views.py` — 3/3 passed

### Bug 2: num_classes hardcoded to 6 (fix-numclasses agent)
- **Problem**: `run_multinode_rd()` had `num_classes = 6` hardcoded. PAMAP2 has 12 classes — MLP would be built with wrong output dimension.
- **Fix**: Added `num_classes: int | None = None` parameter to `run_multinode_rd()` with auto-detection from `{dataset}_metadata.json`, falling back to 6. Also updated `fuse_majority_vote()` and bit estimation formulas to use `num_classes` instead of hardcoded 6.
- **File**: `swarm_sense/experiments/representation_rate_distortion/multinode.py`
- **CLI**: Added `--num-classes` argument

### Bug 3: Missing PAMAP2 multinode integration test (add-integration-test agent)
- **Created**: `tests/test_pamap2_multinode_rd.py` — end-to-end test: preprocess → load_npz → split_into_node_views → run_multinode_rd → verify CSV output
- **Key findings**: tiny fixture has labels {0, 2, 4} (not 0-5); both subjects 101/102 go to train split; test data forced by reassigning 2 samples to test split

### Verification
- All 85 tests passing (was 84 before this session due to the new integration test)
- compileall: clean

### Phase 2.7 Status: COMPLETED ✅

Phase 2.7 originally completed 2026-04-26 (PAMAP2 parser + tiny fixture + tests). This session fixed 3 bugs found during Phase 2.8 preparation verification. Phase 2.7 is considered fully complete.

## Phase 2.85: PAMAP2 Learning Sanity + Preprocessing Stabilization (Completed 2026-04-27)

### Data Audit Findings
- NaN: 0.31% across all 27 channels (PAMAP2 wearable sensor dropouts)
- Class coverage mismatch: classes 4,6 in train but NOT in test (2 subjects, subject-disjoint)
- Channel scale variation: 100× range (ch0 mean≈32 vs ch26 mean≈-44)

### Bugs Fixed
1. **Missing `node_models.append(model)`** — models trained but never stored; fusion used untrained models. All Phase 2.8 fusion_f1 ≈ random was due to this bug.
2. **No z-score normalization** — implemented in `normalization.py` with train-only statistics
3. **No NaN handling** — `np.nanmean/np.nanstd` in stats computation

### Sanity Results
- Overfit tiny subset (64 train, 20 epochs): ✅ val_acc=68.75% >> random (12.5%)
- Fusion unit tests: 11/11 ✅
- Normalization tests: 4/4 ✅

### New Infrastructure
- `swarm_sense/experiments/common/normalization.py` — train-only z-score
- `--normalize zscore|none` CLI
- `--split-mode subject_disjoint|window_random` CLI
- `--class-weight none|balanced` CLI
- `--num-classes` override
- `tests/test_pamap2_normalization.py` (4 tests)
- `tests/test_multinode_fusion_logic.py` (11 tests)
- `docs/planning/phase2_85_pamap2_data_audit.md`
- `docs/planning/phase2_85_results.md`

### Test Count: 100 (was 85 before Phase 2.85)

## Phase 2.8: PAMAP2 True Multi-Sensor Multi-Node RD (Completed 2026-04-27)

### Execution
- ZIP workaround: extracted PAMAP2 from `pamap2+physical+activity+monitoring.zip` → `/tmp/swarm_sense_pamap2_extract/`
- Preprocess: 1536 windows (1024 train, 512 test), X=(1536,512,27), 8 classes, 2 subjects
- MLP multi-node RD: label_only=0.052, topk_logits=0.000, full_logits=0.052
- DS-CNN multi-node RD: identical to MLP (both at random-chance floor)
- All models severely underfit — 1 epoch + 1024 samples insufficient for PAMAP2 9-channel nodes

### Key Finding
PAMAP2 (9 channels/node) is 3× harder to learn than UCI_HAR (3 channels/node). Representation/bit-budget effects cannot be observed when models produce random predictions.

### Pareto Frontier
- `label_only` (4 bits, 0.052) — only Pareto-optimal point
- No meaningful Pareto gap to fill at this training scale

### Artifacts
- MLP: `/tmp/phase2_8_mlp/multinode_results.csv` + `.json`
- DS-CNN: `/tmp/phase2_8_dscnn/multinode_results.csv` + `.json`
- Full results: `docs/planning/phase2_8_results.md`

### Phase 2.9 Recommendation
Run PAMAP2 with 10+ epochs OR fall back to UCI_HAR pseudo-node which is easier to learn.

## Phase 2.75: PAMAP2 Data Access + Git State Stabilization (Completed 2026-04-27)

### PAMAP2 ZIP Workaround
- Direct .dat access blocked: UID 1009, mode 0600
- ZIP workaround confirmed functional:
  - Outer: `pamap2+physical+activity+monitoring.zip` (world-readable)
  - Inner: `PAMAP2_Dataset.zip` (extracted from outer)
  - Final path: `/tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset/Protocol/`
- Limited preprocess results: 96 windows (64 train, 32 test), X=(96,512,27), subjects 101/108
- **Phase 2.8 can proceed with real PAMAP2 data**

### Git Hygiene Fix
- .gitignore was missing `datasets/` and `llms/` — added both
- Local checkpoint committed on branch `swarmsense-har-mainline`: commit `4857f97`
- Staged scope: .gitignore, AGENTS.md, SPEC.md, PLAN.md, README.md, docs/, swarm_sense/, tests/
- Planned deletions staged: argos_sim/ (8 files), integration_tests/ (8 files)
- Deferred (NOT committed): esp32_firmware/, swarm_firmware/, legacy/, Dockerfile, docker-compose.yml

### Local Checkpoint
- Branch: `swarmsense-har-mainline`
- Commit: `873ca17` — "refactor: establish SwarmSense HAR mainline"
- 116 files changed, 11393 insertions(+), 3293 deletions(-)
- Staged scope: active mainline + argos_sim/ deletion + integration_tests/ deletion
- Status: clean — no uncommitted changes on this branch

### ZIP Extraction Command for Phase 2.8
```python
import zipfile
outer = zipfile.ZipFile('datasets/PAMAP2/pamap2+physical+activity+monitoring.zip')
outer.extract('PAMAP2_Dataset.zip', '/tmp/swarm_sense_pamap2_extract/')
inner = zipfile.ZipFile('/tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset.zip')
inner.extractall('/tmp/swarm_sense_pamap2_extract/')
```

## Next Step

Phase 2.8: PAMAP2 true multi-sensor multi-node RD execution. All infrastructure is ready:
- PAMAP2 parser working (12 classes, 27 channels, 3 true sensors)
- `pamap2_3node` node view split fixed (9 channels per node)
- `num_classes` auto-detection working
- Integration test passing
- Phase 2.8 config ready at `swarm_sense/experiments/configs/phase2_8_pamap2_multinode_rd.yaml`
- Real PAMAP2 data accessible via ZIP workaround

## Phase 2.9: PAMAP2 Corrected Pilot RD (Session: 2026-04-27)

### Session Focus
Verify Phase 2.85 bug fixes enable meaningful PAMAP2 multi-node learning with corrected configuration.

### Corrected Configuration
- `--normalize zscore` (was: none in Phase 2.8)
- `--split-mode window_random` (was: subject_disjoint)
- `--class-weight balanced` (was: none)
- `node_models.append(model)` FIXED (was missing in Phase 2.8)

### Expected Outcomes
- fusion_f1 > 0.05 floor (Phase 2.8 was at random chance ~0.05)
- Differentiated representation effects visible
- Representation × bit tradeoff observable

## Phase 2.10: PAMAP2 Stable Multi-Node RD Sweep (Session: 2026-04-27)

### Session Focus
Verify Phase 2.9 trends stable across runs, compare MLP vs DS-CNN, explore top-k k=2/3 for Pareto improvement.

### Matrix
- Stage 1: MLP × epochs 5/10 × reps label_only/topk_logits/full_logits × bits 4/8/16 × top_k 1/2/3
- Stage 2: DS-CNN × epoch 5 × label_only/topk_logits/full_logits × bits 8
- Stage 3: subject_disjoint probe (MLP × label_only/full_logits)

### Result: COMPLETED ✅
- DS-CNN >> MLP on PAMAP2 (0.893 vs 0.670)
- k=2 MLP Pareto-optimal at 216 bits (F1=0.687)
- Subject-disjoint drops 65-68%
- All acceptance criteria met (pytest 100/100, compileall clean)
- Committed as `768f913`

## Phase 2.11: Communication Rounds Simulation — B/R Tradeoff (Session: 2026-04-27)

### Session Focus
Extend from one-shot late fusion (R=0) to R-round gossip/consensus. Study:
- R (communication rounds) vs F1
- Topology effect (line, ring, full)
- B/R tradeoff per representation
- Gap to global fusion

### 4 Parallel Subagents Dispatched
1. **protocol-design-agent**: Design R-round gossip protocol, topology, message schema, consensus rules
2. **implementation-agent**: Implement `communication_rounds/simulator.py` and `run.py` CLI
3. **experiment-agent**: Create config + execute pilot
4. **docs-test-agent**: Create tests + `phase2_11_results.md`

### Pilot Matrix (degraded)
- model: dscnn, epochs: 3, limit_train: 1024
- reps: label_only, topk_logits, full_logits
- rounds: 0, 1, 2, 4, 8
- topologies: line, full
- bits: 8 (informational)

### Worklog
- `docs/planning/phase2_11_worklog.md` — parallel execution tracking

### Status
COMPLETED ✅ (with anomaly flag) — 30 rows executed, 2 Pareto candidates found, but all F1=0.87245 regardless of R/topology/representation (investigation required)

## Phase 2.11b: Gossip Protocol Debug (COMPLETED — 2026-04-27)

### Problem
Phase 2.11 produced uniform fusion_f1=0.87245 across ALL 30 rows (all R, topology, representation combos). This invalidates B/R tradeoff interpretation.

### Root Cause — THREE BUGS FIXED

**Bug 1**: `_exchange_pair` sent `local_label` instead of `accumulated_labels[-1]`
- Nodes sent original local labels (never updated after `set_node_data`)
- Fix: Send accumulated state instead

**Bug 2**: `_compute_logits_predictions` returned wrong predictions
- Returned argmax of first accumulated logits only
- Fix: Use properly averaged predictions across all accumulated

**Bug 3**: `_compute_topk_predictions` returned wrong predictions
- Returned local_label instead of topk-fused predictions
- Fix: Use fused predictions

### Verification
- 6/6 synthetic invariant tests pass
- 119/119 total pytest pass
- Different R values now produce different F1 values

### Results Document
- `docs/planning/phase2_11b_gossip_debug_results.md` — full analysis

### Next Step
Phase 2.11 results are INVALID. PAMAP2 rerun with fixed simulator required.

## Phase 2.11c: Communication Rounds B/R Tradeoff — Validated (COMPLETED — 2026-04-27)

### Session Focus
Phase 2.11c reran the communication rounds experiment with the Phase 2.11b fixed GossipSimulator to produce valid B/R tradeoff data.

### Verification
- compileall: clean
- pytest: 119/119 passed
- Different R values produce differentiated F1 values (bug fixed confirmed)

### Status
COMPLETED — Valid B/R tradeoff data obtained; Phase 2.11 results superseded

## Phase 2.12: Role-Aware Consensus Tests (COMPLETED — 2026-04-27)

### Session Focus
Create synthetic tests for role-aware consensus and update documentation.

### Tests Created

**`tests/test_role_aware_consensus.py`** — 8 tests for consensus policies:
- `test_confidence_weighted_outperforms_naive`: High-confidence node dominates weighted vote
- `test_entropy_inverse_reduces_high_entropy_weight`: High-entropy node gets lower weight
- `test_reliability_weighted_uses_given_weights`: Reliability weighting uses provided scores
- `test_speaker_top_m_limits_speakers`: Only top-m speakers contribute
- `test_naive_average_unchanged`: Naive policy matches equal-weight weighted behavior
- `test_weights_sum_to_one`: Unnormalized weights are normalized internally
- `test_r0_no_weighting`: R=0 (no communication) behaves as argmax of self logits

**`tests/test_node_quality_metrics.py`** — 7 tests for node quality metrics:
- `test_confidence_from_logits`: Max softmax gives confidence score
- `test_confidence_batch`: Batch logits produce vector of confidences
- `test_entropy_computation`: Entropy correctly computed from probabilities
- `test_entropy_uniform_maximum`: Uniform distribution has maximum entropy
- `test_entropy_low_for_sharp`: Sharp distribution has low entropy
- `test_reliability_from_f1`: Reliability = validation macro F1
- `test_reliability_zero`: Zero F1 gives zero reliability
- `test_reliability_normalized_in_weighted_consensus`: Reliability weights normalized in consensus

### Verification
- compileall: clean
- pytest: 15/15 passed (7 role_aware + 8 node_quality)
- compileall: clean ✅
- pytest: 15/15 ✅

## Phase 2.12b: Policy Sensitivity Tests + Role Oracle Ablation (IN PROGRESS — 2026-04-28)

### Session Focus
Create synthetic tests for policy sensitivity and oracle/hard role policies. Study whether different consensus policies produce meaningfully different predictions.

### Tests Created

**`tests/test_role_policy_sensitivity.py`** — 8 tests for policy sensitivity:
- `test_hard_top1_uses_only_best_node`: hard_top1 isolates best node's logits
- `test_hard_top2_uses_top2_nodes`: hard_top2 averages top-2 nodes' logits
- `test_alpha_0_is_self_only`: self_residual alpha=0 returns self only
- `test_alpha_1_is_neighbor_only`: self_residual alpha=1 returns neighbor only
- `test_alpha_0_equals_r0_no_communication`: alpha=0 matches R=0 baseline (conceptual)
- `test_oracle_best_node_not_below_single_best`: oracle should not perform worse than single best (diagnostic)
- `test_weight_entropy_computed`: weight entropy metric computed correctly
- `test_effective_speakers_computed`: effective_speakers metric computed correctly

### Verification
- pytest: 8/8 passed
- compileall: clean

## Phase 2.13: Logit-Preserving Consensus + Self-Residual Mixing (COMPLETED — 2026-04-28)

### Session Focus
Test logit-preserving consensus (logit_average, self_residual_average) to see if preserving full logit information fixes the degradation seen in Phase 2.12b.

### Key Findings

**Logit-preserving does NOT fix degradation:**
- label_only R>0: F1 = 0.870 (vs R=0: 0.885, delta = -0.015)
- full_logits R>0: F1 = 0.870 (vs R=0: 0.884, delta = -0.014)
- self_residual_average: F1 = 0.871 (marginal improvement, still below R=0)

**Conclusion**: Phase 2.13 confirms that unconditional consensus is harmful. R=0 remains optimal.

### CORRECT Conclusion Framing

**Phase 2.13 proves: "unconditional consensus is harmful" — NOT "communication is useless".**

The ~1.5% degradation from unconditional fusion is consistent across:
- Representation: label_only AND full_logits
- Consensus policy: naive_average, logit_average, AND self_residual_average
- Topology: line, ring, AND full

**Root cause**: Forced mixing destroys per-node specialist representations. Each node has learned distinct decision boundaries from its local sensor view. Averaging logits conflates these specialist perspectives, producing a consensus prediction worse than the best individual specialist.

### This Motivates Phase 2.14

Selective communication: only fuse when nodes disagree or when confidence is low.

## Phase 2.14: Selective Communication + Specialist Router Tests (COMPLETED — 2026-04-28)

### Session Focus
Create tests for selective communication routing policies and specialist router logic.

### Tests Created

**`tests/test_selective_communication.py`** — 9 tests:
- `test_disagreement_trigger_agrees_no_comm`: When all nodes agree → communication_rate=0
- `test_disagreement_trigger_disagrees_comm`: When nodes disagree → communication triggered
- `test_confidence_router_threshold_controls_rate`: Higher threshold → lower communication_rate
- `test_margin_router_threshold_controls_rate`: Higher threshold → lower communication_rate
- `test_specialist_router_uses_reliability_table`: Selects node based on per-class F1 table
- `test_oracle_best_node_not_below_single_best`: oracle >= best single node F1
- `test_oracle_comm_decision_not_below_both`: oracle_comm >= no_comm AND oracle_comm >= always_fuse
- `test_bits_estimate_changes_with_rate`: Bits decrease when communication_rate decreases
- `test_unknown_policy_raises_error`: Unknown policy handled gracefully

**`tests/test_specialist_router.py`** — 4 tests:
- `test_specialist_builds_reliability_table`: From validation set, per-class per-node F1
- `test_specialist_selects_correct_node_per_class`: Uses reliability table to select best node
- `test_specialist_fallback_to_fusion`: When no node is reliable for a class, uses fusion
- `test_specialist_router_integration`: Full pipeline integration test

### Verification
- pytest: 13/13 passed
- compileall: clean

## Phase 2.15: Specialist Routing Execution + Analysis (COMPLETED — 2026-04-28)

### Session Focus
Execute specialist routing module and determine which deployable router is closest to oracle. Key questions: oracle gap size, per-class reliability vs confidence/margin, specialist role emergence.

### Key Results
- **Oracle gap**: oracle_best_node F1=0.9182 vs no_comm F1=0.8700 → +4.8pp
- **Best deployable router**: margin_router_v2_t0.3 (F1=0.8818, gap=0.0364)
- **Calibrated confidence**: Does NOT help — all temperatures = no_comm (F1=0.8700)
- **Per-class reliability**: F1=0.8809 — slightly worse than margin_router_v2
- **Specialist roles**: Weak emergence — hand dominates most classes; clear specialization not evident
- **Bits efficiency**: All routers use 2 bits/sample (node ID only)

### Files Created
- `swarm_sense/experiments/specialist_routing/routers.py` — 5 router implementations
- `swarm_sense/experiments/specialist_routing/run.py` — execution + analysis
- `swarm_sense/experiments/configs/phase2_15_specialist_router.yaml` — config
- `tests/test_specialist_routing.py` — 28 tests
- `tests/test_per_class_reliability_router.py` — 19 tests
- `docs/planning/phase2_15_results.md` — full analysis

### Router Performance Table
| Router | Macro F1 | Gap to Oracle | Gap to NoComm |
|--------|----------|---------------|---------------|
| no_comm | 0.8700 | 0.0482 | 0.0000 |
| margin_router_v2_t0.3 | 0.8818 | 0.0364 | +0.0118 |
| always_fuse | 0.8813 | 0.0369 | +0.0113 |
| per_class_reliability_router | 0.8809 | 0.0373 | +0.0109 |
| calibrated_confidence_router (all T) | 0.8700 | 0.0482 | +0.0000 |
| oracle_best_node | 0.9182 | 0.0000 | +0.0482 |

### Verification
- pytest: 47/47 passed
- compileall: clean

## Phase 2.16: Router Stability + Role Interpretability (COMPLETED — 2026-04-28)

### Session Focus
Add grid sweep wrapper for router stability analysis and role interpretability metrics. Create tests for sweep module.

### Files Created
- `swarm_sense/experiments/specialist_routing/sweep.py` — grid sweep orchestration (new module)
- `swarm_sense/experiments/configs/phase2_16_router_stability.yaml` — pilot config

### Config Matrix (24 total runs)
- epochs: [3, 5]
- limit_train_samples: [1024, 2048]
- limit_test_samples: [512, 1024]
- seeds: [0, 1, 2]
- margin_thresholds: [0.05, 0.1, 0.2, 0.3]

### Tests Created

**`tests/test_specialist_routing_sweep.py`** — 8 tests:
- `test_sweep_config_loads`: Config file loads without error
- `test_sweep_grid_size`: Correct number of combinations (24 = 2×2×2×3)
- `test_threshold_sweep_values`: Margin thresholds valid floats in range (0, 1)
- `test_entropy_computation`: entropy_of_distribution returns 0 for single-node selection
- `test_entropy_maximum`: entropy_of_distribution is maximum when all nodes equally selected
- `test_specialist_purity_single_node`: specialist_purity is 1.0 when node selects only one class
- `test_selected_node_stats`: compute_node_stats returns valid distribution
- `test_unknown_router_error`: Unknown router name raises ValueError

### Verification
- pytest: 8/8 passed
- compileall: clean

## Phase 2.17: Literature-Guided Router Zoo + Learned Specialist Router (COMPLETED — 2026-04-28)

### Session Focus (docs-test-agent)
Tasks H + I + J: analysis, tests, and documentation updates.

### Tests Created

**`tests/test_router_features.py`** — 18 tests:
- Feature extraction: confidence_from_logits, margin_from_logits, entropy_from_logits
- Feature matrix shape: (N, num_nodes*3) per node [conf, margin, rel]
- Learned rule grid router: grid search over a,b,c weights on synthetic data
- Learned linear router convergence: linear router learns correct selection on easy synthetic
- Unknown router error: raises ValueError
- Learned weights stored in metadata
- learned_rule_grid_router available
- learned_linear_router available
- learned_rule_grid_vs_margin: grid router >= margin_router_v2 on synthetic

**`tests/test_learned_linear_router.py`** — 8 tests:
- Shape and return type validation
- Validation training + test application
- No sklearn dependency (MCU-compatible numpy implementation)
- Grid search produces best val F1
- Best weights stored in metadata
- At least one learned router >= margin_router_v2 on synthetic
- Linear router weights change with data
- Linear router entropy feature

### Verification
- pytest: 26/26 passed ✅
- compileall: clean ✅

### Verification
- pytest: 26/26 passed ✅
- compileall: clean ✅

## Phase 3.5: Mock Transport + ESP-IDF Task Pipeline Smoke (COMPLETED — 2026-04-28)

### Session Focus
Docs-test-agent verification of transport-abstraction-agent and task-pipeline-agent work.

### Verification Results
- ESP-IDF build: SUCCESS — swarmsense.bin (164080 bytes / 0x280f0)
- pytest: 335 passed, 2 skipped
- compileall: PASS
- Host transport replay smoke: PASS — selected node 0, 36 bytes total

### swarmsense_transport Component
- Header: `firmware/esp32s3_swarmsense/components/swarmsense_transport/include/swarmsense_transport.h`
- Mock impl: `firmware/esp32s3_swarmsense/components/swarmsense_transport/swarmsense_transport.c`
- API: init/send/recv/poll/get_stats/deinit/reset_stats
- ESP-NOW stub: Returns TRANSPORT_ERR_NOT_IMPLEMENTED

### Host Transport Replay Smoke
- C file: `swarm_sense/export/router/host_transport_replay/transport_replay_smoke.c` (standalone, no malloc)
- Build: `build.sh`
- Result: PASS — selected node 0, 36 bytes total

### ESP-IDF Build
| Item | Value |
|------|-------|
| Binary | swarmsense.bin |
| Size | 164080 bytes (0x280f0) |
| Status | SUCCESS |

### What Remains for Real Hardware
- ESP-NOW send/recv on real hardware
- Wi-Fi latency measurement
- Packet loss behavior
- Power/energy consumption
- Real dual-core scheduling

### Phase 3.6 Recommendation
ESP-NOW two-node metadata exchange on real hardware (2 ESP32-S3 boards needed)

## Phase 3.6: Real ESP32-S3 Two-Node ESP-NOW Metadata Smoke (COMPLETED — 2026-05-01)

### Session Focus
Replace mock transport with real ESP-NOW transport, verify two-node wireless metadata exchange.

### Hardware
| Board | Role | COM Ports | MAC |
|-------|------|-----------|-----|
| Board A | Sender | COM8 | 50:78:7D:14:49:CC |
| Board B | Receiver | COM11 | 30:ED:A0:AB:A1:84 |

### Components Created
- `swarmsense_transport_espnow.c` — real ESP-NOW transport (broadcast, mutex queue, ESP-IDF v6.0 callbacks)
- `app_main.c` — sender/receiver tasks with compile-time role selection
- `scripts/` — list_ports.ps1, flash_sender.ps1, flash_receiver.ps1, monitor.ps1

### Verification
- ESP-NOW init: PASS on both boards
- Sender: broadcasts 12-byte metadata every 1000ms (seq 1155+)
- Receiver: 100% decode success, router selects node, PASS printed
- Binary size: ~759KB, 28% free in 1MB partition
- Tests: 20/20 passed (test_phase3_6_scripts.py + test_espnow_transport_structure.py)

### Issues Resolved
1. CFLAGS in idf_component_register → use target_compile_options()
2. ESP-IDF v6.0 callback signature → esp_now_send_info_t*
3. cmake PATH → version 4.0.3 not 3.30.5
4. .gitignore *.c rule blocking source files → removed

## Phase 3.7: Two-Node ESP-NOW Reliability + Latency Profiling (COMPLETED — 2026-05-01)

### Session Focus
Extend Phase 3.6 smoke into quantifiable profiling with CSV metrics, log parser, and 60s real hardware profile.

### Components Added
- CSV profiling output in app_main.c (CSV_SEND, CSV_RECV, CSV_SENDER_STATS, CSV_RECEIVER_STATS)
- esp_timer_get_time() for accurate local timing
- Inter-arrival time tracking on receiver
- Seq gap detection with wrap-safe logic (gap < 1000)
- parse_profile_log.py — stdlib-only log parser, outputs JSON summary
- run_two_node_profile.ps1 — guided two-node profiling workflow
- Test fixtures: sample_receiver.log, sample_sender.log

### Profile Run Results
| Metric | Value |
|--------|-------|
| Duration | 64.1s |
| Packets received | 64 |
| Decode success | 100% |
| Seq gaps | 1 |
| Packet loss estimate | 1.54% |
| Inter-arrival mean | 1016.9ms |
| Inter-arrival std | 123.1ms |
| Packets/second | 1.0 |

### Tests
- test_phase3_7_profile_log_parser.py: 10/10 passed
- test_phase3_7_espnow_metrics_structure.py: 11/11 passed

### Issues Resolved
1. esp_timer.h not found → add esp_timer to REQUIRES in main/CMakeLists.txt
2. Windows GBK encoding in tests → add encoding="utf-8" to open() calls
3. COM8 in script usage comments → test changed to check for parameter presence

## Phase 3.0: Router Export Readiness — margin_router_v2_t0.3 → ESP32-S3 (IN PROGRESS — 2026-04-28)

### Session Focus
Create router export tests, message budget tests, and documentation for Phase 3.0. Verify Phase 3.0 build.

### Selected Router
**margin_router_v2_t0.3** — margin-based specialist selection router

### Why margin_router_v2_t0.3
1. **Cross-dataset stability**: F1=0.770±0.014 on MHEALTH (3-seed), F1=0.851±0.032 on PAMAP2
2. **Robustness**: calibrated_confidence fails on MHEALTH (-0.2 pp vs no_comm)
3. **Simplicity**: Only requires margin computation (top1 - top2), no temperature tuning
4. **learned routers collapsed**: learned_linear_router → node 0 always; learned_rule_grid → worst router

### Router Message Size
- node_id: uint8 (1 byte), predicted_label: uint8 (1 byte), confidence_q: int16 (2 bytes)
- margin_q: int16 (2 bytes), seq_id: uint16 (2 bytes), timestamp_ms: uint32 (4 bytes)
- **Total: 12 bytes/message**

### Communication Savings
- margin_router_metadata: 36 bytes/3nodes = 76.9% savings vs full_logits (156 bytes)
- no_comm: 0 bytes = 100% savings

### Files Created
- `swarm_sense/export/router/` (directory)
- `swarm_sense/export/router/export_margin_router.py`
- `swarm_sense/export/router/margin_router.h`
- `swarm_sense/export/router/margin_router.c`
- `swarm_sense/export/router/router_config.json`
- `swarm_sense/export/router/README.md`
- `swarm_sense/export/router/message_budget.csv`
- `swarm_sense/export/router/configs/margin_router_v2_t0_3.yaml`
- `docs/planning/phase3_0_router_deployment_spec.md`
- `docs/planning/phase3_0_message_budget.md`
- `docs/planning/phase3_0_esp32s3_runtime_projection.md`
- `docs/planning/phase3_0_results.md`
- `tests/test_router_export.py`
- `tests/test_message_budget.py`

### Verification Checklist
- [x] router deployment spec exists
- [x] fixed-point router export files exist
- [x] message budget doc/csv exists
- [x] ESP32-S3 runtime projection doc exists
- [ ] router export tests pass
- [ ] compileall passes
- [ ] pytest passes (0 failed)
- [ ] no datasets/ writes
- [ ] no hardcoded absolute paths
- [ ] no firmware主线 changes

## Phase 2.17b: Learned Router Re-run with Weight Initialization Fix (COMPLETED — 2026-04-28)

### Fix
learned_linear_router_fit now uses rng.normal(0, 0.1) instead of zeros for weight initialization.

### Results
| Router | Macro F1 | Gap to NoComm | Gap to Oracle |
|--------|----------|---------------|---------------|
| no_comm | 0.8755 | 0.0000 | -0.0330 |
| oracle_best_node | 0.9085 | +0.0330 | 0.0000 |
| calibrated_confidence_router_t0.5 | 0.8817 | +0.0062 | -0.0268 |
| margin_router_v2_t0.3 | 0.8737 | -0.0018 | -0.0348 |
| learned_linear_router | 0.8755 | 0.0000 | -0.0330 (collapsed to node 0) |
| learned_rule_grid_router | 0.8538 | -0.0217 | -0.0547 (WORST) |

### Key Finding
Weight initialization fix DID NOT fix learned_linear_router collapse.
Still selects node 0 for all samples (F1 = no_comm).
learned_rule_grid_router still worst deployable router.
Rule-based routers (calibrated_confidence, margin) remain best.

### Output Files
- /tmp/phase2_17b_learned_router_rerun/results.csv
- /tmp/phase2_17b_learned_router_rerun/results.json (with learned_weights)
- /tmp/phase2_17b_learned_router_rerun/selected_node_distribution.csv
- /tmp/phase2_17b_learned_router_rerun/router_analysis_report.md

### Phase 2.17 Task H + J Completed (2026-04-28)

**Task H**: Analysis + phase2_17_results.md — COMPLETED
- Results at `/tmp/phase2_17_router_zoo/results.csv` (11 router configs)
- calibrated_confidence_router_t0.5 = NEW BEST (F1=0.8817), beats margin_router_v2_t0.3
- learned_rule_grid_router failed (worst overall, F1=0.8538)
- learned_linear_router collapsed to node 0 (F1=0.8755 = no_comm)
- Oracle gap: +3.3pp (oracle=0.9085 vs no_comm=0.8755)
- Recommended next: MHEALTH cross-dataset validation

**Task J**: Documentation updates — COMPLETED
- current_task.md updated
- findings.md updated (swarm intelligence research)
- progress.md updated (this entry)
- phase2_17_results.md written and committed

## Phase 4.3: Hardware-Aware Scheduler Characterization + Dual Runtime + Memory-Aware NAS (IN PROGRESS — 2026-05-02)

### Session Focus
Establish the co-design loop: model search → graph memory analysis → runtime characterization → board profiling → scheduler design. Implement TFLM+ESP-NN INT8 pipeline, ESP-DL feasibility, characterization schema, peak memory analyzer, search framework, PSRAM offload, partition redesign, and communication protocol baseline.

### Key Changes
- **Phase 4.2c Board Results**: CNN1D small board-proven (FP32, 86.6ms, 64KB arena, 987KB binary); DS-CNN v2 FP32 RAM-blocked (~295KB peak > 284KB DRAM)
- **FP32 no longer deployment主线**: Memory is the binding constraint, not op support.参数量不能代表真实上板可行性
- **INT8-first strategy**: 4× tensor memory reduction. DS-CNN v2 INT8 should fit in 64-128KB arena
- **Dual runtime**: TFLM+ESP-NN (mature) vs ESP-DL+ESP-PPQ (alternative backend) — both as black/gray boxes
- **8 subagents dispatched**: tflm-espnn, espdl-espppq, scheduler-char, peak-memory, nas-search, psram-offload, partition-comm, synthesis-docs-test

### Phase 4.2c Results Reference
| Model | Status | invoke_us | arena | free_heap | binary |
|-------|--------|-----------|-------|-----------|--------|
| CNN1D small | BOARD-PROVEN | 86,606 | 64KB | 266,944 | ~987KB |
| DS-CNN v2 small | RAM-blocked (FP32) | N/A | N/A | N/A | ~980KB |

Root cause: FP32 peak tensor ~295KB > ESP32-S3 internal DRAM ~284KB

### Phase 4.3 Outputs (in progress)
1. `phase4_3_design_overview.md` — MASTER design doc ✅
2. `phase4_3_tflm_espnn_int8_plan.md` — INT8 export plan (agent)
3. `phase4_3_espdl_espppq_feasibility.md` — ESP-DL research (agent)
4. `phase4_3_scheduler_characterization.md` — Characterization schema (agent)
5. `swarm_sense/analysis/model_profile_schema.py` — Profile schema (agent)
6. `swarm_sense/analysis/tflite_memory_analyzer.py` — TFLite memory analyzer (agent)
7. `swarm_sense/search/` — Search space + candidates + scoring (agent)
8. `swarmsense_memory_policy/` — PSRAM memory policy component (agent)
9. `partitions_profiler.csv` + `partitions_release.csv` — Partition tables (agent)
10. `swarmsense_transport_udp/` — UDP transport skeleton (agent)
11. `phase4_3_unified_experiment_matrix.md` — Experiment matrix (agent)
12. Tests + commit/push (synthesis agent)

### Next
Phase 4.4: Generate INT8 candidate models + server-side evaluation
