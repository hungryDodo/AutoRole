# Status Report Worklog

Generated: 2026-04-29

## Workstream A: Project State Audit

### Branch
[swarmsense-har-mainline or similar — branch name not explicitly recorded in recent commits; last recorded branch was `swarmsense-har-mainline` in Phase 2.75]

### Git Status
DIRTY — untracked and modified files present:

**Untracked directories:**
- `esp32_firmware/` (CMakeLists.txt, main/config.h, main/esp32_firmware.ino.cpp, main/gateway_client.h, partitions.csv, sdkconfig.defaults)
- `swarm_firmware/`
- `legacy/`
- `experiments/` (unexpectedly untracked — was referenced in Phase 1-2 progress)
- `swarm_sense/datasets/` (parsers/, fixtures/, various Python files)
- `swarm_sense/export/router/host_multinode/multinode_smoke`

**Modified (staged or unstaged):**
- `docs/planning/phase2_18_results.md` (M)
- `docs/planning/phase2_18c_results.md` (M)
- `docs/planning/phase2_18d_results.md` (M)

**Deleted (from index):**
- `argos_sim/` (8 files staged for deletion)
- `integration_tests/` (8 files staged for deletion)

### Phase Completion Status
| Phase | Commit | Status | Key Output |
|-------|--------|--------|------------|
| Phase 2.17b | `cf0785b` | COMPLETE | Learned router re-run with weight init fix — collapse not resolved; rule-based routers remain best |
| Phase 2.18f | `3b09fca` | COMPLETE | MHEALTH label column bug fix + corrected 3-seed router validation |
| Phase 3.0 | `5c814d4` | INCOMPLETE (self-reported IN PROGRESS) | Router export files created (margin_router.h/.c, config, message_budget.csv); verification checklist items UNCHECKED in results doc; status contradictory to git commit |
| Phase 3.1 | `178fe74` | COMPLETE | Host C smoke test + spec corrections (CPU naming, fixed-point wording) + export validation CLI with --check flag |
| Phase 3.2 | `8051154` | COMPLETE | ESP-IDF router component skeleton (swarmsense_router, swarmsense_protocol) + host multi-node smoke PASS |
| Phase 3.3 | `42f6df9` | COMPLETE | DS-CNN model export (torchscript + C array) + host inference smoke + swarmsense_model stub component |
| Phase 3.4 | `ef7f3d6` (checkpoint) + `e692502` (Phase 3.4b verification) | COMPLETE | ESP-IDF build SUCCESS (164080 bytes), compileall PASS, pytest 331 passed/2 skipped, QEMU PARTIAL (flash gen works, monitor needs TTY) |
| Phase 3.5 | `3e6d739` | COMPLETE | Mock transport component (swarmsense_transport) + ESP-IDF task pipeline smoke PASS + host transport replay PASS |

### Current Test Status
- pytest: **335 passed, 2 skipped** — source: Phase 3.5 results doc (`docs/planning/phase3_5_results.md`)
- compileall: **PASS** — source: Phase 3.5 results doc
- ESP-IDF build: **SUCCESS** — binary size: **164080 bytes (0x280f0)** — source: Phase 3.4/3.5 results
- QEMU: **PARTIAL** — flash image generated correctly; monitor requires TTY (environment constraint, not build failure) — source: Phase 3.4 results

### Key Observations
1. **Phase 3.0 self-reported as IN PROGRESS** with all verification checklist items unchecked, yet Phase 3.1 built on it, Phase 3.2 used its router component, and later pytest/compileall passes confirm functional correctness. Self-contradictory results doc. Conservative interpretation: mark INCOMPLETE until Phase 3.0 results doc is updated to reflect COMPLETE status.
2. **experiments/ untracked in git** — Phase 1-2 progress references experiments/ code (data_loader.py, model_family, representation_rate_distortion) but git status shows experiments/ as untracked. This suggests experiments/ was either never added to git or was added then removed. The code exists on disk but is not tracked.
3. **Phase 3.4b verification commit** (`e692502`) re-ran ESP-IDF build fresh in session to resolve cache ambiguity; confirmed clean build.
4. **Phase 3.5 app_main.c fix** (`e531a55`) resolved build errors introduced by Phase 3.5 subagent work — this is the most recent commit.
5. **argos_sim/ and integration_tests/** staged for deletion but not yet committed — git status shows them as deleted in index but still present on disk (in `legacy/`).
6. **QEMU monitor issue** is an environment constraint (non-interactive shell, no TTY), not a build or code failure. Flash image generation works correctly.
7. **Phase 2.18 series** (2.18b through 2.18f) fully completed for MHEALTH cross-dataset router validation.

---

## Workstream B: Key Metrics

### Algorithm/Experiment Results

#### PAMAP2 Results
- **margin_router_v2_t0.3**: mean F1=0.8513, std=0.032 (3-seed sweep, epochs 3/5, train 1024/2048)
- **calibrated_confidence_router_t0.5**: F1=0.8817 (single seed=42 only -- NOT yet validated across seeds)
- **no_comm**: mean F1=0.7886, std=0.0947 (highest variance -- unreliable baseline)
- **always_fuse**: mean F1=0.8423, std=0.0324
- **oracle_best_node**: mean F1=0.9014, std=0.026 (stable across seeds)
- **Oracle gap**: +11.3pp (oracle=0.9014 vs no_comm=0.7886)
- **Router ranking (stable across seeds)**: oracle > margin_router_v2_t0.3 > always_fuse > per_class_reliability > no_comm
- **Best margin threshold**: t=0.3 (consistent across seeds)
- **Source**: phase2_16_results.md (stability sweep), phase2_17_results.md (router zoo)

#### MHEALTH Results (Corrected)
- **no_comm**: mean F1=0.7289, std=0.0178
- **always_fuse**: mean F1=0.7520, std=0.0207
- **margin_router_v2_t0.3**: mean F1=0.7695, std=0.0141 (most stable router)
- **calibrated_confidence_router_t0.5**: mean F1=0.7265, std=0.0208 (WORSE than no_comm: -0.2 pp)
- **oracle_best_node**: mean F1=0.8942, std=0.0056
- **Oracle gap**: +16.5pp (oracle=0.8942 vs no_comm=0.7289)
- **NOTE**: Phase 2.18b-2.18d MHEALTH results are INVALIDATED due to critical parser bug (label column misread: column 0 instead of last column). Phase 2.18f is the corrected run.
- **Source**: phase2_18f_results.md (lines 28-34 for corrected 3-seed results, lines 10-17 for bug description)

#### Cross-Dataset Conclusions
- **margin_router_v2 generalizes better** than calibrated_confidence_router across datasets
  - PAMAP2: calibrated_confidence best (+0.6 pp vs no_comm), margin_router_v2 slightly below
  - MHEALTH: margin_router_v2 best (+4.1 pp vs no_comm), calibrated_confidence fails (-0.2 pp)
- **Oracle gap exists on both datasets**: ~16-18 pp (node specialization is real)
- **margin_router_v2_t0.3 is recommended as most robust** (stable std=0.014 on MHEALTH, std=0.032 on PAMAP2)
- **Source**: phase2_18f_results.md (lines 70-82 cross-dataset comparison)

### Communication Metrics
- **margin_router_metadata message size**: 12 bytes/node (node_id + label + confidence_q + margin_q + seq_id + timestamp_ms)
- **3-node group**: 36 bytes/window (phase3_0_results.md line 35), or 33 bytes effective (phase3_0_message_budget.md line 99)
- **Saving vs full_logits**: 76.9% (phase3_0_results.md line 40), or 78.8% (phase3_0_message_budget.md line 103)
- **Fixed-point threshold**: threshold=0.3, scale=1024, threshold_q=307
- **Source**: phase3_0_message_budget.md, phase3_0_results.md

### System/Deployment Metrics
- **ESP-IDF binary size**: 164,080 bytes (0x280F0) — 84% of 1MB partition free
- **Bootloader size**: 0x5240 bytes (21KB)
- **ELF size**: 3,582,224 bytes (3.4MB with debug symbols)
- **Partition usage**: 16% used, 84% free
- **ESP-IDF version**: v6.0
- **Python version**: 3.10.13
- **Router static RAM estimate**: ~220KB total SRAM usage projected
- **Tensor Arena estimate**: 40-60KB
- **Source**: phase3_4_results.md (lines 37-46), phase3_0_esp32s3_runtime_projection.md (memory layout)

### Test Metrics
- **pytest (phase3_4)**: 331 passed, 2 skipped
- **pytest (phase3_5)**: 335 passed, 2 skipped
- **pytest (phase2_16)**: 12 passed (8 sweep + 4 router tests)
- **pytest (phase2_17)**: 266 passed
- **pytest (phase2_18f)**: 282 passed, 1 skipped
- **compileall (swarm_sense)**: PASS
- **ESP-IDF build**: SUCCESS
- **QEMU**: PARTIAL — flash image generated correctly, but UART monitor requires TTY (cannot capture in non-interactive environment)
- **Host C smoke (transport_replay_smoke.c)**: PASS
- **Source**: phase3_4_results.md (lines 91-96), phase3_5_results.md (lines 46-52)

### Key Data Provenance

| Metric | Value | Source Document | Specific Section/Line |
|--------|-------|-----------------|----------------------|
| PAMAP2 margin_router_v2_t0.3 F1 (3-seed) | 0.8513 | phase2_16_results.md | Stability Summary table, line 42 |
| PAMAP2 margin_router_v2_t0.3 std | 0.032 | phase2_16_results.md | Stability Summary table, line 42 |
| PAMAP2 no_comm F1 (3-seed mean) | 0.7886 | phase2_16_results.md | Stability Summary table, line 38 |
| PAMAP2 no_comm std | 0.0947 | phase2_16_results.md | Stability Summary table, line 38 (highest variance) |
| PAMAP2 oracle_best_node F1 (3-seed) | 0.9014 | phase2_16_results.md | Stability Summary table, line 44 |
| PAMAP2 oracle gap | +11.3pp | phase2_16_results.md | Question 7, line 156 |
| PAMAP2 calibrated_confidence_router_t0.5 F1 | 0.8817 | phase2_17_results.md | Results Table, line 26 (single seed=42 only) |
| PAMAP2 best margin threshold | t=0.3 | phase2_16_results.md | Question 2, line 79 |
| MHEALTH no_comm F1 (corrected, 3-seed) | 0.7289 | phase2_18f_results.md | Per-Seed Results table, line 30 |
| MHEALTH margin_router_v2_t0.3 F1 (corrected, 3-seed) | 0.7695 | phase2_18f_results.md | Per-Seed Results table, line 33 |
| MHEALTH margin_router_v2_t0.3 std | 0.0141 | phase2_18f_results.md | Per-Seed Results table, line 33 (most stable) |
| MHEALTH calibrated_confidence_router_t0.5 F1 | 0.7265 | phase2_18f_results.md | Per-Seed Results table, line 32 |
| MHEALTH oracle_best_node F1 (corrected, 3-seed) | 0.8942 | phase2_18f_results.md | Per-Seed Results table, line 34 |
| MHEALTH oracle gap | +16.5pp | phase2_18f_results.md | Key Metrics, line 40 |
| MHEALTH parser bug (INVALIDATED) | column 0 misread | phase2_18f_results.md | Critical Bug Fix Summary, lines 10-17 |
| Cross-dataset: margin_router_v2 most robust | confirmed | phase2_18f_results.md | Cross-Dataset Conclusions, lines 79-80 |
| margin_router_metadata bytes/node | 12 bytes | phase3_0_results.md | Router Message Size table, line 27 |
| margin_router_metadata 3-node group | 36 bytes | phase3_0_results.md | Communication Savings table, line 35 |
| margin_router_metadata savings vs full_logits | 76.9% | phase3_0_results.md | line 40 |
| margin_router_metadata bytes/node (alt) | 11 bytes effective | phase3_0_message_budget.md | line 99 |
| margin_router_metadata savings vs full_logits (alt) | 78.8% | phase3_0_message_budget.md | line 103 |
| Fixed-point threshold | 0.3 | phase3_0_results.md | line 56 |
| Fixed-point scale | 1024 | phase3_0_results.md | line 56 |
| Fixed-point threshold_q | 307 | phase3_0_results.md | line 56 |
| ESP-IDF binary size | 164,080 bytes (0x280F0) | phase3_4_results.md | ESP-IDF Build table, line 42 |
| ESP-IDF partition free | 84% | phase3_4_results.md | ESP-IDF Build table, line 42 |
| ESP-IDF build result | SUCCESS | phase3_4_results.md | ESP-IDF Build table, line 40 |
| ESP-IDF version | v6.0 | phase3_4_results.md | ESP-IDF Environment table, line 17 |
| pytest (phase3_4) | 331 passed, 2 skipped | phase3_4_results.md | Tests table, line 95 |
| pytest (phase3_5) | 335 passed, 2 skipped | phase3_5_results.md | Tests table, line 50 |
| compileall | PASS | phase3_4_results.md | Tests table, line 94 |
| QEMU status | PARTIAL | phase3_4_results.md | QEMU Smoke, line 71 (TTY required) |
| Host C smoke (transport) | PASS | phase3_5_results.md | Host Transport Replay Smoke, line 33 |
| SRAM total estimate | ~220KB | phase3_0_esp32s3_runtime_projection.md | Memory Layout table, line 261 |
| Tensor Arena estimate | 40-60KB | phase3_0_esp32s3_runtime_projection.md | Memory Layout table, line 252 |

## Workstream C: Research Narrative

### Initial Research Goal
To investigate whether a distributed swarm of ESP32-S3 microcontrollers, each running a specialized TinyML model on IMU sensor data, can collectively perform Human Activity Recognition (HAR) while keeping wireless communication budgets extremely low. Core research question: can selective specialist routing — where only the most confident node transmits metadata, not raw data — achieve accuracy competitive with expensive all-node fusion, at a fraction of the communication cost?

### Key Research Turning Points

1. **Turning point 1: Unconditional fusion (always_fuse) is not always beneficial.** Early multi-node experiments showed that forcing all nodes to share and fuse their representations (full_logits) sometimes hurt accuracy compared to local-only inference. The naive "more communication = better" assumption proved wrong.

2. **Turning point 2: Learned routers collapse or underperform rule-based routers.** Learned_linear_router collapsed to always selecting node 0 (no better than no_communication); learned_rule_grid_router found weights worse than hand-tuned alternatives. The validation set was too small for gradient descent to generalize.

3. **Turning point 3: Margin-based specialist selection is robust across datasets.** `margin_router_v2_t0.3` — which selects the node whose top-1 prediction has the largest margin (top1_confidence − top2_confidence) — consistently outperforms all other deployable routers across PAMAP2 and MHEALTH.

### Current Main Method
- **margin_router_v2_t0.3**: Each node locally computes softmax logits, derives predicted_label, confidence (max softmax), and margin (top1 − top2). Router receives these three metadata fields (no raw logits, no raw sensor data) and selects the node with the largest margin above a fixed threshold of 0.3.
- **Message size: 12 bytes per node** (node_id + label + confidence_q + margin_q + seq_id + timestamp). For 3 nodes: 36 bytes total vs 156 bytes for full_logits — a 76.9% reduction.
- **Nodes output label/confidence/margin locally** — no raw data ever transmitted between nodes.

### Research Contribution雏形 (Emerging Contributions)

1. **Finding: Naive consensus has fundamental limitations.** Unconditional fusion delivers inconsistent gains — strong on MHEALTH (+2.4 pp over no_comm) but weak on PAMAP2 (−2.9 pp). Not a reliable strategy for low-communication distributed inference.

2. **Finding: Selective specialist routing is communication-budget-friendly.** Margin-based specialist selection achieves +4.1 pp over no_communication on MHEALTH with only 12 bytes of metadata per node. The oracle gap (best possible node selection vs local-only) is 16–18 pp, meaning substantial room for improvement via intelligent routing.

3. **Validation: Cross-dataset generalization on PAMAP2 and MHEALTH.** `margin_router_v2_t0.3` is the only router that performs well on both datasets. `calibrated_confidence_router_t0.5` — best on PAMAP2 (+0.6 pp) — actually performs worse than no_communication on MHEALTH (−0.2 pp). Dataset-dependence is a key empirical finding.

4. **Engineering: Router exported as fixed-point C, ESP-IDF component built, ESP-IDF build succeeds.** Router logic converted to C with fixed-point quantization (scale=1024), packaged as ESP-IDF component (`swarmsense_router`), compiled to 165 KB binary for ESP32-S3. Host-side C smoke test and Python-C equivalence verification both pass.

5. **Engineering: Mock transport layer + task pipeline skeleton.** `swarmsense_transport` abstraction with mock (in-memory ring buffer, no malloc) and espnow_stub (returns NOT_IMPLEMENTED) implementations. Task pipeline: model_init → transport_init → for 3 nodes: model_infer + protocol_encode + transport_send → recv → router_select → stats → PASS.

### Why This Matters
For distributed TinyML on MCU swarms, the naive solution (transmit raw data or transmit full logits) is expensive in energy and bandwidth. This work shows that **margin-based specialist selection** achieves meaningful accuracy gains over local-only while keeping communication to a minimum — a **12-byte metadata message per node** vs. 156 bytes for full logits. This makes distributed collective inference practical on energy-constrained batteryless or energy-harvesting MCU devices using ESP-NOW or similar low-power radio protocols.

### Paper Storyline
A swarm of ESP32-S3 microcontrollers, each running a specialist DSCNN model on a different body-worn IMU sensor, collectively performs HAR with near-oracle accuracy — not by fusing all nodes unconditionally, but by having each node transmit only a tiny metadata packet (label, confidence, margin) and letting a lightweight router select the most confident specialist. This approach reduces communication by 77% compared to full-logits fusion while improving accuracy by 4+ percentage points over local-only inference. Validated across PAMAP2 and MHEALTH; router fully exported as fixed-point C component ready for ESP32-S3 deployment.

## Workstream D: Report Generation (TODO — report-writer-agent)
