# Phase 4.16a Completion Report

**Branch:** `phase4.16a-preboard-hardening`
**Date:** 2026-05-04
**Status:** COMPLETE — 8/8 Layer 0 subagents finished

---

## Subagent Completion Table

| # | Subagent | Status | Key Finding |
|---|----------|--------|-------------|
| A | CNN1D-TFLite-Artifact-Agent | COMPLETE | Artifact is [128, 9] LEGACY (UCI-HAR), NOT [100, 27] (PAMAP2). Must regenerate on Windows. |
| B | TFLM-Invoke-Path-Agent | COMPLETE | Only `swarmsense_model_profiler` has REAL_TFLM. `autorole_model` and `app_main` are STUBS. |
| C | Gossip-N5N10-Ablation-Agent | COMPLETE | CW-Gossip advantage INCREASES with N: +0.033 (N=3) → +0.040 (N=5) → +0.077 (N=10) at p=0.2. |
| D | RoleAuction-Baseline-Agent | COMPLETE | role_auction = 1.0000 accuracy, matches oracle (both upper bound). Bug fixed (pre-seeding). |
| E | AutoRoleMoE-DataPipeline-Agent | COMPLETE | PAMAP2 concatenates all positions → all role heads trained on identical 27-channel data. +20.6% is NOT role differentiation evidence. |
| F | Firmware-Board-Readiness-Agent | COMPLETE | Windows runbook with Day 1-3 plan, pass/fail criteria. PowerShell smoke script created. |
| G | TestHealth-Cleanup-Agent | COMPLETE | 4 real regressions in `test_phase4_4_v3d_search_update.py`. Phase 4.16a tests all pass. |
| H | Claim-Boundary-Docs-Agent | COMPLETE | 5 safe claims, 10 unsafe claims. Planning docs updated. |

---

## Key Cross-Cutting Findings

### 1. CNN1D Artifact Shape Mismatch

The existing CNN1D_SMALL INT8 artifact has input shape `[128, 9]` (UCI-HAR legacy). PAMAP2 requires `[100, 27]`. This is a **blocking issue** for single-node board test.

**Impact:** Cannot use existing artifact for PAMAP2 inference on ESP32-S3.
**Path to resolution:** Windows must regenerate with correct PAMAP2 shape.

### 2. TFLM Invoke Path Fragmentation

Only `swarmsense_model_profiler` has a real TFLM invoke path. All other model components are stubs:
- `autorole_model.c` — skeleton stub, zero output
- `app_main.c` — synthetic smoke test
- `swarmsense_model.c` — rotating synthetic labels
- `swarmsense_transport.c` — ESP-NOW/UDP/BLE all stubbed

**Impact:** Multi-node ESP-NOW test is blocked by transport stub. Single-node TFLM test works via `swarmsense_model_profiler`.

### 3. CW-Gossip Advantage Scales with N

The CW-Gossip advantage over equal-weight gossip INCREASES with network size:
- N=3: +0.033
- N=5: +0.040
- N=10: +0.077

**Impact:** CW-Gossip advantage is robust and generalizes. Strong paper claim at N=5/N=10.

### 4. Role Auction Matches Oracle

Role auction achieves 1.0000 accuracy (matches oracle upper bound), vastly outperforming:
- static_role: 0.0000
- round_robin_role: 0.0000
- max_confidence_role: 0.5833

**Impact:** Role auction is a strong baseline, but only validated in N=3 simulation.

### 5. AutoRoleMoE Role Differentiation is UNVERIFIED

PAMAP2 dataset concatenates all positions (hand+chest+ankle) into 27 channels. All role heads (loc_wrist, loc_chest, loc_ankle) were trained on **identical concatenated data**. The +20.6% LOSO F1 improvement is a **valid backbone architecture claim only**.

**Impact:** Cannot claim role differentiation without position-aware data pipeline fix.

---

## Decision Matrix

| Test | Blocked By | Resolution Path | Status |
|------|-----------|----------------|--------|
| Single-node TFLM invoke | CNN1D artifact wrong shape | Windows regenerates [100, 27] artifact | CONDITIONAL GO |
| UART injection end-to-end | CNN1D artifact wrong shape | Windows regenerates [100, 27] artifact | CONDITIONAL GO |
| PSRAM arena measurement | CNN1D artifact wrong shape | Windows regenerates [100, 27] artifact | CONDITIONAL GO |
| 2-node ESP-NOW smoke | Transport layer is stub | Phase 4.16c ESP-NOW implementation | NO-GO |
| Multi-node CW-Gossip | Transport layer is stub, artifact | Phase 4.16c full implementation | NO-GO |

---

## Layer 1 Integration Decision

**GO for single-node invoke** when Windows generates correct CNN1D_SMALL [100, 27] artifact:
- Single-node TFLM invoke test (via `swarmsense_model_profiler` with `CONFIG_AUTOROE_MODEL_PROFILER_USE_TFLM=y`)
- UART injection end-to-end (subject 108, window index 0)
- PSRAM arena measurement

**NO-GO for multi-node** (ESP-NOW is stub, CW-Gossip firmware not implemented):
- Multi-node ESP-NOW must wait for Phase 4.16c
- Firmware transport layer requires full implementation

---

## What Was Created

### Subagent Work Products

```
docs/planning/phase4_16a_workstreams/
├── cnn1d_tflite/phase4_16a_cnn1d_tflite_status.md
├── tflm_invoke/phase4_16a_tflm_invoke_path_audit.md
├── gossip_ablation/
│   ├── phase4_16a_gossip_ablation_summary.md
│   └── phase4_16a_gossip_ablation_results.csv
├── role_auction/
│   ├── phase4_16a_role_auction_summary.md
│   └── phase4_16a_role_auction_results.csv
├── autorole_moe/phase4_16a_autorole_moe_pipeline_audit.md
├── board_readiness/phase4_16b_windows_board_runbook.md
├── test_health/phase4_16a_test_health_report.md
└── claim_boundary/
    ├── phase4_16a_safe_claims.md
    └── phase4_16a_claim_boundary_summary.md
```

### Phase 4.16a Integration Documents (this phase)

```
docs/planning/phase4_16a_completion_report.md          <- this file
docs/planning/phase4_16a_go_nogo.md
docs/planning/phase4_16a_board_readiness_checklist.md
docs/planning/phase4_16a_required_paper_evidence.md
```
