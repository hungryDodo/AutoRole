# Phase 2.18c Results — MHEALTH Multi-Subject Router Validation + Sampling Audit

**Date:** 2026-04-28
**Status:** COMPLETED + SAMPLING AUDIT APPENDED

## ⚠️ CRITICAL INVALIDATION

**This file is INVALIDATED.** All MHEALTH router results in Phase 2.18c used garbage activity labels due to a parser bug (`activity_ids = data[:, 0]` instead of `data[:, -1]`). See `phase2_18_results.md` for details. Valid results begin at Phase 2.18e.

## Part 1: Router Validation (validation-execution-agent results)

### Router Ranking (MHEALTH, seed=42)

| Router | Macro F1 | vs NoComm | vs Oracle |
|--------|----------|-----------|-----------|
| oracle_best_node | 0.4220 | +25.9 pp | 0.0 (baseline) |
| always_fuse | 0.2006 | +3.8 pp | -22.1 pp |
| margin_router_v2_t0.3 | 0.1644 | +0.15 pp | -25.8 pp |
| calibrated_confidence_router_t0.5 | 0.1644 | +0.14 pp | -25.8 pp |
| no_comm | 0.1630 | 0.0 (baseline) | -25.9 pp |

### Key Findings

1. **calibrated_confidence_router_t0.5: loses to no_comm by 0.14 pp** — essentially tied, but no_comm is marginally better. The calibrated router improves node diversity significantly (hand: 85.6% vs 100%) but does not translate to F1 improvement.

2. **Oracle gap: 25.9 pp** — much larger than PAMAP2's ~3.3 pp oracle gap. This indicates that on MHEALTH, node specialization is much more valuable, or the current routers are failing to exploit it.

3. **Router ranking differs from PAMAP2:**
   - PAMAP2: calibrated_confidence_router > margin_router_v2 > no_comm
   - MHEALTH: margin_router_v2 ≈ calibrated_confidence_router > no_comm (marginally)
   - Both: always_fuse underperforms oracle_best_node significantly

4. **Node distribution patterns:**
   - MHEALTH: routers heavily favor hand (wrist) node
   - calibrated_confidence_router: 85.6% hand, 13.8% chest, 0.6% ankle
   - oracle_best_node: 53.0% hand, 34.8% chest, 12.2% ankle (most balanced)
   - The gap between oracle and all routers suggests current routers fail to identify when chest/ankle would be better

### PAMAP2 vs MHEALTH Comparison

| Aspect | PAMAP2 (Phase 2.17) | MHEALTH (Phase 2.18c) |
|--------|--------------------|-----------------------|
| Oracle gap | ~3.3 pp | ~25.9 pp |
| calibrated_conf vs no_comm | +0.6 pp (beats) | +0.14 pp (ties) |
| Router ranking | calibrated > margin > no_comm | margin ≈ calibrated > no_comm |
| Node specialization | modest, exploitable | large potential but unrealized |
| Classes | 12 | 13 (MHEALTH has standing_sitting_transfer) |
| no_comm accuracy | high | high (83.6%) but macro_f1 low (16.3%) |

**PAMAP2 conclusions do NOT fully generalize to MHEALTH.**

### Root Cause Analysis:
1. **Class imbalance/specialization:** The reliability table shows only 3 non-zero entries across all nodes and classes (mostly class 0, 2, 4 for ankle/chest), suggesting extremely sparse specialist value
2. **High no_comm accuracy (83.6%)** but low macro_f1 (16.3%) indicates severe class imbalance — accuracy is dominated by majority classes while F1 averages across all 13 classes
3. **always_fuse hurts vs oracle** (-22.1 pp) but helps vs no_comm (+3.8 pp) — fusion is risky but can help when routing fails

### 3-Seed Sweep Status

Pilot (seed=42) completed. Per the 5-minute budget, 3-seed sweep was NOT executed.

---

## Part 2: Sampling Audit (docs-test-agent findings)

### Bug 1: Label 0 Not Filtered in MHEALTH Parser

**Location:** `swarm_sense/datasets/parsers/mhealth.py`, `parse_mhealth_raw()`

**Root Cause:**
```python
for mhealth_id, registry_id in MHEALTH_LABEL_MAP.items():
    if filter_activities and mhealth_id not in MHEALTH_LABEL_MAP:
        continue  # NEVER triggered — all IDs 0-12 ARE in the map
    y[activity_ids == mhealth_id] = registry_id
```

The condition `mhealth_id not in MHEALTH_LABEL_MAP` is never True because MHEALTH_LABEL_MAP contains entries for 0-12. Label 0 (null/transitional class) is included in output even when `filter_activities=True`.

**Expected Fix:**
```python
if filter_activities:
    if mhealth_id == 0:  # Null class — skip
        continue
```

**Test:** `test_label_zero_filtered_in_mhealth_parser` in `tests/test_mhealth_sampling.py` — currently FAILS (correctly detecting the bug)

### Bug 2: Argument Name Mismatch

**Location:** `swarm_sense/datasets/preprocess.py` CLI argument parser

**Root Cause:** YAML uses `limit_test_samples` but CLI expects `--limit-test`. The `_samples` suffix mismatch causes test limit to not be applied.

**Expected Fix:** Add `--limit-test-samples` and `--limit-train-samples` aliases to CLI.

### Subject Split Mapping (MHEALTH)

| Subject | ID % 10 | Split |
|---------|---------|-------|
| 1 | 1 | train |
| 2 | 2 | train |
| 3 | 3 | train |
| 4 | 4 | train |
| 5 | 5 | train |
| 6 | 6 | train |
| 7 | 7 | test |
| 8 | 8 | test |
| 9 | 9 | test |
| 10 | 0 | train |

**Train subjects:** 1, 2, 3, 4, 5, 6, 10 (6 subjects)
**Test subjects:** 7, 8, 9 (3 subjects)

---

## Test Results Summary

| Test Suite | Passed | Failed | Skipped |
|------------|--------|--------|---------|
| Existing tests | 266 | 0 | 0 |
| test_mhealth_sampling.py | 3 | 2 | 1 |
| test_split_aware_limits.py | 5 | 0 | 0 |
| **Total** | **274** | **2** | **1** |

### Failed Tests (Bug Detection)

1. **`test_split_aware_limit_covers_multiple_subjects`**: Multi-subject coverage issue detected
2. **`test_label_zero_filtered_in_mhealth_parser`**: Label 0 not filtered (bug confirmed)

---

## Recommendations

1. **Fix MHEALTH label 0 filtering** in `parse_mhealth_raw()` — exclude label 0 from output when `filter_activities=True`
2. **Add `--limit-test-samples` and `--limit-train-samples` aliases** to preprocess CLI for YAML compatibility
3. **Implement `limit_mode='subject_balanced'`** to ensure round-robin sampling across subjects
4. **Rerun MHEALTH validation** after sampling fixes to confirm router behavior

---

## Verification Checklist

- [x] Router validation completed (validation-execution-agent)
- [x] Sampling audit completed (docs-test-agent)
- [x] Bug 1 identified: label 0 not filtered
- [x] Bug 2 identified: argument name mismatch
- [x] Tests created in test_mhealth_sampling.py
- [x] Tests created in test_split_aware_limits.py
- [x] Documentation updated in phase2_18_results.md
- [ ] Fix implemented in mhealth.py parser
- [ ] Fix implemented in preprocess.py CLI
- [ ] Fix verified by re-running tests
- [ ] MHEALTH validation re-run after fixes