# Phase 4.7b Merge Readiness Report

**Date:** 2026-05-02
**Branch:** `phase4.7b-review-validation`

---

## Decision: YES — merge to main with caveats

The nightly branch should be merged to main. Phase 4.7b has validated firmware structure, board-proven latency, and memsafe candidate selection. However, accuracy of `dscnn_memsafe_tiny_stride4_int8` was not directly measured and must not be claimed until it is.

---

## 1. What Is Validated

### Board Latency (Phase 4.4-v3d / Phase 4.7b)

The ESP32-S3 board profile is confirmed:

| Model | Peak KB | Invoke Time |
|---|---|---|
| `dscnn_memsafe_micro_int8` | 72KB | measured |
| `dscnn_memsafe_stride2_int8` | 144KB | measured |
| `dscnn_memsafe_tiny_stride4_int8` | 72KB | 85,904us |

All three memsafe variants fit within the 256KB DRAM budget of ESP32-S3 and execute on-device.

### Memsafe Candidate Selection (Phase 4.7b review)

The three memsafe models were correctly selected as viable candidates for PAMAP2 inference. The CMakeLists.txt model names match the board-proven names (verified in `phase4_7b_firmware_consistency_review.md`).

### Firmware Structure (Phase 4.7b review)

- Role protocol encode/decode pipeline: real implementation
- Role auction state machine: stub (returns `ROLE_ERR_NOT_IMPLEMENTED`), acceptable for this phase
- No hardcoded paths or COM ports in firmware
- Model data directories: all present with required files

---

## 2. What Requires Caveats

### Accuracy of dscnn_memsafe_tiny_stride4_int8

**The 0.9167 macro_f1 was measured on DSCNNBaseline, not on dscnn_memsafe_tiny_stride4_int8.**

As documented in `phase4_7b_pamap2_accuracy_audit.md`:

- The accuracy pilot trained `DSCNNBaseline` (standard architecture) for 5 epochs on PAMAP2
- The board-proven `dscnn_memsafe_tiny_stride4_int8` has a specialized stride4 at the first DWConv layer to reduce memory footprint
- **No specialized `dscnn_memsafe_tiny_stride4_int8` model file exists in `swarm_sense/models/`**
- Its accuracy on PAMAP2 was **inferred** from the DSCNNBaseline pilot run, not measured directly

The 0.9167 macro_f1 is valid for DSCNNBaseline. It is a reasonable proxy estimate for the memsafe variant but is not a direct measurement.

---

## 3. What Must NOT Be Claimed Yet

> "dscnn_memsafe_tiny_stride4_int8 achieves 0.9167 macro_f1 on PAMAP2"

**This claim is not supported by direct measurement.** The 0.9167 figure applies to DSCNNBaseline (different architecture). The memsafe variant requires its own accuracy validation.

---

## 4. Remaining Blockers

| Blocker | Severity | Resolution |
|---|---|---|
| Accuracy of `dscnn_memsafe_tiny_stride4_int8` is proxy-based (inferred from DSCNNBaseline), not direct measurement | HIGH — prevents accurate performance claims | Direct accuracy measurement on memsafe variant |
| Role auction state machine stubbed | LOW — acceptable for Phase 4.7b scope | Future phase (Phase 4.9 or later) |

---

## 5. Recommended Next Steps

1. **Merge to main** — the firmware structure, board profiling, and memsafe candidate selection are validated and ready for mainline integration.

2. **Open Phase 4.8: Accuracy Direct Measurement for Memsafe Variants** — train and evaluate the actual `dscnn_memsafe_tiny_stride4` architecture (with stride4 at first DWConv) on PAMAP2 to obtain a direct macro_f1 measurement.

3. **Do not claim 0.9167 for dscnn_memsafe_tiny_stride4_int8 until Phase 4.8 completes.**

---

## 6. Phase 4.8 Scope (Suggested)

- Train `dscnn_memsafe_tiny_stride4_int8` (or a close analog) on PAMAP2 with full training set
- Evaluate on subject-disjoint test set with multiple seeds
- Report macro_f1 with confidence intervals
- Update documentation with validated accuracy figure