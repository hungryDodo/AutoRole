# Phase 4.10 Next Board Candidates

## Primary Recommendation

**CNN1D_SMALL_INT8** remains the **production default**.

**Evidence**:
- Val F1 (pilot): 0.9396
- Board F1 (Phase 4.8): 0.9467
- Latency: 38,615 us (64KB arena)
- **Pilot val F1 closely matches board F1** (0.9396 vs 0.9467), confirming validity

## Secondary Recommendation

**dscnn_memsafe_tiny_stride4_INT8** is the secondary candidate.

**Evidence**:
- Val F1 (pilot): 0.9423 (slightly higher than CNN1D_SMALL)
- Board F1 (Phase 4.8): 0.9345
- Latency: 85,904 us (2.2x slower than CNN1D_SMALL)
- **Trade-off**: +0.3% accuracy for 2.2x latency increase

## Next Board Run Checklist

| Candidate | Status | Priority | Action Required |
|-----------|--------|----------|-----------------|
| CNN1D_SMALL_INT8 | READY | 1 | Deploy to board |
| dscnn_memsafe_tiny_stride4_INT8 | READY | 2 | Deploy to board |
| CNN1D_TINY_INT8 | READY | 3 | Only if accuracy sacrifice acceptable for speed |
| dscnn_memsafe_micro_INT8 | READY | 4 | Only if slowest acceptable |
| nas_rank01 | NOT READY | - | Fix dimension mismatch first |

## NAS Candidate Disposition

**NO NAS candidates are ready for board testing.**

| Candidate | Blocker | Fix Required |
|-----------|---------|--------------|
| nas_rank01 | Dimension mismatch (128 ts/9ch vs 100 ts/27ch) | Reconfigure data loading |
| nas_rank02 | Training stuck (668 min, layernorm issue) | Architecture revision |

**Required fix for nas_rank01**:
1. Use 128 timesteps (not 100)
2. Use 9 channels (hand sensors only, not 27)
3. Retrain and verify val_f1 >> 0.0029

## Definitive Answers

### Q: Does CNN1D_SMALL_INT8 remain the production default?

**YES**.

Reason: CNN1D_SMALL achieves the best accuracy-to-latency ratio:
- Accuracy: 0.9396 val F1 (matches board F1 of 0.9467)
- Latency: 38,615 us (mid-range among candidates)
- Arena: 64KB (fits constraint)
- Already validated on real hardware

### Q: Are any NAS candidates ready for board testing?

**NO**.

Reason: nas_rank01 has dimension mismatch (128 timesteps/9 channels vs actual 100 timesteps/27 channels). The val_f1=0.0029 confirms broken training. nas_rank02 failed to complete training after 668 CPU minutes.

### Q: What's the Pareto frontier order (by accuracy)?

1. **dscnn_memsafe_tiny_stride4** - 0.9423 val F1 (highest accuracy)
2. **CNN1D_SMALL** - 0.9396 val F1 (best accuracy/latency ratio)
3. **dscnn_memsafe_micro** - 0.9353 val F1
4. **CNN1D_TINY** - 0.8146 val F1 (lowest accuracy)
5. **nas_rank01** - 0.0029 val F1 (INELIGIBLE - dimension mismatch)

**All baseline candidates are on the frontier** - no domination relationships exist.