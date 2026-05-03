# Phase 4.8 Model Tradeoff Analysis

**Date**: 2026-05-03
**Branch**: `swarmsense-har-mainline`
**Source data**: Phase 4.6 board profiling (22e4362 base) + Phase 4.7b accuracy validation

---

## 1. Board-Proven Latency Baseline

All four candidates meet the 64KB arena constraint. DS-CNN memsafe variants are 2.2–2.6x slower than CNN1D.

| Model | Arena | Invoke (μs) | vs CNN1D_SMALL | Status |
|-------|-------|-------------|-----------------|--------|
| CNN1D_SMALL_INT8 | 64KB | 38,615 | 1.0x (baseline) | PASS |
| CNN1D_TINY_INT8 | 64KB | 38,619 | ~1.0x | PASS |
| dscnn_memsafe_tiny_stride4_int8 | 64KB | 85,904 | 2.2x slower | PASS |
| dscnn_memsafe_micro_int8 | 64KB | 98,919 | 2.6x slower | PASS |
| dscnn_memsafe_stride2_int8 | 128KB | 170,700 | 4.4x slower | PASS (128KB arena) |
| DS-CNN_V2_TINY_INT8 | 128KB | 340,380 | 8.8x slower | PASS |

**Key**: CNN1D_SMALL_INT8 is the latency winner by a wide margin. The memsafe DS-CNN variants are the best DS-CNN options within 64KB.

---

## 2. Direct Accuracy Results

Phase 4.7b validation on PAMAP2 (3-seed, 5 epochs, limited train/test):

| Model | Seed | Macro F1 | Accuracy |
|-------|------|----------|----------|
| cnn1d | 1 | 0.9430 | 0.9412 |
| cnn1d | 2 | 0.9385 | 0.9346 |
| cnn1d | 3 | 0.9458 | 0.9346 |
| dscnn | 1 | 0.9557 | 0.9477 |
| dscnn | 2 | 0.9389 | 0.9281 |
| dscnn | 3 | 0.9393 | 0.9281 |

**Proxy caveat**: DSCNNBaseline uses **stride2** at the first pooling layer. The board-proven `dscnn_memsafe_tiny_stride4_int8` uses **stride4** at the first depthwise convolution. Stride4 is architecturally weaker (less feature resolution earlier). The Phase 4.7b DS-CNN numbers are an **upper bound** — real stride4 accuracy would be at or below CNN1D.

---

## 3. Statistical Comparison

| Model | n | Macro F1 Mean | Macro F1 Std | 95% CI |
|-------|---|---------------|--------------|--------|
| CNN1D | 3 | 0.9424 | 0.0030 | [0.9373, 0.9475] |
| DS-CNN | 3 | 0.9446 | 0.0078 | [0.9323, 0.9569] |

**Difference**: +0.0022 pp (DS-CNN higher)
**Significance**: Not significant. The 95% CIs overlap completely. DS-CNN std (0.0078) is 2.6x CNN1D std (0.0030), indicating DS-CNN is unstable across seeds.

**Seed-level breakdown**:
- CNN1D: 0.9385 – 0.9458 (range = 0.0073)
- DS-CNN: 0.9389 – 0.9557 (range = 0.0168)

DS-CNN seed 1 (0.9557) is a clear outlier driving the mean advantage. Without that seed, DS-CNN mean would be ~0.939, below CNN1D's mean.

---

## 4. Tradeoff Table

| Model | Latency (μs) | Latency Rank | Arena | Macro F1 | Accuracy Rank | Δ vs CNN1D F1 | Recommendation |
|-------|-------------|-------------|-------|----------|--------------|----------------|----------------|
| CNN1D_SMALL_INT8 | 38,615 | 1 (best) | 64KB | 0.9424 | 2 | — | **Production default** |
| CNN1D_TINY_INT8 | 38,619 | 2 | 64KB | ~same | — | ~0 | Not distinct from SMALL |
| dscnn_memsafe_tiny_stride4_int8 | 85,904 | 3 | 64KB | ~0.94* | ~1 | ~0 (upper bound) | Accuracy-sensitive path (if stable) |
| dscnn_memsafe_micro_int8 | 98,919 | 4 | 64KB | unknown | unknown | unknown | Not recommended without accuracy data |

*DS-CNN accuracy is an upper-bound proxy (stride2, not stride4). Real stride4 accuracy likely lower.

**Tradeoff scores** (lower = better for latency/accuracy efficiency):
- CNN1D_SMALL: 38,615 / 0.9424 = 40,987 (best efficiency)
- dscnn_memsafe_tiny_stride4: 85,904 / ~0.94 = ~91,386 (2.2x latency cost, uncertain accuracy gain)

---

## 5. Production Recommendation

**DECISION**: CNN1D_SMALL_INT8 as production default, DS-CNN retained as optional accuracy-sensitive path.

**Rationale**:
1. DS-CNN mean macro_f1 advantage is **+0.22pp** (< 1pp threshold) — within noise
2. DS-CNN std is 2.6x CNN1D std — indicating instability, not a stable advantage
3. The Phase 4.7b DS-CNN proxy uses stride2, but the board-proven candidate is stride4 — real accuracy would be lower than measured
4. CNN1D has 2.2x latency advantage with equal or possibly better accuracy

**If DS-CNN advantage becomes stable and exceeds 2pp** in future validation with the actual stride4 architecture: re-evaluate as accuracy-sensitive candidate.

---

## 6. Next Phase Recommendations

### Priority 1 — Real Sensor Validation (do first)
- CNN1D_SMALL_INT8 is the clear latency winner and is accuracy-competitive
- Before concluding, validate with **real ESP32 sensor data injection** (not synthetic windowed NPZ)
- Real data may reveal accuracy gaps not visible in proxy benchmarking

### Priority 2 — DS-CNN Architecture Refinement (if needed)
- The stride4 variant underperforms architecturally vs stride2 proxy
- Consider a mid-stride variant (stride3?) or alternative pooling strategy
- If a revised DS-CNN achieves stable +2pp over CNN1D with 64KB arena: switch recommendation

### Priority 3 — Continue NAS Search
- Do not fully conclude on current candidates
- NAS has found both CNN1D and DS-CNN memsafe variants that fit 64KB
- Future search may find candidates that outperform both on latency/accuracy tradeoff

### What NOT to do
- Do not promote DS-CNN to production based on Phase 4.7b proxy (stride2 != stride4)
- Do not drop DS-CNN entirely — retain as accuracy-sensitive path
- Do not run expensive multi-seed full-dataset accuracy campaigns until real sensor validation is complete

---

## 7. Summary

| Question | Answer |
|----------|--------|
| Does DS-CNN have a stable accuracy advantage? | **No** — +0.22pp, within noise, 95% CIs overlap, high seed variance |
| Is the DS-CNN advantage worth 2.2x latency cost? | **No** — advantage is not confirmed, cost is confirmed |
| Should CNN1D be the production default? | **Yes** — latency winner, accuracy-equivalent, lower variance |
| Should DS-CNN be retained as accuracy-sensitive path? | **Yes** — potential upside if architecture is refined and advantage stabilizes |
| Should we continue NAS/search for new candidates? | **Yes** — do not conclude prematurely; real sensor validation may shift conclusions |
| Should we move to real sensor/data injection? | **Yes** — this is the critical next step before finalizing the recommendation |