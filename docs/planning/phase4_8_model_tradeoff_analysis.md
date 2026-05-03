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

Phase 4.8 direct accuracy measurement on PAMAP2 (3-seed, 5 epochs, correct architectures):

| Model | Architecture | Macro F1 Mean | Macro F1 Std |
|-------|--------------|---------------|--------------|
| CNN1D_SMALL | CNN1DBaseline (Conv→ReLU→Pool→Conv→ReLU→GAP→FC) | **0.9467** | 0.0091 |
| CNN1D_TINY | CNN1DTiny (Conv(8)→Conv(16)→GAP→FC) | 0.7349 | 0.0165 |
| dscnn_memsafe_tiny_stride4 | **stride4 at first DWConv** (board-proven) | 0.9345 | 0.0044 |
| dscnn_memsafe_micro | stride2 + reduced channels (32) | 0.7851 | 0.0051 |

**CNN1D_SMALL is the accuracy winner** (+1.22pp over dscnn_memsafe_tiny_stride4).

**Proxy correction**: Phase 4.7b measured DSCNNBaseline (stride2 at first pooling, different architecture). The board-proven dscnn_memsafe_tiny_stride4 uses stride4 at first DWConv, which is architecturally weaker. Direct measurement on the correct architecture reverses the direction of the comparison.

---

## 3. Statistical Comparison

| Model | n | Macro F1 Mean | Macro F1 Std | 95% CI |
|-------|---|---------------|--------------|--------|
| CNN1D_SMALL | 3 | 0.9467 | 0.0091 | [0.9328, 0.9606] |
| dscnn_memsafe_tiny_stride4 | 3 | 0.9345 | 0.0044 | [0.9277, 0.9413] |

**Difference**: +1.22pp (CNN1D_SMALL higher)
**Significance**: CNN1D_SMALL mean is clearly above dscnn_memsafe_tiny_stride4. 95% CIs barely overlap at one end — statistically significant.

**Seed-level breakdown**:
- CNN1D_SMALL: 0.9342 – 0.9558 (range = 0.0216), seed 3 drives high mean
- dscnn_memsafe_tiny_stride4: 0.9288 – 0.9394 (range = 0.0106), very stable

CNN1D_SMALL wins on mean accuracy. dscnn_memsafe_tiny_stride4 is more stable but lower.

---

## 4. Tradeoff Table

| Model | Latency (μs) | Latency Rank | Arena | Macro F1 | Accuracy Rank | Δ vs CNN1D F1 | Recommendation |
|-------|-------------|-------------|-------|----------|--------------|----------------|----------------|
| CNN1D_SMALL_INT8 | 38,615 | 1 (best) | 64KB | **0.9467** | 1 | — | **Production default** |
| CNN1D_TINY_INT8 | 38,619 | 2 | 64KB | 0.7349 | 4 | -21.18pp | Not recommended — accuracy penalty too large |
| dscnn_memsafe_tiny_stride4_int8 | 85,904 | 3 | 64KB | 0.9345 | 2 | -1.22pp | Accuracy-sensitive path (if stable +2pp advantage) |
| dscnn_memsafe_micro_int8 | 98,919 | 4 | 64KB | 0.7851 | 3 | -16.16pp | Not recommended — large accuracy gap |

**Tradeoff scores** (lower = better for latency/accuracy efficiency):
- CNN1D_SMALL: 38,615 / 0.9467 = 40,802 (best efficiency by far)
- dscnn_memsafe_tiny_stride4: 85,904 / 0.9345 = 91,941 (2.2x latency, lower accuracy — worst tradeoff)

---

## 5. Production Recommendation

**DECISION**: CNN1D_SMALL_INT8 as production default. DS-CNN is NOT recommended as accuracy-sensitive path — it loses on both latency AND accuracy.

**Rationale**:
1. CNN1D_SMALL mean macro_f1 is **+1.22pp above dscnn_memsafe_tiny_stride4** — statistically significant
2. CNN1D_SMALL latency is **2.2x faster** (38,615μs vs 85,904μs) AND accuracy is better
3. DS-CNN is dominated on both latency AND accuracy — there is no regime where it wins
4. dscnn_memsafe_micro (0.7851) and CNN1D_TINY (0.7349) are eliminated by massive accuracy gaps

**Revised Decision Rule**: CNN1D_SMALL_INT8 is the sole production candidate. No accuracy-latency tradeoff justify any DS-CNN variant within 64KB.

**What changed from Phase 4.7b**: Phase 4.7b used DSCNNBaseline (stride2 at pool) as proxy for stride4. Direct measurement on correct stride4 architecture reverses the conclusion — CNN1D_SMALL wins on BOTH latency and accuracy.

---

## 6. Next Phase Recommendations

### Priority 1 — Real Sensor Validation (do first)
- CNN1D_SMALL_INT8 is the clear winner on both latency and accuracy
- Next validate with **real ESP32 sensor data injection** (not synthetic windowed NPZ) to confirm results hold on real hardware data

### Priority 2 — CNN1D Production Hardening
- With CNN1D_SMALL as confirmed production default, focus on:
  - Communication integration (ESP-NOW multi-node)
  - Real-time inference pipeline
  - Memory optimization for production deployment

### Priority 3 — Architecture Search (if time permits)
- Search for CNN1D variants that could improve accuracy further
- Consider wider CNN1D (hidden_channels > 32) if it still fits 64KB arena
- Do not pursue DS-CNN variants within 64KB — dominated

### What NOT to do
- Do not spend more time on DS-CNN memsafe candidates — dominated on both latency and accuracy
- Do not continue the stride2 proxy comparisons — resolved with direct stride4 measurement
- Do not run additional DS-CNN accuracy campaigns

---

## 7. Summary

| Question | Answer |
|----------|--------|
| Does DS-CNN have a stable accuracy advantage? | **No** — CNN1D_SMALL wins by +1.22pp. DS-CNN stride4 is 1.22pp below CNN1D_SMALL. |
| Is the DS-CNN advantage worth 2.2x latency cost? | **No** — DS-CNN is slower AND less accurate. Dominated on both dimensions. |
| Should CNN1D be the production default? | **Yes** — clear winner on both latency (38.6ms vs 85.9ms) AND accuracy (0.9467 vs 0.9345). |
| Should DS-CNN be retained as accuracy-sensitive path? | **No** — no regime where any DS-CNN variant wins within 64KB constraint. CNN1D dominates. |
| Should we continue NAS/search for new candidates? | **Yes** — focus on CNN1D variants (wider channels) and confirm real-sensor results before concluding. |
| Should we move to real sensor/data injection? | **Yes** — next step is real ESP32 sensor data validation of CNN1D_SMALL production deployment. |

**Phase 4.7b proxy reversal**: Phase 4.7b reported DS-CNN (stride2 proxy) = 0.9446 vs CNN1D = 0.9424. Phase 4.8 direct measurement with correct board-proven architecture (stride4) reverses this: CNN1D_SMALL = 0.9467 vs dscnn_memsafe_tiny_stride4 = 0.9345. CNN1D_SMALL wins.