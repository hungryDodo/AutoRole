# Phase 4.9 Layer 1: NAS Training Results

## Run Information
- **Date**: 2026-05-03
- **Epochs trained**: 5 (pilot run; smoke mode)
- **Top-K candidates**: 10
- **Source CSV**: `docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.csv`

## Data Mode

| Property | Value |
|---|---|
| Real PAMAP2 used | **No** |
| Smoke mode | **Yes** (synthetic Gaussian noise, 12 classes, 27 channels, 512-window, 4 train subjects) |
| Invalid for accuracy | **True** — smoke data does not produce real accuracy numbers |
| Fixture available | `swarm_sense/datasets/fixtures/pamap2_tiny` exists but contains only 2 subjects (6 windows total) — insufficient for meaningful training |

**Note**: Full 20-epoch training was not performed because:
1. Smoke mode was active (results are not meaningful for real accuracy)
2. The tiny fixture (2 subjects, 6 windows) cannot support proper train/val/test splits

## Top-10 Candidate Results (Macro-F1)

| Rank | Family | Blocks | ch0 | ch1 | k | stride | pool | norm | dropout | score | params | val macro-F1 | test macro-F1 | test acc | train time (s) |
|------|--------|--------|-----|-----|---|--------|------|------|---------|-------|--------|---------------|---------------|----------|-----------------|
| 1 | CNN1D | 3 | 4 | 16 | 11 | 4 | No | batchnorm | 0.0 | 0.9995 | 5020 | 0.0428 | 0.0420 | 0.060 | 1.6 |
| 2 | DSCNN | 3 | 16 | 16 | 11 | 4 | No | layernorm | 0.0 | 0.9992 | 1904 | 0.0142 | 0.0170 | 0.113 | 5.4 |
| 3 | CNN1D | 3 | 8 | 8 | 11 | 1 | Yes | layernorm | 0.0 | 0.9992 | 3916 | 0.0123 | 0.0094 | 0.060 | 1.0 |
| 4 | CNN1D | 3 | 32 | 8 | 11 | 4 | No | layernorm | 0.0 | 0.9990 | 13180 | 0.0142 | 0.0170 | 0.113 | 0.9 |
| 5 | CNN1D | 3 | 4 | 32 | 11 | 4 | No | layernorm | 0.0 | 0.9990 | 14324 | 0.0142 | 0.0170 | 0.113 | 1.4 |
| 6 | CNN1D | 3 | 4 | 32 | 11 | 1 | Yes | batchnorm | 0.0 | 0.9979 | 14460 | 0.0303 | 0.0469 | 0.073 | 1.2 |
| 7 | CNN1D | 3 | 32 | 16 | 11 | 2 | No | batchnorm | 0.0 | 0.9973 | 18348 | 0.0539 | 0.0219 | 0.053 | 0.9 |
| 8 | CNN1D | 3 | 32 | 8 | 11 | 1 | Yes | layernorm | 0.0 | 0.9972 | 13180 | 0.0272 | 0.0160 | 0.060 | 0.9 |
| 9 | CNN1D | 3 | 8 | 64 | 11 | 4 | No | layernorm | 0.0 | 0.9960 | 53980 | 0.0381 | 0.0214 | 0.073 | 0.5 |
| 10 | CNN1D | 3 | 4 | 8 | 11 | 1 | Yes | batchnorm | 0.0 | 0.9950 | 2412 | 0.0175 | 0.0267 | 0.107 | 0.5 |

## Comparison vs Baseline (CNN1D_SMALL_INT8)

| Metric | Baseline (CNN1D_SMALL_INT8) | Best NAS Candidate (Rank 1) | Delta |
|--------|----------------------------|------------------------------|-------|
| macro-F1 | **0.9467** | 0.0420 (smoke, not comparable) | N/A |
| latency (us) | **38615** | 843673.6 (zero-shot surrogate) | N/A |

**Important**: The smoke-mode F1 scores (~0.01-0.05) are meaningless for real accuracy comparison. The baseline macro-F1 of 0.9467 was obtained with real PAMAP2 data; smoke-mode NAS scores cannot be compared against it.

## Blockers

1. **No real PAMAP2 data available**: The `pamap2_tiny` fixture has only 2 subjects (6 windows total) — insufficient for training. Real PAMAP2 data must be downloaded from the source.

2. **Smoke mode required**: Due to blocker #1, all results are marked `invalid_for_accuracy=True`. Full 20-epoch bounded validation on real data has not been performed.

3. **Architecture build discrepancy**: The NAS search used a latency surrogate model (TFlite micro-bench) for CNN1D_SMALL_INT8. The zero-shot ranking may not reflect true on-device latency for the discovered architectures — hardware validation is still needed.

## Next Steps (Layer 2)

- Obtain real PAMAP2 dataset (Protocol subjects 101-104, Optional 105-109)
- Re-run with `--no-smoke` on real data for 20-epoch bounded validation
- Validate on-device latency on ESP32 target hardware
- Compare top-10 candidates against CNN1D_SMALL_INT8 baseline (macro-F1=0.9467, latency=38615us)