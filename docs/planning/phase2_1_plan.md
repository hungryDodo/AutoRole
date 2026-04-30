# Phase 2.1 Plan: Real Dataset Profiling + Batch Runs

**Created**: 2026-04-26 (Phase 2.05)
**Do not execute until Phase 2.05 is closed and user approves.**

## Objective

Execute server-side profiling batch runs using real (manually downloaded) HAR/IMU datasets, validating the Phase 2.0 scaffold against real data while maintaining the no-large-auto-download policy.

## Data Acquisition

### Policy
No automatic large downloads. Manual download + local path only.

### Priority Order

1. **UCI HAR** (primary)
   - Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
   - License: Creative Commons Attribution 4.0 International
   - Citation required
   - 30 subjects, 6 activities, 50Hz, 9 channels (total_acc, body_acc, body_gyro × xyz)
   - Local path example: `--input /data/UCI_HAR/`

2. **WISDM** (secondary)
   - Source: https://www.cis.fordham.edu/wisdm/dataset.php
   - License: check source terms
   - 36 subjects, 6 activities, 20Hz, 3 channels
   - Local path example: `--input /data/WISDM/`

3. **PAMAP2** (tertiary, if time allows)
   - Source: https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring
   - License: check source terms
   - 9 subjects, 12 activities, 100Hz, 17 channels
   - Requires significant preprocessing adaptation

### Pre-acquisition Checklist

- [ ] Confirm UCI HAR local path exists and structure matches parser expectations
- [ ] Confirm WISDM local path exists (CSV format)
- [ ] Run `python -m swarm_sense.datasets.preprocess --dataset uci_har --input <path> --out /tmp/uci_smoke` as smoke test
- [ ] Run `python -m swarm_sense.datasets.preprocess --dataset wisdm --input <path> --out /tmp/wisdm_smoke` as smoke test
- [ ] Verify output NPZ shapes match expected dimensions (UCI: 128 samples/window, WISDM: 200 samples/window)

## Batch Experiment Design

### Models to Evaluate

| Model | Registry key | Notes |
|-------|-------------|-------|
| MLP baseline | `mlp` | Flatten → Linear → ReLU → Linear |
| 1D-CNN | `cnn1d` | Conv1D → ReLU → Pool → Conv1D → AvgPool → Linear |
| Depthwise Separable CNN | `dscnn` | DWConv blocks + BatchNorm |

### Representations to Evaluate

| Representation | Key | Estimated bits/window |
|----------------|-----|---------------------|
| Label only | `label_only` | ~3 bits (log2 6) |
| Top-1 logits | `topk_logits` | ~35 bits (log2 6 + 32) |
| Top-2 logits | `topk_logits(k=2)` | ~70 bits |
| Full logits | `full_logits` | ~192 bits (6 × 32) |
| Embedding | `embedding` | D × 32 bits (model-dependent) |

### Bit Budgets to Sweep

| Bits | Representation mapping |
|------|------------------------|
| 2 | label_only (1-bit per class ≈ 3 classes active) |
| 4 | label_only expanded |
| 8 | topk_logits(k=1) approx |
| 16 | topk_logits(k=1) |
| 32 | topk_logits(k=1) with higher precision |
| 64 | topk_logits(k=2) |
| 128 | topk_logits(k=3) or partial embedding |
| 192 | full_logits (6 classes × 32-bit float) |

### Training Configuration

- Epochs: 10 (not 1 — tiny fixture used 1 for speed, real data needs more training)
- Batch size: 32
- Learning rate: 1e-3
- Optimizer: Adam
- Split: subject_disjoint (already in dataset config)
- Validation: 10% of train subjects (or existing val split)
- Seed: 42 (fixed for reproducibility)

### Sweep Matrix (small)

For each (dataset, model, representation) combination:

```
UCI_HAR × {mlp, cnn1d, dscnn} × {label_only, topk_logits(k=1,2), full_logits, embedding}
```

Total combinations (UCI only, small sweep):
- 3 models × 5 representations = 15 runs
- Each run: 10 epochs → ~5-15 min depending on data size

### Output Metrics

Per run, output `results.json` containing:
- `dataset`, `model`, `representation`, `bits`
- `accuracy`, `macro_f1`
- `num_params`, `macs`
- `train_samples`, `val_samples`, `test_samples`
- `gap_to_full_logits_f1`
- `estimated_bits_per_window`

### Pareto Frontier Analysis

After batch runs complete:
- Identify Pareto-optimal (representation, bits) pairs for each model
- Plot F1 vs bits curves
- Compare model families on same representation/bit budget

## Acceptance Criteria

Before declaring Phase 2.1 complete:

1. [ ] UCI HAR real local path smoke test passes (preprocess produces valid NPZ)
2. [ ] WISDM real local path smoke test passes
3. [ ] All 15 small-sweep runs complete without error
4. [ ] Results CSV/JSON written to output directory
5. [ ] Pareto frontier table/plot generated
6. [ ] Tiny fixture smoke still passes (regression check)
7. [ ] `pytest tests/ -q` still passes
8. [ ] `python -m compileall swarm_sense` still passes
9. [ ] `docs/planning/progress.md` updated with Phase 2.1 results
10. [ ] `docs/planning/findings.md` updated with Phase 2.1 technical findings

## Files to Produce

```
/tmp/swarm_sense_phase2_1/
  uci_har/
    metrics.json          # one per model
    results.csv
    results.json
  wisdm/
    metrics.json
    results.csv
    results.json
  pareto_summary.csv     # Pareto-optimal combinations
  pareto_plot.png        # (if matplotlib available)
```

## Execution Order

1. **Dry run**: Confirm all paths and configs work with `epochs=1`
2. **Small sweep**: Run UCI HAR × 3 models × 5 representations (epochs=10)
3. **WISDM sweep**: Same matrix on WISDM (if path available)
4. **Analysis**: Generate Pareto frontier and summary
5. **Regression check**: Verify tiny fixture still works
6. **Documentation**: Update progress.md and findings.md

## Known Constraints

- No GPU required; PyTorch runs on CPU
- No long training (>1h per sweep)
- No full PAMAP2 in this phase
- No model fine-tuning — architecture sweep only
- No communication simulation (Phase 3)

## Pre-flight Verification Commands

```bash
# Smoke test with tiny fixture (should still work)
python -m swarm_sense.datasets.preprocess --dataset synthetic --out /tmp/syn
python -m swarm_sense.experiments.model_family.run \
    --data /tmp/syn/synthetic_windowed.npz --model mlp --epochs 1 --out /tmp/model_out

# Real data smoke (requires manual download first)
python -m swarm_sense.datasets.preprocess --dataset uci_har \
    --input /path/to/uci_har --out /tmp/uci_real_smoke
```
