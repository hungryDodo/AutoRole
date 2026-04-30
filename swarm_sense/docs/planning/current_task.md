# Phase 2.4: UCI_HAR Small Real-Data Profiling Sweep

## Status: COMPLETE

**Goal**: Execute real-data profiling sweep on UCI_HAR with 3 models × 4 representations.

## Preflight Gate Findings

### Issue 1: Model Naming — FIXED ✅
- `phase2_4_sweep.yaml` had `cnn` and `lstm` (non-existent)
- Corrected to `cnn1d` and `dscnn` per model registry
- Added `embedding` representation (verified: all 3 models have `.embedding()` method)

### Issue 2: Preflight subject naming — FIXED ✅
- `datasets/preflight.py` hardcoded `subject_id_*.txt` check
- Real UCI_HAR uses `subject_*.txt` (no `_id_` prefix)
- Fixed to try both naming conventions (same fix as parser had in Phase 2.3)

## Results

- **12/12 runs successful** in 26.0s
- **Best**: dscnn label_only — macro_f1=0.9199 at 3 bits/window
- DS-CNN dominates all architectures: 0.92 >> 0.60 >> 0.47
- Representation does NOT affect model accuracy (only communication cost)
- label_only at 3 bits achieves same accuracy as 35-bit topk_logits

## Artifacts
- Preprocessed: `/tmp/uci_har_phase2_4/uci_har_windowed.npz`
- Results: `/tmp/swarm_sense_artifacts/phase2_4_uci_small/`
- batch_summary.json, batch_summary.csv, per-run metrics.json/results.csv

## Documentation
- `docs/planning/phase2_4_results.md` — full results analysis
- `docs/planning/phase2_4_task_plan.md` — phase tracking

## Next: Phase 2.5
Pareto analysis and plotting: F1 vs bits, DS-CNN bit-budget sweep, comparison with Phase 2.3 synthetic baseline.
