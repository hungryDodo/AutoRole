# Phase 4.10 Plan: Real PAMAP2 Validation

**Generated**: 2026-05-03
**Branch**: `phase4.10-real-pamap2-validation`
**Previous phase**: Phase 4.9-v2 (explicit parallel NAS, CW-Gossip, dataset parsers, firmware expansion)
**Phase 4.8 result**: CNN1D_SMALL_INT8 wins both latency (38615us) and accuracy (macro-F1=0.9467)

---

## Context

### Why Phase 4.9 Smoke Training Was Invalid for Accuracy

Phase 4.9 smoke-mode training set `invalid_for_accuracy=True` for all candidates because:

1. **No real PAMAP2 data path existed** at the time Phase 4.9 was designed. The training code fell back to `load_pamap2_smoke()` which generates synthetic random data.
2. **Smoke-mode training only validates architecture**, not accuracy. Random noise has no learnable pattern, so macro-F1 scores from smoke mode (~0.01-0.05) are not comparable to real-data baseline of 0.9467.
3. **Do NOT compare smoke results against Phase 4.8 real-data baselines** — they belong to different evaluation regimes.

**Conclusion**: Real-data training is required to make any accuracy claims about NAS candidates vs CNN1D_SMALL_INT8.

---

## Real Data Path

| Property | Value |
|----------|-------|
| Location | `/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/` |
| Protocol subjects | 101-108 (9 subjects, .dat files in `Protocol/`) |
| Optional subjects | 109 (in `Optional/`) |
| Format | `.dat` text format, space-separated, 54 columns |
| File permissions | Mode 0600 (owned by appuser - readable) |
| Read-only mount | `/home/appuser/projects/datasets` (ro) |
| Total raw samples | ~1.82M across all 9 subjects |

**Accessible path verified**: `head subject101.dat` reads successfully.

### Subject File Sizes
| Subject | Size |
|---------|------|
| 101-107 | 113M-198M each |
| 108 | 182M |
| 109 | 3.8M (much smaller — likely incomplete session) |

---

## Python Environment Policy

- **TRAINING**: Use `/opt/conda/bin/python` for all ML/training/NAS/PyTorch work
- **IDF**: Use ESP-IDF Python only after `source ~/esp/esp-idf/export.sh` (firmware tasks only)
- **Do NOT mix**: Do not `pip install` ML packages into ESP-IDF Python environment

Verified: PyTorch 2.2.1 with CUDA is available in `/opt/conda`.

---

## External Mounts

| Path | Flags | Purpose |
|------|-------|---------|
| `/home/appuser/projects/AutoRole` | rw | Working directory |
| `/home/appuser/projects/swarm_research` | ro | Dirty reference (contains PAMAP2 at different path) |
| `/home/appuser/projects/SwarmSense_clean` | ro | Clean reference |
| `/home/appuser/projects/datasets` | ro | Shared datasets — **use this for PAMAP2** |

**Note**: `/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/` is the working PAMAP2 path (appuser-owned, readable). The audit doc at `phase4_10_workstreams/data_access/pamap2_data_access_audit.md` incorrectly analyzed the blocked path at `/home/appuser/projects/swarm_research/datasets/`.

---

## Phase 4.10 Layer 1: Real Data Training Plan

### Baseline Models (board-proven)

| Priority | Model | Reason |
|----------|-------|--------|
| 1 | CNN1D_SMALL | Already validated on board (Phase 4.8) — production default |
| 2 | CNN1D_TINY | Priority 2 for accuracy comparison |
| 3 | dscnn_memsafe_tiny_stride4 | Board-proven DSCNN |
| 4 | dscnn_memsafe_micro | Board-proven micro variant |

### NAS Top-K Candidates (from Phase 4.9 explicit parallel NAS)

| Rank | Candidate | Config Source | Zero-Shot Score | Notes |
|------|-----------|---------------|-----------------|-------|
| 1 | nas_rank01_cnn1d | `nas_candidate_01_cnn1d.yaml` | 0.9995 | Top CNN1D family |
| 2 | nas_rank02_dscnn | `nas_candidate_02_dscnn.yaml` | 0.9992 | Top DSCNN family |
| 3 | nas_rank03_cnn1d | `nas_candidate_03_cnn1d.yaml` | 0.9992 | CNN1D with pooling |
| 4 | nas_rank04_cnn1d | `nas_candidate_04_cnn1d.yaml` | 0.9990 | High expressiveness |
| 5 | nas_rank05_cnn1d | `nas_candidate_05_cnn1d.yaml` | 0.9990 | Depthwise separable |
| 6 | nas_rank06_cnn1d | `nas_candidate_06_cnn1d.yaml` | 0.9979 | Pool+depthwise |
| 7 | nas_rank07_cnn1d | `nas_candidate_07_cnn1d.yaml` | 0.9973 | Balanced channels |
| 8 | nas_rank08_cnn1d | `nas_candidate_08_cnn1d.yaml` | 0.9972 | Pooling variant |
| 9 | nas_rank09_cnn1d | `nas_candidate_09_cnn1d.yaml` | 0.9960 | High channel1 |
| 10 | nas_rank10_cnn1d | `nas_candidate_10_cnn1d.yaml` | 0.9950 | Lightweight 8KB |

Full candidate list: `docs/planning/phase4_10_workstreams/nas_config/phase4_10_candidate_train_list.csv`

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | `/opt/conda/bin/python` with PyTorch 2.2.1 |
| Epochs | 20 (1 seed pilot if >30min total, then 3 seeds) |
| Dataset | PAMAP2, subject-disjoint split |
| Train subjects | 101-107 (7 subjects) |
| Val subjects | (from train split — 12.5%) |
| Test subject | 108 |
| AUTOROLE_DATA_ROOT | `/home/appuser/projects/datasets` |
| PAMAP2 data path | `/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset` |
| Metrics | macro-F1, accuracy, per-class F1 |
| Window | 2.0 sec (100 samples at 50Hz) |
| Stride | 1.0 sec (50 samples at 50Hz) |
| Classes | 12 (activities 1-12) |

### Parser: PAMAP2Parser

**Module**: `swarm_sense.datasets.parsers.pamap2`

**Main entry point**: `parse_pamap2(root: Path, window_sec=5.12, stride_sec=2.56, filter_activities=True)`

**Key functions**:
- `parse_pamap2_dat(root)` → raw dict with `raw_X, y, timestamps, activity_ids, heart_rate, subject_id, split`
- `window_pamap2_data(raw_data, window_sec, stride_sec)` → windowed dict with `X(B,W,27), y, split`

**Important**: The built-in `parse_pamap2` uses subject % 10 for split assignment (subjects 108, 109 → test). For this phase, use subjects 101-107 for training and subject 108 for testing directly.

**Data Access Rules**:
- Do NOT copy PAMAP2 data into AutoRole
- Do NOT commit datasets to git
- Use `AUTOROLE_DATA_ROOT=/home/appuser/projects/datasets`
- Parser reads from read-only mount at `/home/appuser/projects/datasets`

---

## Phase 4.10 Layer 2: Pareto Analysis

### Known Board Facts (from Phase 4.8)

| Candidate | Latency | Arena | PAMAP2 macro-F1 |
|-----------|---------|-------|-----------------|
| CNN1D_SMALL_INT8 | 38615us | 64KB | **0.9467** |
| CNN1D_TINY_INT8 | 38619us | 64KB | 0.7347 |
| dscnn_memsafe_tiny_stride4_int8 | 85904us | 64KB | 0.9345 |
| dscnn_memsafe_micro_int8 | 98919us | 64KB | 0.7851 |
| DS-CNN_V2_TINY_INT8 | 340380us | 128KB | 0.9446 |

### Pareto Decision Logic

1. **If CNN1D_SMALL remains best accuracy + latency**: keep as production default
2. **If NAS candidate has macro_F1 >= CNN1D_SMALL + 1pp (>= 0.9567) and arena <= 80KB**: mark board-test candidate
3. **If candidate is much faster (>2x) but slightly lower accuracy (<1pp)**: mark latency-specialist
4. **If only 1-seed pilot completed**: mark caveated (insufficient statistical power)

### Pareto Visualization Requirements

Generate accuracy vs latency scatter plot with:
- X-axis: board_latency_us (log scale)
- Y-axis: macro-F1
- Baseline reference lines for CNN1D_SMALL (0.9467) and CNN1D_TINY (0.7347)
- Pareto frontier highlighted

---

## Success Criteria

- [ ] Real-data macro-F1 table for all baseline + NAS candidates (4 baselines + 10 NAS = 14 rows)
- [ ] Pareto frontier visualization (accuracy vs latency scatter)
- [ ] Updated `docs/planning/phase4_10_next_board_candidates.md` with board-test recommendations
- [ ] Decision: whether CNN1D_SMALL_INT8 remains production default
- [ ] Phase 4.10 completion report with production recommendation

---

## No-Data-Commit Rule

Raw PAMAP2 data must never be committed to git. Only:
- Parser output summaries (window counts, label distributions)
- Accuracy tables (numerical results only)
- Configuration files referencing data paths (not data itself)
- Per-class F1 breakdowns (numerical)

---

## Layer 1 Training Command (Pilot)

```bash
# Verify data access first
python3 -c "
from pathlib import Path
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2_dat, window_pamap2_data
root = Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset')
raw = parse_pamap2_dat(root, filter_activities=True)
print('Subjects:', sorted(set(raw['subject_id'])))
print('Total samples:', raw['raw_X'].shape[0])
print('Classes:', sorted(set(raw['y'])))
"

# Run baseline CNN1D_SMALL training (pilot, 1 seed)
cd /home/appuser/projects/AutoRole && \
/opt/conda/bin/python -m swarm_sense.training.train_candidate \
    --candidates docs/planning/phase4_10_workstreams/nas_config/phase4_10_candidate_train_list.csv \
    --filter "baseline_cnn1d_small" \
    --dataset pamap2 \
    --data-root /home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset \
    --epochs 20 \
    --seeds 1 \
    --out docs/planning/phase4_10_workstreams/baseline_training/cnn1d_small_results.csv
```

---

## Next: Phase 4.10 Execution Readiness

See `docs/planning/phase4_10_workstreams/planning/phase4_10_execution_readiness.md`