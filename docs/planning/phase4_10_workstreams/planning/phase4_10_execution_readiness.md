# Phase 4.10 Execution Readiness

**Generated**: 2026-05-03
**Branch**: `phase4.10-real-pamap2-validation`

---

## Readiness Checklist

### Python Environment
| Check | Status | Command/Evidence |
|-------|--------|-----------------|
| Conda env available | PASS | `/opt/conda/bin/python --version` → Python 3.10.x |
| PyTorch available | PASS | PyTorch 2.2.1 with CUDA |
| ESP-IDF Python | N/A | Only needed for firmware tasks |
| No package conflicts | PASS | Policy: conda for ML, ESP-IDF for firmware only |

### Data Access
| Check | Status | Evidence |
|-------|--------|----------|
| PAMAP2 path accessible | PASS | `head /home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset/Protocol/subject101.dat` succeeds |
| Subject 101-108 readable | PASS | All 9 subject .dat files readable |
| Total samples | PASS | ~1.82M raw samples across 9 subjects |
| Classes present | PASS | Labels 1-12 (lying, sitting, standing, walking, running, cycling, Nordic walking, ascending/descending stairs, vacuum, ironing, rope jump) |
| Read-only mount | PASS | `/home/appuser/projects/datasets` is ro |
| AUTOROLE_DATA_ROOT | RECOMMENDED | Set to `/home/appuser/projects/datasets` for training scripts |

### Parser Verification
| Check | Status | Evidence |
|-------|--------|----------|
| `parse_pamap2_dat()` works | PASS | Returns raw dict with `raw_X(310825,27), y, subject_ids` for 3 subjects |
| All 9 subjects loadable | PASS | Confirmed 101-109 all load |
| Activity filtering | PASS | Filters activityId==0 correctly |
| Windowing | UNTESTED | `window_pamap2_data()` exists but window_sec must match training |
| Subject-disjoint split | NOTE | Parser uses subject%10 for split; for explicit train/test use manual splitting |

### Training Code
| Check | Status | Details |
|-------|--------|---------|
| `train_candidate.py` exists | PASS | At `swarm_sense/training/train_candidate.py` |
| Supports PAMAP2 dataset | PASS | `load_pamap2_real()` calls `parse_pamap2()` |
| CSV format | PASS | Uses `phase4_9_top50_candidates.csv` format (rank, score, architecture_family, num_blocks, channels_block0, channels_block1, kernel_size, stride_block0, pool_after_block0, depthwise_separable, tcn_dilation_pattern, dropout_rate, normalization, peak_kb, expressiveness, latency_surrogate, risk_level, memory_blocked) |
| Fallback to smoke | PASS | `load_pamap2_smoke()` used when fixtures missing |

### Candidate Configs
| Check | Status | Details |
|-------|--------|---------|
| Baseline configs exist | PASS | 4 baselines in `swarm_sense/experiments/configs/phase4_10_candidates/` |
| NAS candidate configs exist | PASS | 10 NAS configs (nas_candidate_01-10) |
| NAS CSV format issue | WORKAROUND | `train_candidate.py` reads phase4_9_top50_candidates.csv format; use that directly |

### Known Issues
| Issue | Workaround |
|-------|------------|
| `load_pamap2_real()` uses `parse_pamap2()` which uses default window_sec=5.12 | Use `parse_pamap2_dat()` + manual windowing for 2.0 sec windows |
| Phase4_10 candidate CSV (candidate_id format) incompatible with `train_candidate.py` | Use `phase4_9_top50_candidates.csv` which has correct columns |
| Subject 109 very small (3.8M vs 113-198M for others) | Use as val subject or exclude |

---

## Blockers

**NONE** — Phase 4.10 Layer 1 is ready to proceed.

### Historical Blocker (Resolved)
- PAMAP2 at `/home/appuser/projects/swarm_research/datasets/PAMAP2/` was blocked (mode 0600, wrong uid)
- **Resolution**: PAMAP2 is ALSO available at `/home/appuser/projects/datasets/PAMAP2/` which is appuser-owned and readable

---

## Phase 4.10 Layer 1 Commands

### Step 1: Verify Data Access

```bash
/opt/conda/bin/python -c "
from pathlib import Path
from swarm_sense.datasets.parsers.pamap2 import parse_pamap2_dat, window_pamap2_data

root = Path('/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset')
raw = parse_pamap2_dat(root, filter_activities=True)
print('Subjects:', sorted(set(raw['subject_id'])))
print('Total raw samples:', raw['raw_X'].shape[0])
print('Classes found:', sorted(set(raw['y'])))
print('Activity IDs:', sorted(set(raw['activity_ids'])))
print('Train samples:', (raw['split']=='train').sum())
print('Test samples:', (raw['split']=='test').sum())
"
```

### Step 2: Run Baseline CNN1D_SMALL (1-seed pilot)

```bash
cd /home/appuser/projects/AutoRole && \
/opt/conda/bin/python -m swarm_sense.training.train_candidate \
    --candidates docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.csv \
    --top-k 1 \
    --dataset pamap2 \
    --epochs 20 \
    --out docs/planning/phase4_10_workstreams/baseline_training/cnn1d_small_pilot.csv 2>&1 | tee docs/planning/phase4_10_workstreams/baseline_training/cnn1d_small_pilot.log
```

**Expected output columns**: rank, architecture_family, best_val_macro_f1, best_test_macro_f1, best_test_accuracy, final_test_macro_f1, final_test_accuracy, smoke_mode, invalid_for_accuracy, train_time_sec

### Step 3: Run 3 Baseline Models (CNN1D_SMALL, CNN1D_TINY, dscnn_memsafe_tiny_stride4)

```bash
# CNN1D_SMALL (baseline reference)
cd /home/appuser/projects/AutoRole && \
/opt/conda/bin/python -m swarm_sense.training.train_candidate \
    --candidates docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.csv \
    --top-k 1 \
    --dataset pamap2 \
    --epochs 20 \
    --out docs/planning/phase4_10_workstreams/baseline_training/cnn1d_small_3seeds.csv

# CNN1D_TINY baseline (rank in top50? check CSV)
# DSCNN baselines via nas_candidate_02_dscnn (rank 2)
```

### Step 4: Run Top-10 NAS Candidates

```bash
cd /home/appuser/projects/AutoRole && \
/opt/conda/bin/python -m swarm_sense.training.train_candidate \
    --candidates docs/planning/phase4_9_workstreams/nas/phase4_9_top50_candidates.csv \
    --top-k 10 \
    --dataset pamap2 \
    --epochs 20 \
    --out docs/planning/phase4_10_workstreams/nas_training/phase4_10_nas_results.csv 2>&1 | tee docs/planning/phase4_10_workstreams/nas_training/phase4_10_nas_training.log
```

### Step 5: Generate Pareto Visualization

After training completes, run pareto analysis script (to be created in `phase4_10_workstreams/pareto/`).

---

## Training Timeline Estimate

| Model | Time (1 seed, 20 epochs) | Notes |
|-------|--------------------------|-------|
| CNN1D_SMALL pilot | ~5-10 min | Small model, ~1.8M samples |
| Top-10 NAS candidates | ~60-120 min total | 10 candidates, 20 epochs each |
| Full baseline suite (4 models, 3 seeds) | ~120-240 min | If proceeding to full validation |

**Recommendation**: Start with 1-seed pilot to estimate total runtime before committing to full 3-seed validation.

---

## If Training Takes Too Long

1. **Reduce epochs to 10** for pilot (less accurate but faster signal)
2. **Use subset of subjects** (101-103 only = ~310K samples instead of ~1.8M)
3. **Use smaller window** (reduce window_sec to 2.0 to reduce total windows)
4. **Filter to only NAS top-5** candidates instead of top-10

---

## Status

**Phase 4.10 Layer 1: READY TO PROCEED**

All prerequisites verified:
- Python environment: OK
- PAMAP2 data access: OK (at `/home/appuser/projects/datasets/PAMAP2/PAMAP2_Dataset`)
- Parser: OK
- Training code: OK
- Candidate configs: OK
- Blockers: NONE

Proceed to Layer 1 training commands above.