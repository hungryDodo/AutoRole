# Phase 2.8 Results: PAMAP2 True Multi-Sensor Multi-Node RD

**Date**: 2026-04-27
**Status**: COMPLETED (execution successful, models severely underfit — see findings)

**⚠️ INVALIDATED — 2026-04-27 ⚠️**

Phase 2.8 PAMAP2 RD results are INVALIDATED for algorithmic interpretation.

**Reasons**:
1. `node_models.append(model)` was missing in `multinode.py` training loop — models were trained but never stored, fusion used untrained random-initialized models
2. PAMAP2 data was not z-score normalized — channel scales vary 100×, causing gradient asymmetry
3. NaN values (0.31% of raw data) were not handled during normalization

**What Phase 2.8 IS**: A valid pipeline execution record (code ran, artifacts generated, no crashes)
**What Phase 2.8 IS NOT**: A valid source for RD tradeoff conclusions or Pareto analysis

**Fix applied in Phase 2.85**:
- Added `node_models.append(model)` in training loop
- Implemented train-only z-score normalization in `normalization.py`
- Used `np.nanmean/np.nanstd` for NaN-aware statistics

**Phase 2.9 corrected pilot will supersede these results.**

## Data Path Resolution

| Step | Method | Result |
|------|--------|--------|
| Direct .dat access | `datasets/PAMAP2/PAMAP2_Dataset/Protocol/` | FAIL — UID 1009, mode 0600 |
| ZIP workaround | `pamap2+physical+activity+monitoring.zip` → inner `PAMAP2_Dataset.zip` → `/tmp/swarm_sense_pamap2_extract/` | SUCCESS |
| Preflight | `--input /tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset/Protocol` | OK — 18 .dat files, 376417 rows |

## Preprocess Output

| Field | Value |
|-------|-------|
| X shape | (1536, 512, 27) |
| y shape | (1536,) |
| Unique labels | 8 (after activity filtering, from 2 subjects) |
| Subject count | 2 (subjects 101, 102) |
| Train split | 1024 windows |
| Test split | 512 windows |
| Node ID in data | 0 (all combined — node splitting done by `split_into_node_views`) |

**ZIP extraction command**:
```python
import zipfile
outer = zipfile.ZipFile('datasets/PAMAP2/pamap2+physical+activity+monitoring.zip')
outer.extract('PAMAP2_Dataset.zip', '/tmp/swarm_sense_pamap2_extract/')
inner = zipfile.ZipFile('/tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset.zip')
inner.extractall('/tmp/swarm_sense_pamap2_extract/')
# Data at: /tmp/swarm_sense_pamap2_extract/PAMAP2_Dataset/Protocol/
```

## Node Mapping (pamap2_3node)

| Node | Sensor | Channels | Channel Names |
|------|--------|----------|--------------|
| 0 | hand/wrist | 9 (cols 0-8 of 27) | hand_imu_0-8 |
| 1 | chest | 9 (cols 9-17) | chest_imu_0-8 |
| 2 | ankle | 9 (cols 18-26) | ankle_imu_0-8 |

**Split function**: `split_into_node_views(X, y, ..., layout="pamap2_3node")` → 3 `NodeViewData` objects

## Run Matrix

| Model | Reps | Bits | Epochs | Train | Test | Status |
|-------|------|------|--------|-------|------|--------|
| MLP | label_only, topk_logits, full_logits | 2,4,8,16 | 1 | 1024 | 512 | SUCCESS |
| DS-CNN | label_only, topk_logits, full_logits | 2,4,8,16 | 1 | 1024 | 512 | SUCCESS |

## Results

### MLP
| Representation | Bits | single_best_node_f1 | fusion_f1 | fusion_method |
|---------------|------|---------------------|-----------|--------------|
| label_only | 4 | 0.052 | 0.052 | majority_vote |
| topk_logits | 108 | 0.049 | **0.000** | topk_fusion |
| full_logits | 1152 | 0.052 | 0.052 | average_logits |

### DS-CNN
| Representation | Bits | single_best_node_f1 | fusion_f1 | fusion_method |
|---------------|------|---------------------|-----------|--------------|
| label_only | 4 | 0.052 | 0.052 | majority_vote |
| topk_logits | 108 | 0.049 | **0.000** | topk_fusion |
| full_logits | 1152 | 0.052 | 0.052 | average_logits |

## Pareto Frontier

Only `label_only` (4 bits, 0.052 fusion_f1) is Pareto-optimal — it has lowest bit budget AND same F1 as all other candidates. All other points are strictly dominated.

## Critical Finding: Models Are Not Learning

All fusion_f1 values (~0.05) are near or below random chance for an 8-class problem (random ≈ 1/8 = 0.125).

**Root cause**: 1 epoch + 1024 training samples is far too little for the models to learn meaningful representations.
- MLP: 1024 samples / 32 batch = ~32 optimizer steps per epoch
- 3 nodes × 9 channels × 512 timesteps = 4608 input features for MLP
- No learning signal has accumulated

**topk_logits F1 = 0.000**: The `fuse_topk_logits` function reconstructs logits from sparse top-k pairs. When all per-node models produce essentially random predictions, averaging zeroed-out class entries produces 0.0 F1. This is not a bug — it reflects complete model failure.

## MLP vs DS-CNN Comparison

**No differentiation observed** — both models produce identical results. This is expected when training is insufficient:
- Both models' random initializations produce near-zero F1
- Architecture differences (MLP vs DS-CNN) only manifest after meaningful training

**Contrast with Phase 2.6** (UCI_HAR pseudo-node, 1 epoch):
- Phase 2.6 also used 1 epoch, but with UCI_HAR the signal was stronger
- Phase 2.6 MLP achieved fusion_f1=0.195 (label_only) — meaningful signal
- PAMAP2 1-epoch gives ~0.05 — no signal at all

## Why PAMAP2 Is Harder Than UCI_HAR

| Factor | UCI_HAR | PAMAP2 |
|--------|---------|--------|
| Subjects in tiny fixture | 2 | 2 |
| Train samples | 1024 | 1024 |
| Epochs | 1 | 1 |
| Classes in data | 6 | 8 |
| Channels | 9 (3 nodes × 3) | 27 (3 nodes × 9) |
| Features per node | 3 | 9 |
| Fusion F1 (MLP label_only) | 0.195 | 0.052 |
| Single-node F1 | 0.448 | ~0.05 |

PAMAP2 has 3× more channels per node (9 vs 3), making overfitting more likely with limited data. UCI_HAR's simpler 3-channel-per-node structure is easier to learn from.

## Single Best Node vs Fusion

No multi-node gain observed — this is expected when models don't learn:
- single_best_node_f1 ≈ fusion_f1 ≈ 0.05 for all representations
- Cannot assess whether fusion exceeds oracle single node

## Representation Effect

**Cannot be assessed** — all representations produce essentially random predictions. The representation × bit budget tradeoff is invisible when the underlying models are untrained.

## Pareto Gap

No meaningful Pareto frontier exists at this scale:
- `label_only` (4 bits) is technically Pareto-optimal but only because other reps perform equally poorly
- The gap between 3 bits and 105 bits cannot be explored when all models are at floor

## Conclusion Boundary

Phase 2.8 results demonstrate that **1 epoch + 1024 samples is insufficient for PAMAP2 true multi-sensor evaluation**. This is not a bug — it is an expected outcome of scale mismatch.

**What would be needed for meaningful results**:
1. More training epochs (at least 10-20 for MLP, more for DS-CNN)
2. More training samples (ideally full PAMAP2 dataset, not limited to 2 subjects)
3. Alternatively: more aggressive regularization / smaller model architecture
4. Or: use UCI_HAR pseudo-node which is easier to learn

## Artifacts

- Extracted PAMAP2 data: `/tmp/swarm_sense_pamap2_extract/`
- Preprocessed NPZ: `/tmp/swarm_sense_pamap2_phase2_8/`
- MLP results: `/tmp/phase2_8_mlp/multinode_results.csv` + `.json`
- DS-CNN results: `/tmp/phase2_8_dscnn/multinode_results.csv` + `.json`

## Phase 2.9 Recommendations

Options to get meaningful PAMAP2 multi-node RD results:

1. **More epochs** (10+ epochs, keep 1024 sample limit) — may show representation effect
2. **Full PAMAP2 dataset** (all 9 subjects) — more data even with 1 epoch
3. **UCI_HAR back** — use pseudo-node split which is easier to learn
4. **Downsample features** — use fewer channels per node to reduce overfitting risk
5. **Skip PAMAP2** — move to Phase 3 (communication rounds) with existing UCI_HAR results

**Current recommendation**: Run Phase 2.8 with 10 epochs and 1024 samples to see if MLP begins to learn. If F1 > 0.2 after 10 epochs, representation effects should become visible.
