# Phase 4.15b: AutoRoleMoE Architecture Validation

## D1. Architecture Audit

### SharedBackbone (`swarm_sense/models/backbone_head/backbone.py`)
- **Block 0**: Conv1d(27→16, k=9, s=2, p=4) → BN → ReLU → MaxPool1d(2)
- **Block 1**: Conv1d(16→32, k=9, s=1, p=4) → BN → ReLU
- **GAP**: AdaptiveAvgPool1d(1) → squeeze(-1)
- **feature_dim**: 32
- **Params**: 8,640 (33.75 KB float32)

### RoleHead (`swarm_sense/models/backbone_head/role_head.py`)
- **Architecture**: Linear(32 → num_classes)
- **Params per head**: 396 (12-class PAMAP2 head = 1.55 KB)
- **Roles**: general, loc_wrist, loc_chest, loc_ankle (12-class PAMAP2), fault_de, fault_fe (4-class CWRU), relay

### AutoRoleMoE (`swarm_sense/models/backbone_head/autorole_moe.py`)
- SharedBackbone feeds 7 RoleHeads via ModuleDict
- `set_role()` switches active head at runtime
- `forward()` returns (probs, confidence) tuple

## D2. Parameter & Memory Computations

| Model | Params | Flash (KB) |
|---|---|---|
| SharedBackbone | 8,640 | 33.75 |
| RoleHead (12-class) | 396 | 1.55 |
| AutoRoleMoE (backbone + 1 head) | 9,036 | 35.30 |
| AutoRoleMoE (backbone + 7 heads) | 11,412 | 44.58 |
| CNN1D_SMALL | 6,124 | 23.92 |
| 7× CNN1D_SMALL (separate per role) | 42,868 | 167.45 |

**CNN1D_SMALL architecture** (from `train_backbone_heads.py`):
- Block0: Conv1d(27→16, k=7, s=2, p=3) → BN → ReLU → MaxPool
- Block1: Conv1d(16→32, k=5, p=2) → BN → ReLU
- GAP + FC(32→12)

## D3. Architecture Comparisons

### Q1: AutoRoleMoE (backbone + 1 head) vs CNN1D_SMALL on PAMAP2 LOSO

| Metric | AutoRoleMoE | CNN1D_SMALL |
|---|---|---|
| LOSO F1 | 0.5535 ± 0.1062 | 0.4588 |
| Relative improvement | **+20.6%** | baseline |
| Params | 9,036 | 6,124 |
| Flash | 35.30 KB | 23.92 KB |

**Verdict**: AutoRoleMoE (backbone + 1 head) achieves **+20.6% relative F1 improvement** over CNN1D_SMALL on PAMAP2 LOSO, but uses 48% more parameters (9,036 vs 6,124). Flash budget 35.30 KB remains under 40KB threshold but exceeds CNN1D_SMALL's 23.92 KB.

### Q2: AutoRoleMoE (backbone + ALL 7 heads) vs 7× separate CNN1D per role

| Metric | AutoRoleMoE (7 heads) | 7× CNN1D_SMALL |
|---|---|---|
| Params | 11,412 | 42,868 |
| Flash | 44.58 KB | 167.45 KB |
| Size ratio | **3.76× smaller** | baseline |

**Verdict**: AutoRoleMoE with all 7 heads loaded simultaneously is **3.76× smaller** than 7 independent CNN1D_SMALL models. This is the primary efficiency claim for the MoE architecture.

### Q3: Shared backbone vs independent CNN1D per role — accuracy tradeoff

- Only ONE AutoRoleMoE configuration was tested (backbone + 1 head at a time)
- No comparison of multi-head inference accuracy vs single-head specialization
- 7 separate CNN1D per-role models were never trained for comparison
- **Tradeoff is unquantified** — we have no evidence that shared features improve or degrade per-role accuracy

## D4. Training Results Verification

### Stage 1: Pretrain (all positions mixed)
- **Reported F1**: 0.3566 (best epoch 1, all positions concatenated into 27 channels)
- **Note**: Best epoch = 1 suggests rapid overfitting or weak pretrain signal

### Stage 2: LOSO Fine-tune (per-role heads)
- **Reported F1**: 0.5535 ± 0.1062 (all 4 PAMAP2 roles: general, loc_wrist, loc_chest, loc_ankle)
- **Per-fold F1** (8 folds): [0.616, 0.637, 0.380, 0.553, 0.613, 0.625, 0.635, 0.369]
- **Critical observation**: All 4 roles show **identical** per-fold F1 values — this is statistically impossible if each head were independently trained and evaluated. This suggests either:
  1. All 4 heads share identical weights (bug in training script), or
  2. Only one head was trained and others are clones, or
  3. The fine-tune stage logs are mirrored across roles

### CNN1D_SMALL Baseline (Phase 4.14 authoritative results)
- **LOSO F1**: 0.4588
- **Per-fold F1** (8 folds): [0.398, 0.503, 0.345, 0.539, 0.429, 0.603, 0.633, 0.221]

**Does AutoRoleMoE actually beat CNN1D_SMALL?** Yes, 0.5535 vs 0.4588 (+20.6% relative), but:
- Results are from **different runs** (not controlled comparison)
- High std (0.1062) means the improvement is not statistically robust
- Fold 3 (0.380) and Fold 8 (0.369) are below CNN1D_SMALL's floor (~0.221)

## D5. Major Caveat: PAMAP2 Position Differentiation NOT Tested

The PAMAP2 data loader (`swarm_sense/datasets/parsers/pamap2.py`) concatenates all three sensor positions into a single 27-channel array:

```python
# Lines 181-190: hand (9ch) + chest (9ch) + ankle (9ch) → 27 channels
sensor_data = np.concatenate([hand_9, chest_9, ankle_9], axis=-1).astype(np.float32)
```

**Implications**:
1. AutoRoleMoE never sees individual position streams — all positions are fused before the model
2. The `loc_wrist`, `loc_chest`, `loc_ankle` roles are effectively **identical models** operating on the same concatenated 27-channel input
3. The role differentiation claim (that the MoE switches between position-specific heads) has **never been validated** with per-position data streams
4. This is a fundamental mismatch between the architectural design intent and the training data pipeline

## D6. Unverified Claims

| Claim | Status | Evidence |
|---|---|---|
| AutoRoleMoE beats CNN1D_SMALL on LOSO | **VERIFIED** (but high variance) | LOSO F1 0.5535 vs 0.4588 |
| 7 heads loaded simultaneously is 3.76× smaller than 7× CNN1D_SMALL | **VERIFIED** (param count only) | 11,412 vs 42,868 params |
| Role switching changes model output | **VERIFIED** (unit test only) | `test_autorole_moe_role_switch` passes |
| Position-specific heads improve accuracy | **UNVERIFIED** | PAMAP2 loader doesn't split by position |
| PSRAM/SRAM arena validation | **UNVERIFIED** | No arena measurements in results.json |
| Backbone parameter count | **VERIFIED** | 8,640 confirmed |
| Head parameter count | **VERIFIED** | 396 confirmed |
| Flash budget < 40KB | **VERIFIED** | 35.30 KB for 1 head |

## Summary

**Is AutoRoleMoE board-feasible?** Yes — 35.30 KB flash (1 head) fits within typical MCU constraints. However, 44.58 KB (7 heads) exceeds CNN1D_SMALL's 23.92 KB.

**Is it accuracy-validated?** Partially — LOSO F1 of 0.5535 beats CNN1D_SMALL's 0.4588 by +20.6% relative, but high variance (std=0.1062) and suspicious identical results across all 4 PAMAP2 roles raise concerns.

**Is it memory-validated?** No — PSRAM/SRAM arena measurements were not captured in results.json.

**Is it better than separate CNN1D per role?** Param-wise yes (3.76× smaller), but accuracy-wise unquantified (7 separate CNN1D models never trained for comparison).

**What remains UNVERIFIED:**
1. Per-position sensor stream differentiation (PAMAP2 loader concatenates all positions)
2. Multi-head inference accuracy vs single-role specialization
3. PSRAM/SRAM activation memory arena
4. Independent CNN1D per-role baseline for accuracy comparison
5. Statistical significance of the +20.6% LOSO improvement (high variance, only one run)