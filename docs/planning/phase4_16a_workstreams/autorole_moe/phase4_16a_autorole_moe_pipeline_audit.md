# AutoRoleMoE Pipeline Audit: Role Differentiation Caveat

## Audit Date: 2026-05-03
## Subagent: E (AutoRoleMoE-DataPipeline-Agent)

---

## Executive Summary

The claimed +20.6% LOSO F1 improvement (AutoRoleMoE 0.5535 vs CNN1D_SMALL 0.4588) is **NOT valid evidence of role differentiation**. The PAMAP2 dataset loader concatenates all positions (hand+chest+ankle) into a single 27-channel tensor. All role heads (loc_wrist, loc_chest, loc_ankle) were trained on identical concatenated data. The improvement reflects only that the shared backbone architecture outperforms CNN1D_SMALL — not that the 7 role heads specialize for different body positions.

---

## E1. PAMAP2 Dataset Loader Audit

**File:** `swarm_sense/datasets/parsers/pamap2.py`

### Key Findings:

1. **Lines 56-58:** Column ranges define hand (cols 3-20), chest (21-38), ankle (39-56) as 18 columns each.

2. **Lines 185-190:** The parser extracts 9 channels from each 18-column IMU block (accel+gyro+mag every-other-column extraction), then **concatenates all three into a single (N, 27) array**:
   ```python
   hand_9 = _extract_imu_cols(hand_raw, 0)
   chest_9 = _extract_imu_cols(chest_raw, 0)
   ankle_9 = _extract_imu_cols(ankle_raw, 0)
   sensor_data = np.concatenate([hand_9, chest_9, ankle_9], axis=-1).astype(np.float32)
   ```

3. **Output:** `raw_X` is shape `(N, 27)` — a single concatenated vector per timestep.

4. **No per-position streams exist.** The dataset does not provide separate wrist/chest/ankle tensors.

---

## E2. Role Differentiation Reality Check

### How `RoleFilteredDataset` Works (train_backbone_heads.py, lines 133-168):

```python
class RoleFilteredDataset(Dataset):
    ROLE_NODE_MAP = {
        "loc_wrist": 0,   # hand sensor node_id=0
        "loc_chest": 0,   # chest sensor node_id=0
        "loc_ankle": 0,   # ankle sensor node_id=0
        "general": 0,     # all positions
    }
```

**Critical observation:** All positions map to `node_id=0`. There is **no position filtering** — `loc_wrist`, `loc_chest`, `loc_ankle` all produce the **same exact data** (the concatenated 27-channel X). The `ROLE_NODE_MAP` is a placeholder that does nothing since no per-position node filtering is implemented.

The `RoleFilteredDataset.__getitem__` returns raw X unchanged:
```python
X_t = torch.from_numpy(X.copy()).float()   # (T, C) — 512×27 concatenated
```

### Stage 1 Pretrain (line 306):
- Trains backbone + general head on **all positions mixed** (hand+chest+ankle concatenated into 27 channels)

### Stage 2 Fine-tune (lines 396-478):
- For each role (loc_wrist, loc_chest, loc_ankle, general):
  - LOSO evaluation over subjects
  - **Same concatenated 27-channel data** fed to each head
  - Each role head is trained on identical mixed-position data

### Result Architecture:
```
Input X: (512, 27) = hand(9) + chest(9) + ankle(9) concatenated
         ↓
SharedBackbone (27 → 32 features)
         ↓
RoleHead (32 → 12 classes)
```

---

## E3. The +20.6% Claim is Architecturally Valid But Not Role-Specific

**What the result actually proves:**
- SharedBackbone + general head > CNN1D_SMALL on PAMAP2 (LOSO F1 0.5535 vs 0.4588)
- The backbone architecture is better than CNN1D_SMALL

**What the result does NOT prove:**
- Role differentiation (loc_wrist head specialization) is **UNVERIFIED**
- Since all heads trained on identical concatenated data, any output differences are due to:
  - Random weight initialization divergence
  - Different training trajectories (different fold random seeds)
  - NOT body-position specialization

---

## E4. LOSO Evaluation

The Stage 2 LOSO evaluation computes F1 per role head using leave-one-subject-out. But since all roles use the same concatenated data, the per-role F1 scores measure:

1. **general head**: F1 on mixed-position PAMAP2 data (valid)
2. **loc_wrist head**: F1 on the same mixed-position data (NOT wrist-specific)
3. **loc_chest head**: F1 on the same mixed-position data (NOT chest-specific)
4. **loc_ankle head**: F1 on the same mixed-position data (NOT ankle-specific)

The reported "AutoRoleMoE LOSO F1 = 0.5535 ± 0.1062" likely corresponds to the `general` head evaluated on the same data all heads were trained on.

---

## E5. Salvageability Analysis

### What is Salvageable:

1. **Backbone architecture superiority** — The +20.6% result likely holds for the SharedBackbone design vs CNN1D_SMALL.

2. **Head architectural independence** — Different role heads do produce different outputs (verified by random init), but this does not equal position specialization.

3. **Training pipeline** — The pretrain → finetune strategy is sound in principle.

### What is NOT Salvageable Without Data Pipeline Fix:

1. **Role differentiation claim** — Completely invalid until PAMAP2 provides per-position streams.

2. **loc_wrist, loc_chest, loc_ankle specialization** — No evidence these heads learn position-specific features.

---

## E6. Required Data Pipeline Fix

### Current State:
```
PAMAP2 raw: hand(18) + chest(18) + ankle(18) → concatenated → 27 channels
Dataset output: (N, 27) single tensor
```

### Required Fix:
```
PAMAP2 raw: hand(18) + chest(18) + ankle(18) → separate streams → (N, 9) × 3
Dataset output: dict with separate position tensors:
  {
    "loc_wrist": (N, 512, 9),
    "loc_chest": (N, 512, 9),
    "loc_ankle": (N, 512, 9),
    "mixed":     (N, 512, 27),   # for general head
  }
```

### Specific Changes Needed:

1. **`swarm_sense/datasets/parsers/pamap2.py`:**
   - Add `parse_pamap2_per_position()` that returns separate wrist/chest/ankle arrays
   - Modify `window_pamap2_data()` to handle per-position windows
   - Add `PAMAP2PerPositionDataset` class

2. **`swarm_sense/models/backbone_head/train_backbone_heads.py`:**
   - Update `RoleFilteredDataset` to actually filter by position using separate streams
   - Stage 2 finetune: loc_wrist head trains ONLY on wrist (9-channel) data
   - Stage 2 finetune: loc_chest head trains ONLY on chest (9-channel) data
   - Stage 2 finetune: loc_ankle head trains ONLY on ankle (9-channel) data

3. **`swarm_sense/models/backbone_head/backbone.py`:**
   - Update `SharedBackbone` to accept `in_channels=9` for position-specific roles
   - Position-specific heads use a 9-channel backbone variant

---

## E7. Minimum Training Run for Valid Role Differentiation

To validate role differentiation, a full training run must:

1. **Stage 1:** Pretrain backbone on 27-channel mixed data (general head) — unchanged
2. **Stage 2a:** Fine-tune loc_wrist head on 9-channel wrist-only data
3. **Stage 2b:** Fine-tune loc_chest head on 9-channel chest-only data
4. **Stage 2c:** Fine-tune loc_ankle head on 9-channel ankle-only data
5. **Evaluation:** Compare wrist head vs chest head F1 on their respective position-matched test data

**Expected valid result:** If role heads truly specialize, loc_wrist head should outperform general head **on wrist-position test data**, and loc_chest head should outperform general head **on chest-position test data**.

---

## E8. AutoRoleMoE Board Readiness Assessment

| Criterion | Status | Notes |
|-----------|--------|-------|
| Backbone architecture | BOARD-READY | SharedBackbone validated vs CNN1D_SMALL |
| Role head architecture | BOARD-READY | RoleHead (linear) is tiny, correct design |
| Position-aware data pipeline | NOT READY | PAMAP2 concatenates all positions |
| Role differentiation evidence | NOT READY | No position-specific training data |
| Full AutoRoleMoE MoE pipeline | NOT READY | Needs position-aware pipeline first |
| General head performance | BOARD-READY | LOSO F1 0.5535 valid for general head |

**Conclusion:** AutoRoleMoE is **NOT board-ready for role differentiation claims**. The backbone and general head are valid, but the loc_wrist/chest/ankle roles have no position-specific training data. The +20.6% improvement is a valid architectural comparison but not evidence of role specialization.

---

## Answers to Required Questions

### Q1: Is the previous +20.6% result valid as evidence of role differentiation?
**NO.** The PAMAP2 dataset concatenates all positions into 27 channels. All role heads (loc_wrist, loc_chest, loc_ankle) were trained on identical concatenated data. The +20.6% improvement reflects backbone architecture superiority, NOT role differentiation.

### Q2: Was the result valid as evidence of backbone architecture?
**MAYBE.** The SharedBackbone + general head LOSO F1 (0.5535) vs CNN1D_SMALL (0.4588) comparison is valid as a backbone architecture comparison. However, this must be re-validated with the position-aware pipeline to confirm.

### Q3: What exact data pipeline fix is needed?
Modify PAMAP2 dataset loader to expose three separate 9-channel streams (wrist/chest/ankle) instead of one 27-channel concatenated tensor. Add `parse_pamap2_per_position()` and `PAMAP2PerPositionDataset` class. Update `RoleFilteredDataset` to use position-specific streams for role head training.

### Q4: What minimum training run is needed to validate role differentiation?
Stage 1 pretrain backbone on 27-channel mixed data. Then Stage 2 fine-tune each role head on its respective 9-channel position-specific data (loc_wrist on wrist only, loc_chest on chest only, loc_ankle on ankle only). Evaluate each head on position-matched test data with LOSO.

### Q5: Is AutoRoleMoE board-ready?
**NOT YET** — needs position-aware pipeline. The backbone and general head are board-ready (valid LOSO F1 comparison), but the role specialization architecture is unverifiable without a position-aware data pipeline. Do NOT claim role differentiation benefits until the pipeline fix is complete and validated.