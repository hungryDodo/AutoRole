# Phase 2.9 Parallel Worklog

**Date**: 2026-04-27
**Phase**: Phase 2.9 — PAMAP2 Corrected Pilot RD

## Workstreams

### Workstream 1: corrected-pilot-execution-agent
**Responsibility**: Phase 2.9 corrected pilot execution

**Inputs**:
- `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz` (existing preprocessed NPZ)
- Phase 2.85 bug fixes (normalization.py, node_models.append fix, data_loader.py split modes)
- `phase2_85_results.md` findings

**Tasks**:
- A: Create `phase2_9_pamap2_corrected_pilot.yaml` config
- B: Verify NPZ exists, if not regenerate from PAMAP2 ZIP workaround
- C: Execute corrected pilot with MLP
- D: Execute DS-CNN pilot if time permits
- E: Validity checks (train loss下降, 无NaN, F1 > Phase 2.8 floor)
- F: Generate results.csv + results.json

**Output**: `/tmp/phase2_9_pamap2_corrected_pilot/` with results.csv + results.json

---

### Workstream 2: validity-analysis-agent
**Responsibility**: Compare Phase 2.8 invalidated vs Phase 2.9 corrected results

**Inputs**:
- `docs/planning/phase2_8_results.md`
- `docs/planning/phase2_85_results.md`
- Phase 2.9 corrected pilot results

**Tasks**:
- A: Mark Phase 2.8 results as INVALIDATED in `phase2_8_results.md`
- B: Update `findings.md` with invalidation note
- C: Compare Phase 2.8 (floor) vs Phase 2.9 (corrected) fusion_f1
- D: Assess whether normalization + class weighting fixed the learning problem
- E: Document representation/bit tradeoff observations

**Output**: Updated `phase2_8_results.md`, updated `findings.md`, comparison analysis

---

### Workstream 3: docs-test-agent
**Responsibility**: Documentation updates, tests, planning files

**Inputs**:
- All Phase 2.85 files
- Phase 2.9 corrected pilot results
- `current_task.md`, `progress.md`, `findings.md`

**Tasks**:
- A: Update `docs/planning/current_task.md` with Phase 2.9 status
- B: Update `docs/planning/progress.md` with Phase 2.9 session log
- C: Create `docs/planning/phase2_9_results.md`
- D: Update `swarm_sense/experiments/README.md` with Phase 2.9 CLI additions
- E: Run compileall + pytest -q
- F: Verify no datasets/ writes, no hardcoded absolute paths

**Output**: Updated planning docs, test results

---

## Configuration for Corrected Pilot

```yaml
# MLP corrected pilot
dataset: pamap2
model: mlp
num_nodes: 3
epochs: 5
representations:
  - label_only
  - topk_logits
  - full_logits
bits: [4, 8, 16]
top_k: [1, 2]
split_mode: window_random
normalize: zscore
class_weight: balanced
num_classes: auto
limit_train_samples: 1024
limit_test_samples: 512
seed: 0
out: /tmp/phase2_9_pamap2_corrected_pilot
execute: true
```

---

## Execution Command

```bash
python -m swarm_sense.experiments.representation_rate_distortion.multinode \
  --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \
  --model mlp \
  --num-nodes 3 \
  --epochs 5 \
  --representations label_only,topk_logits,full_logits \
  --bits 4,8,16 \
  --top-k 1,2 \
  --out /tmp/phase2_9_pamap2_corrected_pilot \
  --num-classes auto \
  --normalize zscore \
  --split-mode window_random \
  --class-weight balanced \
  --execute
```

---

## Acceptance Criteria

1. Phase 2.8 invalidation written into `phase2_8_results.md` and `findings.md`
2. Corrected pilot config exists at `swarm_sense/experiments/configs/phase2_9_pamap2_corrected_pilot.yaml`
3. Corrected pilot executes successfully
4. `results.csv` and `results.json` generated in output directory
5. No NaN training failure
6. F1 above Phase 2.8 floor (0.05)
7. Analysis output generated via pareto CLI
8. pytest -q passes
9. compileall passes
10. No datasets/ writes
11. No hardcoded absolute paths in code

---

## Risks

1. **NPZ path may not exist**: If `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz` not found, regenerate from PAMAP2 ZIP workaround
2. **DS-CNN may be slow**: Prioritize MLP corrected pilot; DS-CNN optional
3. **NaN in training**: Despite normalization, 0.31% NaN in raw data may cause issues — monitor closely
4. **Window_random split**: All labels in both train+test — no class coverage mismatch, but less realistic
5. **Results to /tmp only**: No datasets/ writes per constraint
