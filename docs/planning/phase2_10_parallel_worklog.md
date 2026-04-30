# Phase 2.10 Parallel Worklog

**Date**: 2026-04-27
**Phase**: Phase 2.10 — PAMAP2 Stable Multi-Node RD Sweep

## Workstreams

### Workstream 1: stable-sweep-config-agent
**Responsibility**: Configure and plan the execution matrix

**Inputs**:
- `docs/planning/phase2_9_results.md`
- `swarm_sense/experiments/configs/phase2_9_pamap2_corrected_pilot.yaml`
- `swarm_sense/experiments/representation_rate_distortion/multinode.py`

**Tasks**:
- A: Create `phase2_10_pamap2_stable_rd.yaml` with:
  - Stage 1: MLP × epochs 5/10 × reps label_only/topk_logits/full_logits × bits 4/8/16 × top_k 1/2/3
  - Stage 2: DS-CNN × epoch 5 × reps label_only/full_logits × bits 8 × top_k 1
- B: Verify `--config` format compatibility with multinode CLI
- C: Create execution plan (which runs to execute in what order)
- D: Estimate runtime (MLP 5 epochs ~15s, DS-CNN ~60s per rep)
- E: Propose smaller staged plan if matrix is too large

**Output**: `swarm_sense/experiments/configs/phase2_10_pamap2_stable_rd.yaml`

---

### Workstream 2: execution-agent
**Responsibility**: Run dry-run, Stage 1, Stage 2, subject_disjoint probe

**Inputs**:
- Phase 2.10 config from stable-sweep-config-agent
- NPZ path: `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz`
- Fixed: normalization (NaN→0), topk_logits format (N,k,2), window_random split

**Tasks**:
- A: Dry-run to verify matrix
- B: Execute Stage 1 (MLP, epochs 5/10, all reps/bits/top_k combinations)
- C: Execute Stage 2 (DS-CNN, epoch 5, label_only+full_logits, bits 8, top_k 1)
- D: Execute subject_disjoint probe (MLP, subject_disjoint, label_only+full_logits, bits 8, epoch 5)
- E: Handle failures gracefully — save partial results, record failure reasons
- F: Collect all results.csv into single combined CSV

**Execution Plan**:
```bash
# Stage 1 — MLP × epochs 5/10 × 3 reps × 3 bits × 3 top_k
# This is 3 reps × 3 bits × 3 top_k × 2 epoch settings = 54 runs
# → Execute as individual CLI calls since --config doesn't sweep arrays

# Better: Execute per (representation, epochs) combo
# Each combo: 3 bits × 3 top_k = 9 runs per (rep, epoch)
# 3 reps × 2 epochs × 9 = 54 runs... that's a lot

# Simplified Stage 1: MLP only, key combinations
# epoch=5: label_only(bits=4) + topk_logits(bits=4,8,16;k=1,2,3) + full_logits(bits=4,8,16)
# epoch=10: label_only(bits=4) + topk_logits(k=1) + full_logits(bits=4,8)
```

**Output**: `/tmp/phase2_10_pamap2_stable_rd_exec/` with results.csv + json

---

### Workstream 3: rd-analysis-agent
**Responsibility**: Analysis of stable sweep results

**Inputs**:
- `/tmp/phase2_10_pamap2_stable_rd_exec/results.csv`
- `/tmp/phase2_10_subject_disjoint_probe/results.csv`
- Phase 2.9 corrected results

**Tasks**:
- A: Run pareto CLI:
  ```bash
  python -m swarm_sense.experiments.analysis.pareto \
    --inputs /tmp/phase2_10_pamap2_stable_rd_exec/results.csv,/tmp/phase2_10_subject_disjoint_probe/results.csv \
    --out /tmp/phase2_10_analysis
  ```
- B: Interpret results to answer:
  1. Is Phase 2.9 trend stable across epochs 5→10?
  2. MLP vs DS-CNN: which is better for PAMAP2 multi-node?
  3. topk k=2/3: does it improve F1/bit tradeoff?
  4. full_logits F1 gain vs bit cost: is it worth it?
  5. label_only: still the bit-efficient baseline?
  6. subject_disjoint probe: how hard is cross-subject?
- C: Write `docs/planning/phase2_10_results.md`

**Output**: `/tmp/phase2_10_analysis/` with normalized_results.csv, pareto_frontier.csv, analysis_report.md

---

### Workstream 4: docs-test-agent
**Responsibility**: Tests, docs, planning file updates

**Inputs**:
- All Phase 2.10 execution results
- Phase 2.9 results and Phase 2.10 results

**Tasks**:
- A: Run compileall + pytest -q
- B: Update `docs/planning/current_task.md` (Phase 2.10 in progress → complete)
- C: Update `docs/planning/progress.md` with Phase 2.10 session log
- D: Update `docs/planning/findings.md` with Phase 2.10 technical findings
- E: Verify no datasets/ writes, no hardcoded paths
- F: Create phase2_10_results.md final content (coordinate with rd-analysis-agent)

**Output**: Updated planning docs, test results

---

## Execution Constraints

1. **Runtime budget**: If Stage 1 exceeds 30 min, downgrade to reduced matrix
2. **No datasets/ writes**: All output to /tmp or artifacts/
3. **Partial results OK**: If DS-CNN fails, save MLP results and document failure
4. **Hardcoded paths**: Only `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz` is acceptable since it's a derived artifact path (not in datasets/)

---

## Acceptance Criteria

1. Phase 2.10 config exists at `swarm_sense/experiments/configs/phase2_10_pamap2_stable_rd.yaml`
2. dry-run passes (no config errors)
3. Stage 1 MLP execute completes (all reps × bits × top_k × epoch combos)
4. Stage 2 DS-CNN attempted (success or documented failure)
5. subject_disjoint probe executed
6. Analysis output generated
7. phase2_10_results.md created
8. compileall + pytest pass
9. No datasets/ writes
10. No hardcoded source data paths
