# Phase 2.4: Real-Data Profiling Sweep on UCI_HAR

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Execute a full profiling sweep across 3 models × 3 representations × 4 bit-budgets on preprocessed UCI_HAR real data, validate with compileall + pytest, and update documentation.

**Architecture:** Use the existing `profiling_batch/run.py` orchestration layer with a new sweep config (`phase2_4_sweep.yaml`). The sweep iterates over the full Cartesian product of (mlp, cnn, lstm) × (label_only, topk_logits, full_logits) × (2, 4, 8, 16). Dry-run validates config before full execute.

**Tech Stack:** Python 3, PyTorch, NumPy, `swarm_sense.experiments.profiling_batch.run`, `swarm_sense.experiments.representation_rate_distortion.run`, `swarm_sense.datasets.preprocess`

---

## File Structure

| File | Purpose |
|------|---------|
| `swarm_sense/experiments/configs/phase2_4_sweep.yaml` | Sweep matrix config: 36 runs across all combinations |
| `swarm_sense/docs/planning/phase2_4_plan.md` | This plan |

---

## Task 1: Create Sweep Config

**Files:**
- Create: `swarm_sense/experiments/configs/phase2_4_sweep.yaml`

- [ ] **Step 1: Write the sweep config**

```yaml
# Phase 2.4 Full Sweep Config
# Purpose: Real-data profiling sweep on preprocessed UCI_HAR
#
# Preprocess first (if not already done from Phase 2.3):
#   python -m swarm_sense.datasets.preprocess \
#       --dataset uci_har \
#       --input "/home/appuser/projects/swarm_research/datasets/UCI_HAR/UCI HAR Dataset" \
#       --out /tmp/uci_har_preprocessed \
#       --limit-train 512 --limit-test 256
#
# Dry run:
#   python -m swarm_sense.experiments.profiling_batch.run \
#       --config swarm_sense/experiments/configs/phase2_4_sweep.yaml \
#       --out /tmp/phase2_4_sweep --dry-run
#
# Execute:
#   python -m swarm_sense.experiments.profiling_batch.run \
#       --config swarm_sense/experiments/configs/phase2_4_sweep.yaml \
#       --out /tmp/phase2_4_sweep --execute

experiment:
  name: phase2_4_sweep
  seed: 42

dataset:
  npz_path: /tmp/uci_har_preprocessed/uci_har_windowed.npz

models:
  - mlp
  - cnn
  - lstm

representations:
  - label_only
  - topk_logits
  - full_logits

bit_budgets:
  - 2
  - 4
  - 8
  - 16

training:
  epochs: 5
  batch_size: 32
  lr: 0.001

output:
  base_dir: /tmp/phase2_4_sweep
```

Run: `cat > swarm_sense/experiments/configs/phase2_4_sweep.yaml << 'EOF'\n# Phase 2.4 Full Sweep Config ...\nEOF`
Expected: File created with 36 run combinations (3 models × 3 representations × 4 bit-budgets)

---

## Task 2: Validate Config with Dry-Run

- [ ] **Step 1: Run dry-run to validate config and print planned runs**

Run: `python -m swarm_sense.experiments.profiling_batch.run --config swarm_sense/experiments/configs/phase2_4_sweep.yaml --out /tmp/phase2_4_sweep --dry-run`
Expected: Prints 36 planned runs; no errors

---

## Task 3: Execute Full Sweep

- [ ] **Step 1: Execute all 36 runs**

Run: `python -m swarm_sense.experiments.profiling_batch.run --config swarm_sense/experiments/configs/phase2_4_sweep.yaml --out /tmp/phase2_4_sweep --execute`
Expected: All 36 runs complete; summary JSON + CSV written to `/tmp/phase2_4_sweep/`

---

## Task 4: Run Testing Suite

- [ ] **Step 1: Run compileall**

Run: `python -m compileall -q swarm_sense/`
Expected: No errors

- [ ] **Step 2: Run pytest**

Run: `python -m pytest swarm_sense/ -v --tb=short 2>&1 | tail -30`
Expected: All tests pass

---

## Task 5: Update Documentation

- [ ] **Step 1: Update current_task.md**

Read: `swarm_sense/docs/planning/current_task.md`

Modify `current_task.md` to reflect Phase 2.4 in progress, noting sweep results.

- [ ] **Step 2: Update progress.md**

Add Phase 2.4 entry to `progress.md` with sweep results summary (successful/failed runs, elapsed time).

---

## Self-Review

1. **Spec coverage:** All 36 combinations (3×3×4) are covered in config. compileall + pytest included. Documentation update included.
2. **Placeholder scan:** No TBD/TODO — all code is actual YAML config, actual commands.
3. **Type consistency:** All model names (mlp, cnn, lstm) match `run.py` `build_model()` case; all representations (label_only, topk_logits, full_logits) match `extract_representations()`supported reps.