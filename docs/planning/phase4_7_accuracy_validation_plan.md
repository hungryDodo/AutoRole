# Phase 4.7 — Accuracy Validation Plan

## Goal

Compare the classification accuracy of CNN1D_SMALL_INT8 vs DS-CNN memsafe candidates
(dscnn_memsafe_tiny_stride4_int8, dscnn_memsafe_micro_int8) on PAMAP2 as the primary
dataset. MHEALTH is optional and only attempted if the pipeline is confirmed stable.

This is a **bounded pilot** — not a full hyperparameter sweep. Its purpose is to provide
a single evidence-based answer: does any DS-CNN variant meet the accuracy threshold to
justify the DS-CNN route over the CNN1D baseline?

**Decision rule (defined before running):**
- If dscnn_memsafe_* accuracy >= CNN1D_SMALL_INT8 accuracy + 2 percentage points (pp):
  → recommend DS-CNN route
- Otherwise:
  → CNN1D route remains the recommendation

**Warning:** Do NOT claim DS-CNN is more accurate than CNN1D until the data proves it.
A single pilot run with limited epochs/seeds is directional, not conclusive.

---

## Board-Proven Latency Models Under Evaluation

| Model | Latency (ms) | Flash/KB | Source |
|---|---|---|---|
| CNN1D_SMALL_INT8 | 38.6 | 64 | board profile |
| CNN1D_TINY_INT8 | 38.6 | 64 | board profile |
| dscnn_memsafe_tiny_stride4_int8 | 85.9 | 64 | board profile |
| dscnn_memsafe_micro_int8 | 98.9 | 64 | board profile |

All four models fit in 64KB flash. Latency is 2.2-2.6x higher for DS-CNN variants.
The accuracy question must be answered before DS-CNN can be recommended.

---

## Models to Validate

1. `cnn1d` — CNN1D_SMALL baseline (maps to CNN1D_SMALL_INT8 after export)
2. `cnn1d` tiny variant — maps to CNN1D_TINY_INT8 (for completeness)
3. `dscnn` — maps to dscnn_memsafe_tiny_stride4_int8
4. `dscnn` micro variant — maps to dscnn_memsafe_micro_int8

Note: `model_family/run.py` supports model names `mlp`, `cnn1d`, `dscnn`. The INT8
quantization is applied at export time (Phase 4.6); this pilot validates the
float-trained accuracy baseline, which is the relevant comparison before quantization.

---

## Datasets

### Primary: PAMAP2
- Preprocessed NPZ path (fallback candidate): `/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz`
- Expected: 8 classes, ~2.8k samples (subject-disjoint split from Phase 2.8)
- Use `window_random` split mode for speed (no subject constraints)
- Limit training to 1024-2048 samples if dataset is larger

### Optional: MHEALTH
- Only if PAMAP2 pilot succeeds and MHEALTH NPZ is available
- MHEALTH pipeline was marked invalidated in e075de1 — do not use MHEALTH numbers
  as authoritative accuracy data until the pipeline bug is re-validated

---

## Metrics

For each (model, seed) combination, record:
- `macro_f1` — primary metric (macro-averaged F1 on test set)
- `accuracy` — overall accuracy on test set
- `per_class_f1` — F1 per class (for detecting class imbalance effects)
- `training_time_seconds` — wall-clock time for full training
- `num_params` — model parameter count

Output: CSV with columns `model, seed, epoch, macro_f1, accuracy, num_params, training_time`

---

## Bounded Pilot Configuration

| Parameter | Value | Rationale |
|---|---|---|
| epochs | 5-10 | Directional accuracy; not convergence study |
| seeds | 1-2 | Basic stability check; not full Monte Carlo |
| limit_train_samples | 1024-2048 | Keep runtime under ~30 min per model |
| limit_test_samples | 512 | Adequate test set for stable metrics |
| split_mode | window_random | Fast; no subject constraints needed for pilot |
| normalize | zscore | Matches Phase 2.85 bug-fix convention |
| class_weight | balanced | Handles PAMAP2 class imbalance |
| output | CSV | Lightweight; no huge artifacts |

Total runs: 4 models x 2 seeds = 8 runs

---

## Feasibility Check (Dry Run First)

Before executing, run dry-run to confirm NPZ is accessible and the command is correct:

```bash
cd /home/appuser/AutoRole

# Verify NPZ exists
ls /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz

# Dry-run for cnn1d
python -m swarm_sense.experiments.model_family.run \
    --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \
    --model cnn1d --epochs 5 --seed 0 \
    --out /tmp/phase4_7_pilot/run_cnn1d_s0

# Dry-run for dscnn
python -m swarm_sense.experiments.model_family.run \
    --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \
    --model dscnn --epochs 5 --seed 0 \
    --out /tmp/phase4_7_pilot/run_dscnn_s0
```

---

## Exact Command to Run (If Pilot Feasible Tonight)

Using `window_random` split via the `profiling_batch` runner with a minimal config
adapted from `phase2_85_pamap2_sanity.yaml`:

```bash
# Environment
export SWARM_SENSE_ARTIFACTS_DIR=/tmp/phase4_7_artifacts
mkdir -p $SWARM_SENSE_ARTIFACTS_DIR

# Run via profiling_batch (uses model_family runner internally)
python -m swarm_sense.experiments.profiling_batch.run \
    --config swarm_sense/experiments/configs/phase2_85_pamap2_sanity.yaml \
    --out $SWARM_SENSE_ARTIFACTS_DIR/phase4_7_pilot \
    --execute
```

However, `phase2_85_pamap2_sanity.yaml` only has `mlp` as model. A dedicated config
for this phase should be created:

```bash
# Create a minimal accuracy validation config
cat > /tmp/phase4_7_accuracy_pilot.yaml << 'EOF'
# Phase 4.7 Accuracy Pilot — bounded comparison of CNN1D vs DS-CNN
experiment:
  name: phase4_7_accuracy_pilot
  seed: 0

dataset:
  npz_path: "/tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz"

models:
  - cnn1d
  - dscnn

training:
  epochs: 5
  batch_size: 32
  lr: 0.001
  normalize: zscore
  split_mode: window_random
  class_weight: balanced

limit_train_samples: 1024
limit_test_samples: 512

output:
  base_dir: "${SWARM_SENSE_ARTIFACTS_DIR:-/tmp}/phase4_7_accuracy"
EOF

# Execute
python -m swarm_sense.experiments.profiling_batch.run \
    --config /tmp/phase4_7_accuracy_pilot.yaml \
    --out /tmp/phase4_7_accuracy \
    --execute
```

Note: `limit_train_samples` and `limit_test_samples` are read by `profiling_batch`
and passed as `--limit-train` / `--limit-test` arguments to the inner runner.
Verify this is wired in `profiling_batch/run.py` before running.

**Alternative (direct model_family runner, more control):**

```bash
mkdir -p /tmp/phase4_7_accuracy

for model in cnn1d dscnn; do
  for seed in 0 1; do
    echo "=== $model seed=$seed ==="
    python -m swarm_sense.experiments.model_family.run \
        --data /tmp/swarm_sense_pamap2_phase2_8/pamap2_windowed.npz \
        --model $model --epochs 5 --seed $seed \
        --out /tmp/phase4_7_accuracy/${model}_s${seed}
  done
done

# Collate results to CSV
python3 -c "
import json, csv, pathlib
rows = []
for d in sorted(pathlib.Path('/tmp/phase4_7_accuracy').iterdir()):
    if d.is_dir():
        m = d.name.split('_')[0]
        s = d.name.split('_')[1]
        p = d / 'metrics.json'
        if p.exists():
            with open(p) as f:
                r = json.load(f)
            rows.append({
                'model': m, 'seed': s,
                'macro_f1': r.get('test_macro_f1', r.get('test_accuracy', '')),
                'accuracy': r.get('test_accuracy', ''),
                'num_params': r.get('num_params', ''),
            })
with open('/tmp/phase4_7_accuracy/summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['model','seed','macro_f1','accuracy','num_params'])
    w.writeheader()
    w.writerows(rows)
print('CSV written')
"
```

---

## Decision Criteria

After all 8 runs complete, compute:

```
CNN1D_avg_f1 = mean(macro_f1 for cnn1d runs)
DSNN_avg_f1  = mean(macro_f1 for dscnn runs)
delta = DSNN_avg_f1 - CNN1D_avg_f1
```

| Condition | Recommendation |
|---|---|
| delta >= +2pp | Recommend DS-CNN route (higher accuracy justifies 2.2-2.6x latency) |
| -2pp <= delta < +2pp | Inconclusive; recommend CNN1D (lower latency, equivalent accuracy) |
| delta < -2pp | Recommend CNN1D (DS-CNN is worse) |

**Important:** These are directional pilot results with limited seeds/epochs.
Report them as "pilot" and "bounded" in all communications. Do not extrapolate
to statistical significance claims.

---

## What NOT to Do

- Do not claim DS-CNN is more accurate based on this pilot alone
- Do not commit large model artifacts (.pt, .tflite) to the repo
- Do not run a full sweep (dozens of seeds, many epochs) — this is a tonight check
- Do not use MHEALTH as primary dataset given the invalidated pipeline (e075de1)
- Do not skip the dry-run step before executing

---

## Outputs

- `/tmp/phase4_7_accuracy/summary.csv` — collated metrics
- `/tmp/phase4_7_accuracy/{model}_s{seed}/metrics.json` — per-run metrics
- This plan document: `docs/planning/phase4_7_accuracy_validation_plan.md`

No large artifacts should be committed. If results are noteworthy, summarize
in the phase4_7_results.md file with a reference to the CSV path.