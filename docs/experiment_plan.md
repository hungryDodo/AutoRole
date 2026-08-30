# Experiment Plan

## Artifact Policy

Smoke artifacts are disposable and must never be used for paper statistics.

- Smoke processed data: `data/processed/_smoke/`
- Smoke runs: `runs/_smoke/`
- Official processed data: `data/processed/official/`
- Official runs: `runs/official/`
- Official paper figures and tables: `paper/figures/`

The `runs/official/` name is historical and does not establish publication eligibility. This
legacy pipeline always writes `paper_eligible: false`; a training command or processed-data flag
cannot promote its own output. A result becomes publication evidence only through a separately
frozen evidence authority and result validator that bind the source, split, protocol, artifacts and
outcome. Smoke manifests also use `paper_eligible: false`.

Preliminary manifest registration example:

```bash
python scripts/write_run_manifest.py \
  --out runs/official/intel_masked_reconstruction/autorole/seed_7 \
  --run-kind official \
  --task intel_masked_reconstruction \
  --method autorole \
  --seed 7 \
  --config configs/experiments/intel_masked_reconstruction.yaml \
  --processed data/processed/official/intel_full \
  --metrics runs/official/intel_masked_reconstruction/autorole/seed_7/metrics.csv
```

Clean smoke artifacts immediately after validation:

```bash
python scripts/clean_smoke_artifacts.py --yes
```

## Official Dataset Preparation

Do not use `*_smoke` names for official data.

```bash
python scripts/inspect_datasets.py \
  --data-root /data/shared/datasets \
  --out runs/official/dataset_report

python scripts/preprocess_data.py \
  --dataset intel \
  --data-root /data/shared/datasets \
  --config configs/datasets/intel.yaml \
  --out data/processed/official/intel_full

python scripts/preprocess_data.py \
  --dataset lwsndr \
  --data-root /data/shared/datasets \
  --config configs/datasets/lwsndr.yaml \
  --out data/processed/official/lwsndr_multihop

python scripts/preprocess_data.py \
  --dataset indoor_fire \
  --data-root /data/shared/datasets \
  --config configs/datasets/indoor_fire.yaml \
  --out data/processed/official/indoor_fire_detection
```

## Training Stages

The warm-start path uses four dependent stages:

1. Teacher: centralized upper bound.
2. Student: shared-theta decentralized model, frozen-teacher distillation and real neighbor routing.
3. AutoRole: strict student initialization plus continuous role-gate objectives.
4. QAT: strict float-AutoRole initialization, firmware-aligned Q0.7 fake quantization, and
   validation-only checkpoint selection before test/export parity.

Checkpoints carry data, split, task/seed/config-chain and parent hashes. A stage never silently
starts from random weights when its parent is absent. See `docs/ctde_training.md`.

Official runs should be organized as:

```text
runs/official/<task>/<method>/seed_<seed>/
```

The first long-training target matrix is defined in `configs/official_runs.yaml`.
Use seeds `7, 13, 23, 42, 101` unless a run is explicitly marked exploratory.

Automated preliminary run across official processed datasets:

```bash
python scripts/run_official_pipeline.py \
  --matrix configs/official_runs.yaml \
  --data-root /data/shared/datasets \
  --profile preliminary \
  --epochs 2 \
  --max-steps 2048 \
  --device cuda \
  --parallel-gpus 1
```

This preliminary profile uses the official processed-data namespace and all core tasks, but
writes under `runs/official/_exploratory/` with `paper_eligible: false`. It is meant to shake
out long-run failures before paper-eligible runs.

Long preliminary run (still `paper_eligible: false`):

```bash
python scripts/run_official_pipeline.py \
  --matrix configs/official_runs.yaml \
  --data-root /data/shared/datasets \
  --profile official \
  --epochs 50 \
  --max-steps 0 \
  --device cuda \
  --parallel-gpus 1
```

Do not add `--paper-eligible` to any legacy command. That deprecated self-declaration fails closed.
After execution, use the active ResearchOps contract, independent validation and evidence registry
for any publication claim.

## Paper Figures

Target paper outputs:

- `field_reconstruction_quality`: Intel masked reconstruction MAE/RMSE and per-channel MAE.
- `graph_ablation`: Intel graph modes, including coordinate and connectivity graphs.
- `event_region_detection`: Intel event-on-background F1 and event-region IoU.
- `localization_error`: weighted-centroid localization RMSE for injected events.
- `labelled_event_detection`: LWSNDR labelled event detection metrics.
- `external_validation`: Indoor Fire detection metrics when schema supports it.
- `communication_energy_tradeoff`: bytes, tx/rx counts, awake ratio, and estimated energy.
- `robustness_sweeps`: node/link/sensor dropout and message-delay sweeps.
- `role_dynamics`: role distribution over time and by graph neighborhood.

## Smoke Checks

Smoke checks are still useful before changing loader/model code, but they must stay in
the smoke namespace and be deleted afterward.

```bash
python scripts/preprocess_data.py \
  --dataset intel \
  --data-root /data/shared/datasets \
  --config configs/datasets/intel.yaml \
  --out data/processed/_smoke/intel \
  --max-rows 200000 \
  --max-steps 512

python scripts/train_teacher.py \
  --config configs/experiments/intel_masked_reconstruction.yaml \
  --processed data/processed/_smoke/intel \
  --out runs/_smoke/teacher \
  --max-batches 2 \
  --device cpu

python scripts/clean_smoke_artifacts.py --yes
```

The `scripts/train_teacher.py`, `scripts/train_student.py`, and `scripts/train_autorole.py`
wrappers are smoke-only wrappers. They reject output directories without a smoke marker.
