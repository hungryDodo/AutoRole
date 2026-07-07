# Experiment plan

## Phase 0: smoke test

Run synthetic data, simulator, tests, and int8 export. Goal: all scripts run without external datasets.

## Phase 1: data/task validation

- Prepare Intel Lab and LWSNDR adapters.
- Run masked reconstruction and event-detection tasks.
- Validate external baselines.

Smoke commands:

```bash
python scripts/inspect_datasets.py --data-root /data/shared/datasets --out runs/dataset_report

python scripts/preprocess_data.py --dataset intel --data-root /data/shared/datasets --config configs/datasets/intel.yaml --out data/processed/intel_smoke --max-rows 200000 --max-steps 512
python scripts/preprocess_data.py --dataset lwsndr --data-root /data/shared/datasets --config configs/datasets/lwsndr.yaml --out data/processed/lwsndr_smoke
python scripts/preprocess_data.py --dataset indoor_fire --data-root /data/shared/datasets --config configs/datasets/indoor_fire.yaml --out data/processed/indoor_fire_smoke

python scripts/run_sim.py --config configs/experiments/intel_masked_reconstruction.yaml --data-root /data/shared/datasets --processed data/processed/intel_smoke --steps 5 --monitor table
python scripts/run_sim.py --config configs/experiments/intel_event_injection.yaml --data-root /data/shared/datasets --processed data/processed/intel_smoke --steps 5 --monitor table
python scripts/run_task.py --config configs/experiments/lwsndr_event_detection.yaml --data-root /data/shared/datasets --processed data/processed/lwsndr_smoke --steps 5
python scripts/eval_baselines.py --config configs/experiments/intel_masked_reconstruction.yaml --processed data/processed/intel_smoke --max-batches 2
```

## Phase 2: method validation

- Train teacher.
- Train decentralized student.
- Train role-gated student.
- Compare with local-only, consensus, graph interpolation, fixed duty-cycle, and LEACH-like schedules.

Smoke training:

```bash
python scripts/train_teacher.py --config configs/experiments/intel_masked_reconstruction.yaml --processed data/processed/intel_smoke --out runs/smoke_teacher --max-batches 2 --device cpu
python scripts/train_student.py --config configs/experiments/intel_masked_reconstruction.yaml --processed data/processed/intel_smoke --out runs/smoke_student --max-batches 2 --device cpu
python scripts/train_autorole.py --config configs/experiments/intel_event_injection.yaml --processed data/processed/intel_smoke --out runs/smoke_autorole --max-batches 2 --device cpu
```

## Phase 3: robustness and scaling

- Sweep node count: 16, 54, 256, 1024 in simulation.
- Sweep message bytes: 2, 4, 8, 16.
- Sweep rounds K: 0, 1, 2, 3, 5.
- Sweep failures: node, link, sensor, delay.

## Phase 4: nRF52840 prototype

- Single-node int8 inference.
- 6-node data replay.
- 9-node minimum publishable prototype.
- 16-node recommended demo.
- Optional expansion to 25+ nodes.

## Phase 5: paper figures

Generate figures under `paper/figures/` and update `paper/main.tex`.
