# Experiments

Each experiment has a YAML recipe under `configs/experiments/`. The intended flow is:

1. Run the Python simulator/training sweep.
2. Export the chosen int8 model.
3. Run firmware data-replay or live-sensor experiments.
4. Collect logs and reproduce paper figures.

Initial commands:

```bash
python scripts/train_stage1_teacher.py --config configs/default.yaml --epochs 3
python scripts/train_stage2_student.py --config configs/default.yaml --epochs 3
python scripts/train_stage3_roles.py --config configs/default.yaml --epochs 3
python scripts/run_sim.py --config configs/default.yaml --steps 20 --monitor rich
```

Planned experiment IDs:

- `E1`: Masked reconstruction on Intel Lab or synthetic data.
- `E2`: Event-region detection with event-on-real-background injection.
- `E3`: Derived event localization and tracking.
- `E4`: Role ablation and energy-performance trade-off.
- `E5`: nRF52840 data-replay prototype.
- `E6`: Live sensor demo with node/link failure.
