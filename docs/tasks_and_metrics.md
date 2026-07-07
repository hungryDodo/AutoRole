# Tasks, metrics, and baselines

## Tasks

1. `masked_reconstruction`: recover hidden node/channel values.
2. `event_region_detection`: predict affected nodes.
3. `derived_localization`: estimate event center from distributed node beliefs.

## Main metrics

| Category | Metrics |
|---|---|
| Task quality | MAE, RMSE, F1, AUROC, IoU, localization RMSE, tracking lag |
| Communication | bytes per decision, TX count, RX count, message rounds K |
| Energy | estimated energy per decision, measured current, awake ratio |
| Role dynamics | role entropy, role stability, role recovery time, role ablation drop |
| Robustness | node/link/sensor failure recovery curves |

## External baselines

- Local-only TinyML.
- Temporal-only per-node model.
- kNN/graph interpolation.
- Average consensus/gossip.
- Fixed duty-cycle.
- LEACH-like cluster-head/reporter rotation.
- Centralized teacher/oracle.

## Internal ablations

- AutoRole without role gates.
- AutoRole without energy loss.
- AutoRole without distillation.
- AutoRole without damage training.
- Random roles.
- Shuffled messages.
- Fixed all-awake mode.

## Plots

Recommended paper figures:

- Task quality vs communication rounds.
- Task quality vs message bytes.
- Task quality vs awake ratio.
- Failure recovery over time.
- Role distribution before/during/after event.
- nRF52840 resource and power measurements.
