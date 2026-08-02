# Official Experiment Matrix

This document defines the first long-run target for paper figures. It is mirrored in
`configs/official_runs.yaml`.

## Rules

- Smoke runs are never paper eligible.
- Official runs live under `runs/official/<task>/<method>/seed_<seed>/`.
- Official processed data lives under `data/processed/official/`.
- Each official run must write `run_manifest.json` with `paper_eligible: true`.
- A result is not allowed into `paper/figures/` unless the manifest references the git commit,
  config, processed data, seed, method, task, and metrics file.

## Automation

Use `scripts/run_official_pipeline.py` to execute the matrix. The preliminary profile runs
the same data/task structure but writes non-paper-eligible outputs under
`runs/official/_exploratory/`.

## Seeds

Use `7, 13, 23, 42, 101` for the first paper-quality pass.

## Tasks

| Task | Dataset | Main metrics | Figure target |
| --- | --- | --- | --- |
| Intel masked reconstruction | Intel Lab | MAE, RMSE, per-channel MAE | field quality, graph ablation |
| Intel event injection | Intel Lab | F1, IoU, localization RMSE | event region, localization |
| LWSNDR event detection | LWSNDR multi-hop | F1, AUROC, precision, recall | labelled event detection |
| Indoor Fire validation | Indoor Fire detection CSV | F1, precision, recall | external validation |

## Methods

| Method | Role in paper |
| --- | --- |
| Teacher | Centralized upper bound |
| Student | Shared-theta decentralized model without learned roles |
| AutoRole | Shared-theta role-gated decentralized model |
| QAT AutoRole | Firmware-aligned fine-tuned form selected on validation only; test remains held out |
| IPPO | Shared recurrent actor without centralized critic |
| RMAPPO no role | CTDE contribution without role gates |
| RMAPPO continuous role | First MARL candidate, not presumed winner |
| Local-only | No communication baseline |
| Temporal-only | Local history baseline |
| Graph interpolation | Neighbor interpolation baseline |
| Gossip consensus | Iterative neighbor averaging baseline |
| Fixed duty cycle | Non-learned resource schedule |
| Random roles | Role allocation control |
| AutoRole no roles | Message passing without role differentiation |

## Sweeps

- Graph definition: `coord_knn`, `coord_radius`, `connectivity_topk`,
  `connectivity_threshold`, `hybrid`.
- Communication rounds: `0, 1, 2, 3, 5`.
- Message bytes: `2, 4, 8, 16`.
- Dropout and delay: node, link, sensor, stale messages.

## Planned Figure Files

```text
paper/figures/metrics_summary.csv
paper/figures/field_reconstruction_quality.pdf
paper/figures/graph_ablation.pdf
paper/figures/event_region_detection.pdf
paper/figures/localization_error.pdf
paper/figures/communication_energy_tradeoff.pdf
paper/figures/robustness_sweeps.pdf
paper/figures/role_dynamics.pdf
```
