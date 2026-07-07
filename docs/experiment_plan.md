# Experiment plan

## Phase 0: smoke test

Run synthetic data, simulator, tests, and int8 export. Goal: all scripts run without external datasets.

## Phase 1: data/task validation

- Prepare Intel Lab and LWSNDR adapters.
- Run masked reconstruction and event-detection tasks.
- Validate external baselines.

## Phase 2: method validation

- Train teacher.
- Train decentralized student.
- Train role-gated student.
- Compare with local-only, consensus, graph interpolation, fixed duty-cycle, and LEACH-like schedules.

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
