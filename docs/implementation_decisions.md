# Implementation decisions

## Chosen for first paper

- Main hardware: nRF52840.
- Main firmware inference: hand-written int8 kernels.
- Main simulator: PyTorch unrolled graph training.
- Main graph: sparse software-defined or measured top-M neighbor graph.
- Main monitor: terminal Rich tables; optional telemetry dashboard later.
- Main paper data route: existing data + event injection, not new dataset collection.

## Deferred

- ESP32-S3 high-capacity variant.
- LLM cloud/edge controller.
- RL for mobile robot policies.
- Full BLE Mesh production network.
- Large new real-world dataset.

## Why hand-written int8 first

The model is intentionally small and operator-limited. A hand-written path reduces early dependence on interpreter internals, unsupported ops, and arena sizing. The codebase still keeps a TFLM-compatible model family so migration remains possible.

## Why no LLM in first paper

An LLM controller would move intelligence to a central server and undermine the single-genome decentralized MCU claim. It can be future work for high-level human-swarm interfaces.
