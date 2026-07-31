# SPEC.md

## Active Objective

AutoRole-Tiny explores single-genome role differentiation for homogeneous MCU sensor
swarms. Each node runs the same small local model, communicates only with local neighbors,
and differentiates into sensing, relay, reporting, or sleeping behavior from local sensor
inputs, mailbox messages, and hidden state.

## Platform

- Primary MCU target: nRF52840.
- Firmware runtime: Zephyr/C++ skeleton with hand-written int8 kernels.
- Host runtime: Python/PyTorch simulator, training pipeline, architecture search, and
  int8 header export.
- ESP32 work is archived in git tag `esp32-archive-20260707` and is not active.

## Research Tasks

- Masked field reconstruction.
- Event-region detection.
- Derived event localization.

## Success Criteria

- A frozen `uv` sync, package imports, compileall, unit tests, simulator and architecture smoke pass
  on both CUDA-capable and CPU-only hosts.
- Synthetic simulation, architecture search, staged training, and int8 export run without
  external datasets.
- Exported headers match the checkpoint architecture used for training.
- Data-preparation scripts fail clearly when external raw datasets are absent.
- Python integer inference and compiled production C++ agree exactly on recurrent state, role
  latent/actions, messages and task outputs.
- Every retained firmware candidate receives linked Flash/static-SRAM analysis and real-board
  boot, repeated inference, stack and latency checks; the uniform five-node release candidate must
  pass all declared topologies and fault scenarios.
- Real-task comparisons validate class support, split/group provenance, paired schedules and
  repeated seeds before they become paper eligible.
- PPK2 current/energy claims require safe DUT wiring, raw counter-continuous samples, idle/known-load
  controls and validated digital markers.
- Paper source content is maintained locally; final LaTeX compilation is handled in
  Overleaf rather than in the project container.

## Constraints

- Keep the active tree focused on nRF52840 work.
- Preserve Docker and git-ignore infrastructure.
- Treat the Dockerfile as reproducibility infrastructure for future container rebuilds;
  do not require rebuilding the image during normal in-container validation.
- Avoid unneeded heavy dependencies outside the documented Docker/PyTorch environment.
