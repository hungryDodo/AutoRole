# SPEC.md

## 1. Vision

Project working title: SwarmSense (or SwarmTiny-HAR).

Goal: study communication-budget-aware collective TinyML sensing for MCU swarms, with HAR/IMU time-series recognition as the first target application.

System setting:
- Multiple ESP32-S3 nodes.
- Initially homogeneous, decentralized, no mandatory central controller.
- Each node runs local TinyML inference on local sensor windows.
- Nodes exchange low-bit task-relevant representations under limited communication rounds and budget.
- Study emergent information and communication role differentiation.

## 2. Non-Goals (Phase 0 and first paper)

- ARGoS robotics simulation as primary track.
- LLM as primary track.
- Raft/Paxos/GNN gateway aggregation as first-stage contribution.
- Split/pipeline distributed inference as main novelty.
- Custom kernels without profiling evidence.
- Complex compute-role specialization as first-paper core.

## 3. Core Research Questions

RQ1: Under budget B and rounds R, what minimum task-relevant information per node is needed to approach global-fusion performance?

RQ2: How do model family M and effective node count N_eff affect performance saturation?

RQ3: Which representation families best trade off F1, bitrate, latency, and deployability on ESP32-S3?

RQ4: How do information roles and communication roles emerge under constrained exchange?

## 4. Theory Backbone

Use as framing and interpretation layer:
- Information bottleneck.
- Fano-style lower-bound reasoning.
- Distributed source coding / CEO problem analogies.
- Gossip/consensus/distributed detection literature.

First-paper scope: focus on variables B, R, M, N_eff instead of full scaling-law formalism.

## 5. Datasets

Primary multi-node simulation datasets:
- PAMAP2.
- WISDM.
- OPPORTUNITY.

Single-node baseline dataset:
- UCI HAR.

Dataset policy:
- Subject-aware splitting and leakage-safe protocols.
- Reproducible preprocessing with fixed seeds and recorded metadata.

## 6. Model Families

Server-side profiling model families:
- MLP.
- 1D-CNN.
- DS-CNN.
- TCN-small.
- TinyHAR-like / TinierHAR-like variants.

Sweep dimensions:
- Width/depth/channels/blocks.
- Quantization mode and precision.

## 7. Representation Families

Candidate exchanged representation types:
- Label.
- Top-k logits.
- Full logits.
- Hidden embedding.
- Prototype id.
- Binary code.

Representation evaluation is budget-conditioned, not absolute.

## 8. Communication Budget And Rounds

Budget definitions:
- Bits per message.
- Bits per sensing window.

Round settings:
- R in {0, 1, 2, 4, 8, 16}.

Node participation:
- Evaluate by effective participants N_eff, not only physical node count N.

Required output curves:
- F1 vs B.
- F1 gap vs R.
- F1 vs N_eff.
- Representation/model Pareto frontiers.

## 9. Role Differentiation Definitions

Information roles (first paper):
- specialist.
- generalist.
- redundant.
- noisy.
- verifier.

Communication roles (first paper):
- speaker.
- relay.
- bridge.
- silent.
- local hub.

Compute roles are deferred to Future Work.

## 10. Server-Side Experiment Requirements

Purpose:
- Large-scale design-space coarse filtering.

Must include:
- Model-family and representation sweeps.
- Budget-conditioned comparisons.
- Round and N_eff sensitivity studies.
- Standardized config schema and deterministic seeds.

Important constraint:
- Server profiling cannot replace hardware profiling.

## 11. Hardware Profiling Requirements (ESP32-S3)

Hardware stage must measure real deployment metrics:
- Model deployability test.
- AllocateTensors success/failure.
- Measured tensor arena usage.
- Inference latency.
- Message encode/decode latency.
- Wireless latency.
- Pipeline utilization.
- Energy per window.

## 12. ESP32-S3 Runtime Direction

Target dual-core partition:
- Core 0: RX/TX, message queue, consensus update, relay decision, rate limiter/HMAC.
- Core 1: sampling/replay, window buffer, preprocessing, TinyML inference, representation compression.

Mechanisms:
- ESP-IDF FreeRTOS task pinning.
- Queues, ring buffers, double buffering.
- Pipeline scheduling only when profiling justifies additional complexity.

## 13. Kernel Development Policy

Kernel optimization is strictly profile-driven.

Potential candidates (only after bottleneck proof):
- Sliding-window extraction + normalization.
- Top-k logits quantization + bit packing.
- Message unpack + dequant + weighted update.
- INT8 temporal depthwise convolution.
- Fused confidence/entropy/calibration ops.

No kernel implementation before end-to-end bottleneck evidence.

## 14. Reproducibility Requirements

- Versioned experiment configurations.
- Deterministic random seeds.
- Recorded software/hardware environment.
- Metrics schema and naming conventions.
- Re-runnable scripts for plots/tables.
- Explicit separation of exploratory notes vs accepted findings.

## 15. Future Work (Reserved)

- Heterogeneous model assignment.
- Dynamic early-exit policies.
- Node-specific kernel scheduling.
- Online architecture adaptation.
- Compute-role specialization.
