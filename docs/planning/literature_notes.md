# literature_notes.md

Last updated: 2026-04-26
Goal: maintain concise related-work categories for this project, not a full survey.

## 1. TinyML HAR

- Focus: low-latency HAR from IMU windows on constrained MCUs.
- Relevance: grounds model-size/latency/accuracy constraints for ESP32-S3 deployment.
- Typical trade-off: accuracy vs model size vs energy.
- Use in this project: define feasible model families before communication experiments.
- Scope boundary: first paper prioritizes practical deployable variants over large architecture search.

## 2. Task-Oriented Semantic Communication / Information Bottleneck

- Focus: transmit task-relevant information instead of raw observations.
- Relevance: direct theoretical lens for representation choices (label/top-k/logits/embedding/prototype/binary).
- Key idea: rate-distortion under task loss, not generic reconstruction quality.
- Use in this project: justify budget-conditioned representation comparisons.
- Scope boundary: first paper uses pragmatic metrics and fits, not exhaustive theorem development.

## 3. Distributed Source Coding / CEO Problem

- Focus: correlated local observations encoded separately for global inference.
- Relevance: conceptual template for multi-node local sensing with limited exchange.
- Key idea: global decision quality depends on compressed local statistics and budget.
- Use in this project: interpret N_eff saturation and minimal exchanged information.
- Scope boundary: used as theoretical background rather than full coding-theoretic derivations.

## 4. Gossip / Consensus / Distributed Detection

- Focus: iterative local exchange, consensus dynamics, decentralized detection.
- Relevance: communication-round effects and role emergence under constrained topology.
- Key idea: convergence quality and speed depend on graph, rounds, and noise.
- Use in this project: frame R sensitivity and communication-role definitions.
- Scope boundary: avoid overextending to complex fault models in first paper.

## 5. TinyML On ESP32-S3

- Focus: deployability under tensor arena/heap/stack/latency/energy constraints.
- Relevance: hardware feasibility filter for server-shortlisted models.
- Key stacks: TFLite Micro, ESP-NN, ESP-DL.
- Use in this project: enforce profile-driven decisions and realistic runtime budgets.
- Scope boundary: avoid unsupported optimization claims without measured hardware traces.

## 6. DDSNN / Split Inference (Non-Main Baseline)

- Focus: partitioned inference across devices and communication links.
- Relevance: important comparison point but not main contribution direction.
- Use in this project: baseline or related-work contrast for communication/computation trade-offs.
- Scope boundary: not the first-paper central method.

## Reading Priority For This Project

1. TinyML HAR and ESP32-S3 deployability.
2. Task-oriented semantic communication and information bottleneck.
3. Gossip/consensus/distributed detection.
4. CEO/distributed source coding background.
5. DDSNN/split inference only as non-main baseline context.
