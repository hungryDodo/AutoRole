# PLAN.md

This file is the long-term execution plan aligned with SPEC.md.

## Phase 0: Repo Audit And Planning Files

Objective:
- Audit current assets and establish durable planning/spec governance.

Inputs:
- Existing repository structure and exploratory modules.
- Updated research direction in SPEC.md.

Outputs:
- AGENTS.md, SPEC.md, PLAN.md.
- docs/planning/{findings,progress,current_task,repo_audit,literature_notes}.md.
- Proposed target directory layout and migration path (no mass moves).

Acceptance criteria:
- Required planning/spec files exist and are consistent.
- Reuse vs legacy decisions are documented.
- Phase 1 executable task list is defined.
- No destructive refactor performed.

Test commands:
- git status
- python -m compileall edge_gateway integration_tests python_sim
- pytest integration_tests -q

Risks:
- Over-planning without executable next tasks.
- Carrying old assumptions from exploratory tracks.

## Phase 1: Dataset Acquisition And Preprocessing

Objective:
- Define and implement reproducible data interfaces for HAR/IMU experiments.

Inputs:
- Dataset specs (PAMAP2/WISDM/OPPORTUNITY/UCI HAR).
- Split and preprocessing conventions from docs/planning.

Outputs:
- Unified dataset pipeline interface (download + preprocess + validate).
- Dataset config templates and metadata schema.
- Smoke-testable preprocessing on small slices (no large downloads required first).

Acceptance criteria:
- Subject-safe split support and leakage checks.
- Deterministic preprocessing runs with seed control.
- Standard output format and metadata generated.

Test commands:
- python -m swarm_sense.datasets.download --help
- python -m swarm_sense.datasets.preprocess --help
- pytest tests/test_dataset_pipeline.py -q

Risks:
- Dataset licensing and access friction.
- Inconsistent label spaces across datasets.

## Phase 2: Server-Side Model Family And Representation Profiling

Objective:
- Build server experiment matrix for model family and representation trade-offs.

Inputs:
- Phase 1 processed datasets.
- Config schema for model/representation/B/R/N_eff.

Outputs:
- Reproducible experiment configs and runners.
- Baseline curves: F1 vs B, F1 gap vs R, F1 vs N_eff.
- Initial Pareto frontiers across model and representation families.

Acceptance criteria:
- End-to-end experiments execute from config only.
- Metrics and artifacts follow naming and schema policy.
- At least one smoke matrix and one extended matrix run completed.

Test commands:
- python swarm_sense/experiments/run.py --config configs/smoke.yaml
- python swarm_sense/tools/report/check_results.py --run-id <id>
- pytest swarm_sense/experiments/tests -q

Risks:
- Combinatorial explosion in matrix size.
- Metric inconsistency across datasets.

## Phase 3: Communication Simulation And Role Emergence

Objective:
- Simulate constrained exchange and analyze role emergence.

Inputs:
- Phase 2 model outputs and representation payloads.
- Communication protocol/gossip role-policy configs.

Outputs:
- Round-based communication simulation under budgets.
- Role diagnostics for information and communication roles.
- Comparative reports for saturation and redundancy effects.

Acceptance criteria:
- Role labels computed by explicit criteria.
- Reproducible communication simulation given seed/config.
- Reported gains/limits tied to B/R/N_eff.

Test commands:
- python swarm_sense/experiments/communication_rounds/run.py --config configs/comm_smoke.yaml
- pytest swarm_sense/protocols/tests -q

Risks:
- Unstable role labels without clear thresholds.
- Overfitting role policy to one dataset.

## Phase 4: Hardware Deployability Profiler For ESP32-S3

Objective:
- Validate whether shortlisted models/protocols are deployable on ESP32-S3.

Inputs:
- Shortlisted model/representation candidates from Phase 2-3.
- ESP-IDF environment and board-level instrumentation plan.

Outputs:
- Deployability profiler reports:
  - AllocateTensors success/failure.
  - tensor arena usage.
  - heap/stack margins.
  - inference and message processing latency.
  - energy/window estimates or measurements.

Acceptance criteria:
- At least one model per family evaluated for deployability.
- Failure reasons categorized and reproducible.
- Firmware profiling scripts produce machine-readable outputs.

Test commands:
- idf.py build
- pytest swarm_firmware/esp32s3/tests -q
- python swarm_sense/tools/profiling/parse_esp_logs.py --input <log>

Risks:
- Bench mismatch between host and hardware.
- Memory fragmentation masking true deployability.

## Phase 5: Multi-Board Replay And Communication Loop

Objective:
- Run synchronized multi-board experiments with communication loop enabled.

Inputs:
- Phase 4 deployable candidates.
- Hardware test harness and replay inputs.

Outputs:
- Multi-board replay scripts and logs.
- Communication-loop stability and latency distributions.
- Cross-board consistency and robustness report.

Acceptance criteria:
- Stable multi-board runs for defined duration.
- Measured latency and loss metrics archived.
- Reproducible replay sessions documented.

Test commands:
- python swarm_sense/tools/profiling/replay_runner.py --scenario smoke
- pytest integration_tests -q

Risks:
- Wireless interference and synchronization drift.
- Hidden bottlenecks in encode/decode path.

## Phase 6: Profile-Driven Kernel And Runtime Optimization

Objective:
- Optimize only proven bottlenecks in end-to-end path.

Inputs:
- Profiling evidence from Phase 4-5.
- Bottleneck ranking and performance budgets.

Outputs:
- Targeted runtime/kernel optimizations.
- Before/after profiling comparisons.
- Regression guardrails for correctness and performance.

Acceptance criteria:
- Every optimization linked to prior bottleneck evidence.
- Net improvement demonstrated on hardware metrics.
- No regression in correctness tests.

Test commands:
- idf.py build
- pytest swarm_firmware/esp32s3/tests -q
- python swarm_sense/tools/profiling/compare_runs.py --before <a> --after <b>

Risks:
- Premature low-level optimization.
- Fragile custom kernels with maintenance burden.

## Phase 7: Paper Artifact And Open-Source Release

Objective:
- Package reproducible artifact for publication and release.

Inputs:
- Validated results from previous phases.
- Documentation and scripts.

Outputs:
- Artifact scripts for figures/tables.
- Reproducibility guide and release checklist.
- Open-source packaging with clear legacy/active boundaries.

Acceptance criteria:
- One-command artifact reproduction documented.
- Figure/table generation from tracked results.
- Public release docs and license notes completed.

Test commands:
- python integration_tests/paper_data_generator.py --output-dir integration_tests/paper_data
- python swarm_sense/tools/report/build_artifact.py --run-id <id>
- pytest -q

Risks:
- Last-mile reproducibility gaps.
- Missing provenance for selected plots or metrics.

## Phase 1 First Batch (Executable Task List)

1. Define dataset interface skeleton under proposed swarm_sense layout (no heavy data pull yet).
2. Add per-dataset config templates for PAMAP2/WISDM/OPPORTUNITY/UCI HAR.
3. Implement window/split/label mapping contracts with deterministic seed support.
4. Add metadata and checksum writers for processed outputs.
5. Add smoke tests using tiny synthetic or fixture slices.
6. Add command-line dry-run mode for download/preprocess.
