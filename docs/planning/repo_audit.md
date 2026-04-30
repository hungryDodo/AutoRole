# repo_audit.md

Last updated: 2026-04-26
Scope: Phase 0 audit updated by Phase 1.5 cleanup actions.

## Executive Summary

The repository already contains reusable assets for simulation, firmware abstractions, and integration validation. The new primary line should center on HAR/IMU collective TinyML under communication constraints. Legacy tracks should be retained as reference but not expanded as core contribution.

## Directory Audit

### Root planning artifacts

- Root authoritative files:
  - README.md
  - AGENTS.md
  - SPEC.md
  - PLAN.md

- Historical planning/handover artifacts:
  - migrated to docs/archive/ in Phase 1.5.
  - active planning authority remains docs/planning/.

### Simulation and algorithm prototypes

- argos_sim/
  - Purpose: ARGoS-based CBBA/Voter exploration.
  - Phase 1.5 decision: removed from active tree.
  - Historical path: docs/archive/exploration/argos_legacy.md + git history.
  - Risk: direct in-tree browsing removed; historical recovery requires git.

- python_sim/
  - Purpose: algorithm prototyping and benchmark scripts.
  - Decision: keep and partially reuse.
  - Reuse path: adapt experiments toward HAR/IMU communication studies.
  - Risk: current structure not yet standardized for dataset-centric profiling.

### Firmware and platform code

- swarm_firmware/
  - Purpose: primary reusable firmware base with esp32s3/ and host_sim/.
  - Decision: keep as main hardware-oriented base.
  - Reuse path:
    - esp32s3/components/swarm_core for platform-agnostic logic.
    - host_sim for replay/profiling harness.
  - Risk: current interfaces are not yet aligned with HAR representation exchange.

- esp32_firmware/
  - Purpose: earlier firmware skeleton and module prototypes.
  - Decision: keep but mark legacy candidate.
  - Migration path: do not expand first; selectively port proven pieces into swarm_firmware when needed.
  - Risk: duplicated ownership with swarm_firmware.

### Edge and orchestration

- edge_gateway/
  - Purpose: asyncio service framework (coordinator/monitor/aggregator skeleton).
  - Decision: keep but downgrade role.
  - New role: logger/orchestrator/dashboard pipeline, not real-time decision center.
  - Risk: unfinished aggregation stubs can be mistaken as production logic.

### Validation and reporting

- integration_tests/
  - Purpose: sim-to-real validator and paper data generator.
  - Decision: keep and reuse as validation/report framework seed.
  - Reuse path: extend validator metrics toward HAR/IMU and comm-budget experiments.
  - Risk: current tests are tailored to previous assumptions.

### Data and model assets

- datasets/
  - Purpose: currently dominated by LLM-centric datasets.
  - Decision: keep existing assets intact; add HAR-focused pipeline in new structure.
  - Risk: storage and conceptual noise for first-paper scope.

- llms/
  - Purpose: local model assets for prior explorations.
  - Decision: non-mainline in current direction.
  - Risk: accidental scope drift toward LLM evaluation.

## Required Mapping To New Mainline

1. python_sim and integration_tests
   - Reuse verdict: yes, as server-side experiment and validation scaffolding.
   - Action: refocus scripts on HAR/IMU design-space profiling and communication-budget metrics.

2. swarm_firmware and host_sim
   - Reuse verdict: yes, as hardware replay and platform-core baseline.
   - Action: align runtime/protocol interfaces with representation exchange and ESP32-S3 profiling metrics.

3. esp32_firmware
   - Reuse verdict: do not remove now; treat as legacy reference.
   - Action options:
     - keep as archival prototype, or
     - gradually merge selected proven modules into swarm_firmware.
   - Phase 0 decision: keep untouched and labeled in docs.

4. edge_gateway
   - Reuse verdict: yes, but role downgrade.
   - Action: positioning as logging/orchestration/dashboard; avoid central real-time control claims in early phases.

5. argos_sim
  - Reuse verdict: optional historical baseline only.
  - Action: removed from active tree in Phase 1.5.

## Proposed Target Layout (Proposal Only)

The following is a proposed layout for new work, without immediate mass migration:

swarm_sense/
- datasets/
  - download/
  - preprocess/
  - README.md
- experiments/
  - model_family/
  - representation_rate_distortion/
  - communication_rounds/
  - role_emergence/
  - hardware_projection/
- models/
  - mlp/
  - cnn1d/
  - dscnn/
  - tcn/
  - tinyhar_like/
- protocols/
  - messages/
  - gossip/
  - role_policy/
  - quantization/
- firmware/
  - esp32s3/
  - host_sim/
  - components/
- tools/
  - profiling/
  - export_tflite/
  - report/
- docs/

## Migration Guidance

Phase 0 policy was documentation-first. Phase 1.5 executed selective cleanup:
- removed argos_sim from active tree.
- archived historical root markdown and findings bundles.
- preserved deferred legacy code directories for later review.

Rollback strategy if any move is attempted in future phases:
1. Keep move-only commits isolated.
2. Maintain path-redirect notes in docs/planning/progress.md.
3. Revert move commit only, without touching logic changes.

## Key Risks

1. Scope drift back to legacy tracks (ARGoS/LLM-heavy workflows).
2. Duplicate firmware paths causing fragmented ownership.
3. Overreliance on server profiling without hardware validation.
4. Premature optimization (kernel/runtime) before profiling evidence.
