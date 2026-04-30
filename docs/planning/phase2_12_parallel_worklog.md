# Phase 2.12 Parallel Worklog — Communication Harm Diagnosis + Role-Aware Consensus

**Date**: 2026-04-27
**Status**: IN PROGRESS
**Approach**: 4 parallel subagents + main thread coordination

## Context

- Phase 2.11c: R=0 achieves F1=0.872, more communication HURTS performance for DSCNN on PAMAP2
- Root hypothesis: Naive unweighted gossip averages strong and weak node information, diluting good predictions
- Phase 2.12 goal: Diagnose why communication harms and implement role-aware consensus

## 4 Parallel Subagents

### Agent 1: node-quality-agent
**Task**: Analyze hand/chest/ankle node quality, entropy, confidence, per-class F1

### Agent 2: weighted-consensus-agent
**Task**: Implement confidence/entropy/reliability weighted consensus + speaker_top_m

### Agent 3: experiment-agent
**Task**: Run Phase 2.12 pilot, compare naive vs weighted

### Agent 4: docs-test-agent
**Task**: Tests, compileall, documentation updates

## Constraints
- datasets/ read-only
- No hardcoded absolute paths
- Output to /tmp only
- No artifacts committed
- Small-scale pilot

## Tasks

### Task A: Communication Harm Diagnosis (node-quality-agent)
- Create docs/planning/phase2_12_comm_harm_diagnosis.md
- Analyze per-node quality metrics

### Task B: Role-Aware Consensus Policies (weighted-consensus-agent)
- Implement naive_average, confidence_weighted, entropy_inverse_weighted, reliability_weighted, speaker_top_m

### Task C: Tests (docs-test-agent + weighted-consensus-agent)
- Create tests/test_role_aware_consensus.py
- Create tests/test_node_quality_metrics.py

### Task D: Phase 2.12 Config (experiment-agent)
- Create swarm_sense/experiments/configs/phase2_12_role_aware_gossip.yaml

### Task E: Dry-run + Execute (experiment-agent)

### Task F: Analysis (experiment-agent)
- Create docs/planning/phase2_12_results.md

### Task G: Analysis Pipeline (experiment-agent)
- Generate policy comparison CSVs

### Task H: Tests + Docs (docs-test-agent)
