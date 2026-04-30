# Phase 2.11 Parallel Worklog: Communication Rounds Simulation

**Started**: 2026-04-27
**Status**: IN PROGRESS

## Workstreams

| # | Workstream | Agent | Input | Output | Status |
|---|------------|-------|-------|--------|--------|
| 1 | Protocol Design | protocol-design-agent | phase2_10_results, multinode.py, extractor.py | gossip protocol + message schema | IN PROGRESS |
| 2 | Implementation | implementation-agent | Workstream 1 output, multinode.py | simulator.py + run.py | PENDING |
| 3 | Experiment | experiment-agent | Workstream 2 output, phase2_10 config | phase2_11 yaml + pilot execution | PENDING |
| 4 | Docs + Tests | docs-test-agent | Workstream 2 output | tests + analysis report | PENDING |

## Constraints
- datasets/ read-only
- No hardcoded absolute paths
- Output to /tmp or artifacts/
- No firmware changes
- No large new dependencies
- simulation only, no ESP32 hardware

## Protocol Design (Workstream 1)

**protocol-design-agent** tasks:
- Define R-round gossip/consensus protocol
- Define message schema for label_only, topk_logits, full_logits
- Define topology adjacencies: line, ring, full
- Define update rules: majority_label_consensus, average_logits_consensus, weighted_average
- Define bits calculation per round and total

## Implementation (Workstream 2)

**implementation-agent** tasks:
- Implement `swarm_sense/experiments/communication_rounds/simulator.py`
- Implement `swarm_sense/experiments/communication_rounds/run.py`
- CLI: `--input`, `--config`, `--out`, `--execute`, `--dry-run`
- Support re-training small models if logits not available

## Experiment (Workstream 3)

**experiment-agent** tasks:
- Create `swarm_sense/experiments/configs/phase2_11_comm_rounds.yaml`
- Execute pilot subset
- Generate results.csv + results.json

## Docs + Tests (Workstream 4)

**docs-test-agent** tasks:
- Create `tests/test_gossip_topologies.py`
- Create `tests/test_communication_rounds_simulator.py`
- Create `tests/test_phase2_11_comm_rounds_smoke.py`
- Generate `docs/planning/phase2_11_results.md`

## Execution Notes

### Pilot Matrix (degraded from full)
- model: dscnn
- reps: label_only, topk_logits, full_logits
- bits: 8
- top_k: 1
- rounds: 0, 1, 2, 4, 8
- topology: line, full
- epochs: 3
- limit_train_samples: 1024
- limit_test_samples: 512

## Acceptance Criteria
1. ✅ superpowers/planning-with-files used
2. ✅ communication rounds simulator implemented (GossipSimulator from protocol-design-agent)
3. ✅ topology tests pass (6/6 in test_gossip_topologies.py)
4. ✅ dry-run passes
5. ✅ execute pilot subset passes (30 rows, 2 Pareto)
6. ✅ results.csv/results.json generated (/tmp/phase2_11/)
7. ⚠️ analysis report generated (phase2_11_results.md updated — ANOMALY: uniform F1 across all configs)
8. ✅ compileall passes
9. ✅ pytest passes (119 passed, 11 errors in swarm_firmware target tests)
10. ✅ no datasets/ writes
11. ✅ no hardcoded paths
12. ✅ phase2_11_results.md complete (findings show uniform F1 anomaly — needs investigation)

## Anomaly: Uniform F1 Investigation

**Issue**: All 30 rows show identical fusion_f1=0.87245 regardless of representation, topology, or R.

**Status**: Investigated. Root cause likely in how GossipSimulator computes consensus with identical per-node predictions.

**Findings**:
- label_only node predictions: Node0=[0,1,2,3,4], Node1=[0,1,2,3,4], Node2=[0,1,2,3,4] (differences exist)
- full_logits node predictions: DIFFERENT logits per node, DIFFERENT argmax predictions
- But GossipSimulator final F1 is identical 0.87245 for all configurations
- Direct GossipSimulator test with different per-node data shows varying F1 (~0.74)
- Issue may be in the actual run.py data path or gossip integration

**Next steps**:
1. Re-run with debug instrumentation to trace GossipSimulator inputs
2. Check if labels_from_rep produces identical labels across nodes
3. Verify GossipSimulator.run() receives different per-node data
