# Phase 2.11b Parallel Worklog: Gossip Simulator Validity Debug

**Started**: 2026-04-27
**Phase**: Phase 2.11b — Gossip Simulator Validity Debug
**Status**: IN PROGRESS

## Problem Statement

Phase 2.11 pilot executed 30 rows, all showing **identical fusion_f1=0.87245** regardless of:
- R (0, 1, 2, 4, 8)
- topology (line, full)
- representation (label_only, topk_logits, full_logits)

This makes B/R tradeoff analysis impossible. Root cause must be identified and fixed.

## Suspected Root Cause (Initial Hypothesis)

In `GossipSimulator._exchange_pair`, each node sends its **local_label** (original from `set_node_data`), not the accumulated state. This means:
1. All 3 nodes have identical `local_label` (they share y_test through same test data)
2. After exchange, each node has accumulated_labels = [self_label, self_label, ...] (duplicates of same label)
3. Per-node majority vote → same prediction
4. Final majority vote across nodes → same prediction
5. F1 is identical regardless of R or topology

The fix should be: **send accumulated state, not local state**.

## Workstreams

| # | Workstream | Agent | Input | Output | Status |
|---|------------|-------|-------|--------|--------|
| 1 | Simulator Invariant Tests | simulator-invariant-agent | gossip/*.py, consensus.py | tests/test_gossip_simulator_invariants.py | IN PROGRESS |
| 2 | Runner + Metrics Audit | runner-metrics-agent | run.py, gossip/simulator.py | Audit report + run.py debug additions | IN PROGRESS |
| 3 | Consensus Debug | consensus-debug-agent | gossip/simulator.py, consensus.py | Root cause analysis + fix | IN PROGRESS |
| 4 | Docs + Tests | docs-test-agent | Workstream outputs | phase2_11b_gossip_debug_results.md | IN PROGRESS |

## Constraints
- No firmware changes
- No datasets/ writes
- No hardcoded absolute paths
- Synthetic tests preferred (no real PAMAP2 needed for debug)
- Phase 2.12 blocked until validity passes

## Execution Plan

### Task A: Mark Phase 2.11 Results Invalid
- Update phase2_11_results.md: mark original 30 rows as invalid for B/R conclusion
- Update findings.md: document the anomaly

### Task B: Synthetic Gossip Invariant Tests
- Create `tests/test_gossip_simulator_invariants.py`
- 4+ deterministic cases proving R/topology/representation affect state
- Expose internal state: accumulated_labels/logits per node, message counts

### Task C: Audit Consensus + State Accumulation
- Verify _exchange_pair sends local_label (CONFIRMED: line 269 sends local_label)
- Verify R>0 actually changes per-node accumulated state
- Verify topology controls which pairs exchange
- Verify metrics use simulator output, not precomputed global fusion

### Task D: Audit run.py Metrics
- Verify each row calls simulator fresh
- Verify fusion_f1 from simulator output
- Add debug metrics: mean_known_nodes, mean_accumulated_state_size

### Task E: Synthetic Debug Run
- Create phase2_11b_synthetic_gossip_debug.yaml
- Run with handcrafted node_logits (contradictory predictions)
- Verify R/topology changes debug state

### Task F: PAMAP2 Rerun (after synthetic passes)
- Only if synthetic validity tests pass
- Small PAMAP2 pilot: line/full × R=0/1/2 × label_only/full_logits
- Verify debug metrics change, even if F1 still similar

### Task G: Compileall + Pytest

### Task H: Documentation Update

## Acceptance Criteria
1. ✅ superpowers/planning-with-files used
2. ✅ Phase 2.11 original results marked invalid for B/R conclusion
3. ✅ Deterministic gossip invariant tests exist and pass
4. ✅ Debug mode exposes state/history/known_nodes/total_bits
5. ✅ Synthetic debug run shows R/topology affecting internal state
6. ✅ run.py metrics do not reuse wrong global fusion output
7. ✅ compileall passes
8. ✅ pytest passes (or unrelated hardware tests excluded)
9. ✅ phase2_11b_gossip_debug_results.md exists
10. ✅ Clear go/no-go decision for Phase 2.12

## Root Cause (to be confirmed by workstreams)

**Hypothesis**: In `_exchange_pair`, both directions send `local_label` (original self prediction), not accumulated state. With identical local_label across all nodes (due to shared test data), exchange produces only duplicates. Fix: send the node's accumulated state (latest fused view from self+neighbors), not raw local_label.

## Phase 2.11b Timeline

- T+0: Create worklog, dispatch 4 agents
- T+5: Synthetic invariant tests written and passing
- T+10: Consensus debug identifies root cause
- T+15: run.py debug metrics added
- T+20: Synthetic CLI debug run completes
- T+30: PAMAP2 rerun (if synthetic passes)
- T+40: Documentation complete, Phase 2.12 go/no-go decision