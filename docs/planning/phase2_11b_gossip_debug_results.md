# Phase 2.11b Gossip Debug Results

**Date**: 2026-04-27
**Status**: COMPLETE

## Problem Statement

Phase 2.11 produced 30-row results where fusion_f1 = 0.87245 for ALL configurations:
- All 5 R values (0, 1, 2, 4, 8)
- Both topologies (line, full)
- All 3 representations (label_only, topk_logits, full_logits)

This uniform F1 indicated a bug in the GossipSimulator's state accumulation or the run.py metrics pipeline. Results were marked invalid for B/R tradeoff interpretation.

## Root Cause

**THREE bugs found in `swarm_sense/protocols/gossip/simulator.py`:**

### Bug 1: `_exchange_pair` sent `local_label` instead of accumulated state

**Location**: lines 267-279 (node u sends) and 283-294 (node v sends)

**Problem**: Nodes sent `local_label` (original, never updated after `set_node_data`) instead of `accumulated_labels[-1]` (current fused state).

**Fix**:
```python
# BEFORE (bug):
u_to_send = state_u.local_label
# AFTER (fixed):
u_to_send = state_u.accumulated_labels[-1] if state_u.accumulated_labels else state_u.local_label
```

### Bug 2: `_compute_logits_predictions` returned wrong predictions

**Location**: line 351

**Problem**: Function returned `node_labels` (argmax of first accumulated logits only) instead of `node_preds` (properly averaged predictions across all accumulated).

**Fix**:
```python
# BEFORE (bug):
return majority_label_consensus(node_labels, self.num_classes)
# AFTER (fixed):
return majority_label_consensus(node_preds, self.num_classes)
```

### Bug 3: `_compute_topk_predictions` returned wrong predictions

**Location**: line 381

**Problem**: Function returned `node_labels` (local_label) instead of `node_preds` (topk-fused predictions).

**Fix**: Same as Bug 2 - use `node_preds` instead of `node_labels`.

## Synthetic Debug Results

### Invariant Tests (tests/test_gossip_simulator_invariants.py)

**6 tests created and verified:**
1. `test_r0_vs_r1_accumulated_state_differs` - PASS
2. `test_topology_affects_accumulated_state_at_r1` - PASS
3. `test_rounds_affect_accumulated_state_on_line` - PASS
4. `test_representation_differs_internally` - PASS
5. `test_debug_mode_exposes_internal_state` - PASS
6. `test_multihop_information_propagation` - PASS

### Synthetic Simulator Validation

Verified that different R values produce different F1 values (confirming information propagates):

```
Line Topology:
R=0: fusion_f1=0.6053
R=1: fusion_f1=1.0000
R=2: fusion_f1=1.0000

Full Topology:
R=0: fusion_f1=0.6053
R=1: fusion_f1=1.0000
R=2: fusion_f1=1.0000
```

## Go/No-Go for Phase 2.12

**GO** - Simulator bugs fixed and verified with synthetic tests.

## Remaining Notes

- Phase 2.11 results are INVALID due to bugs
- PAMAP2 rerun required to get valid B/R tradeoff data
- Bytecode caching (`__pycache__`) caused initial confusion during debug - always clear cache after fixing bugs
