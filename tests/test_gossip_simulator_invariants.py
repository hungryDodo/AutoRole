"""Deterministic invariant tests for GossipSimulator.

These tests verify that the simulator responds (or fails to respond) to
R/topology/representation changes, exposing the local_label bug in _exchange_pair.

Bug hypothesis: In _exchange_pair, nodes send their original local_label
(from set_node_data) instead of their accumulated state. This means:
- Information does NOT propagate multi-hop — neighbors only receive the
  sender's original label, not what the sender accumulated from others.
- Accumulated state grows (more copies of original labels) but never
  carries forward what a node learned from its neighbors.

Test strategy: construct synthetic scenarios where the difference between
"sending local_label" vs "sending accumulated state" would produce
different internal states and/or final predictions.
"""
import numpy as np
from numpy.typing import NDArray

try:
    from swarm_sense.protocols.gossip.simulator import GossipSimulator, NodeState
    HAS_SIMULATOR = True
except ImportError:
    HAS_SIMULATOR = False


# =============================================================================
# Test 1: R=0 vs R=1 — accumulated state and predictions must differ
# =============================================================================

def test_r0_vs_r1_accumulated_state_differs():
    """Case 1: R=0 vs R=1 with different local labels.

    Setup: 3 nodes with contradictory local labels that differ from y_test.
    Node0: all labels = 0  (matches y_test)
    Node1: all labels = 1  (wrong)
    Node2: all labels = 2  (wrong)
    y_test: all class 0

    R=0: each node predicts self → node predictions = [0,1,2] → final = 0 (smallest tiebreak)
    R=1: each node accumulates [0,1,2] from all pairs exchange.

    At R=1, node 0's accumulated state must contain MORE entries than at R=0
    (it should have received labels from nodes 1 and 2).
    If the bug exists (sending local_label), accumulated_labels = [0,1,2] for all nodes
    (copies of original local_labels from all nodes), which still differs from R=0.

    This test verifies that accumulated state SIZE differs between R=0 and R=1.
    """
    assert HAS_SIMULATOR, "simulator module not available"

    num_nodes = 3
    num_classes = 5
    n_samples = 10
    seed = 42

    y_test = np.zeros(n_samples, dtype=int)  # all class 0

    # Node 0 has correct labels; nodes 1,2 have wrong labels
    np.random.seed(seed)
    label_0 = y_test.copy()                       # all 0s (correct)
    label_1 = np.full(n_samples, 1, dtype=int)   # all 1s (wrong)
    label_2 = np.full(n_samples, 2, dtype=int)   # all 2s (wrong)

    # --- R=0 (no communication) ---
    sim_r0 = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="full",
        rounds=0, seed=seed
    )
    sim_r0.set_node_data(0, label_0)
    sim_r0.set_node_data(1, label_1)
    sim_r0.set_node_data(2, label_2)
    result_r0 = sim_r0.run()

    # --- R=1 (one full round) ---
    sim_r1 = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="full",
        rounds=1, seed=seed
    )
    sim_r1.set_node_data(0, label_0)
    sim_r1.set_node_data(1, label_1)
    sim_r1.set_node_data(2, label_2)
    result_r1 = sim_r1.run()

    # --- Assertions ---

    # Check accumulated state sizes (per node)
    for node_id in range(num_nodes):
        state_r0 = sim_r0.node_states[node_id]
        state_r1 = sim_r1.node_states[node_id]

        # R=0: each node has exactly 1 accumulated label (self only)
        assert len(state_r0.accumulated_labels) == 1, (
            f"Node {node_id} at R=0 should have 1 accumulated label, "
            f"got {len(state_r0.accumulated_labels)}"
        )

        # R=1 with full topology: each node should have received labels from
        # all other nodes, giving 3 total (self + 2 neighbors)
        # If the bug exists (sending local_label), we still get 3 entries,
        # but they're all copies of the original local_labels.
        assert len(state_r1.accumulated_labels) == 3, (
            f"Node {node_id} at R=1 full topology should have 3 accumulated labels, "
            f"got {len(state_r1.accumulated_labels)}. "
            f"This means nodes did NOT exchange with all peers."
        )

    # The accumulated state MUST be larger at R=1 than R=0
    total_accumulated_r0 = sum(len(s.accumulated_labels) for s in sim_r0.node_states)
    total_accumulated_r1 = sum(len(s.accumulated_labels) for s in sim_r1.node_states)
    assert total_accumulated_r1 > total_accumulated_r0, (
        f"Total accumulated labels at R=1 ({total_accumulated_r1}) must exceed "
        f"R=0 ({total_accumulated_r0})"
    )

    # At R=0: final predictions from majority vote over [0,1,2] → smallest = 0
    # At R=1: each node has [0,1,2] → each node votes 0 → final still 0
    # The key invariant we CAN test: accumulated state differs
    print(f"[test_r0_vs_r1] R=0 accumulated total: {total_accumulated_r0}")
    print(f"[test_r0_vs_r1] R=1 accumulated total: {total_accumulated_r1}")
    print(f"[test_r0_vs_r1] R=0 predictions: {result_r0.final_predictions[:5]}")
    print(f"[test_r0_vs_r1] R=1 predictions: {result_r1.final_predictions[:5]}")


# =============================================================================
# Test 2: Topology matters — line vs full at R=1
# =============================================================================

def test_topology_affects_accumulated_state_at_r1():
    """Case 2: line vs full topology at R=1 must produce different accumulated state.

    Setup: 3 nodes, information only at node 0 (correct), nodes 1&2 have wrong labels.
    y_test = class 0

    Line topology at R=1:
        Edge (0,1): exchange
        Edge (1,2): exchange
    Node 0 accumulates: [self_correct, neighbor_wrong]  → 2 entries
    Node 1 accumulates: [self_wrong, neighbor_correct, neighbor_wrong] → 3 entries
    Node 2 accumulates: [self_wrong, neighbor_wrong] → 2 entries

    Full topology at R=1:
        All pairs exchange simultaneously
    Node 0 accumulates: [self_correct, node1_wrong, node2_wrong] → 3 entries
    Node 1 accumulates: [self_wrong, node0_correct, node2_wrong] → 3 entries
    Node 2 accumulates: [self_wrong, node0_correct, node1_wrong] → 3 entries

    CRITICAL: Node 0's accumulated count at R=1 MUST differ between line (2)
    and full (3). If bug exists (sends local_label), node 0 still gets 2 entries
    in line (self + node1's local) and 3 in full (self + node1 + node2 locals).
    """
    assert HAS_SIMULATOR, "simulator module not available"

    num_nodes = 3
    num_classes = 5
    n_samples = 10
    seed = 99

    y_test = np.zeros(n_samples, dtype=int)  # all class 0

    np.random.seed(seed)
    label_0 = y_test.copy()                        # all 0s (correct)
    label_1 = np.full(n_samples, 3, dtype=int)    # all 3s (wrong)
    label_2 = np.full(n_samples, 4, dtype=int)    # all 4s (wrong)

    # --- Line topology R=1 ---
    sim_line = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="line",
        rounds=1, seed=seed
    )
    sim_line.set_node_data(0, label_0)
    sim_line.set_node_data(1, label_1)
    sim_line.set_node_data(2, label_2)
    result_line = sim_line.run()

    # --- Full topology R=1 ---
    sim_full = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="full",
        rounds=1, seed=seed
    )
    sim_full.set_node_data(0, label_0)
    sim_full.set_node_data(1, label_1)
    sim_full.set_node_data(2, label_2)
    result_full = sim_full.run()

    # --- Assertions ---

    # Node 0's accumulated count MUST differ between line and full
    node0_line_count = len(sim_line.node_states[0].accumulated_labels)
    node0_full_count = len(sim_full.node_states[0].accumulated_labels)

    assert node0_line_count < node0_full_count, (
        f"Node 0 accumulated count at R=1 must be smaller in line ({node0_line_count}) "
        f"than full ({node0_full_count}). Line topology only gives node 0 access to "
        f"node 1's data (direct neighbor). Full topology gives all nodes' data."
    )

    # In line topology, node 0 should have exactly 2 entries:
    # [self_correct_label, neighbor_wrong_label_from_node1]
    # Node 1 acts as intermediary but node 0 does NOT receive node 2's label
    # because node 1 sends only its OWN local_label (bug: not accumulated state)
    assert node0_line_count == 2, (
        f"Node 0 in line topology should have 2 accumulated labels "
        f"(self + node1's local_label), got {node0_line_count}. "
        f"If this is 3, node 0 is receiving node 2's label too, which should NOT "
        f"happen in a line topology where node 0 and node 2 are not adjacent."
    )

    # In full topology, node 0 should have 3 entries: self + node1 + node2
    assert node0_full_count == 3, (
        f"Node 0 in full topology should have 3 accumulated labels "
        f"(self + node1 + node2), got {node0_full_count}"
    )

    print(f"[test_topology] Line node0 accumulated: {node0_line_count}")
    print(f"[test_topology] Full node0 accumulated: {node0_full_count}")
    print(f"[test_topology] Line predictions: {result_line.final_predictions[:5]}")
    print(f"[test_topology] Full predictions: {result_full.final_predictions[:5]}")


# =============================================================================
# Test 3: R rounds matter — R=1 vs R=2 on line topology
# =============================================================================

def test_rounds_affect_accumulated_state_on_line():
    """Case 3: R=1 vs R=2 on line topology must differ.

    Setup: 3 nodes in line (0—1—2), correct information at node 0 only.
    Node0: correct labels (match y_test)
    Node1: wrong labels
    Node2: wrong labels
    y_test = class 0

    BUG ANALYSIS: _exchange_pair sends local_label (original), not accumulated state.
    So in R=1:
        - Node 0 sends local_label=correct to node 1
        - Node 1 sends local_label=wrong to node 0 AND to node 2
        - Node 2 sends local_label=wrong to node 1
    Node 0 accumulates: [correct, wrong] (self + node1's original)
    Node 1 accumulates: [wrong, correct, wrong] (self + node0 + node2's originals)
    Node 2 accumulates: [wrong, wrong] (self + node1's original)

    In R=2 (second round of line exchange):
        - Node 0 sends local_label=correct to node 1 (still correct, never updated)
        - Node 1 sends local_label=wrong to node 0 AND to node 2
        - Node 2 sends local_label=wrong to node 1
    Node 2 STILL does not receive node 0's correct label because node 1 forwards
    only its own original local_label, NOT what it received from node 0.

    KEY ASSERTION: Node 2's accumulated state at R=2 should be LARGER than at R=1
    IF information propagates correctly. But due to the bug, node 2 will still only
    get copies of node 1's original local_label.

    This test exposes whether R>1 can propagate information beyond 1 hop.
    """
    assert HAS_SIMULATOR, "simulator module not available"

    num_nodes = 3
    num_classes = 5
    n_samples = 10
    seed = 123

    y_test = np.zeros(n_samples, dtype=int)

    np.random.seed(seed)
    label_0 = y_test.copy()                        # all 0s (correct)
    label_1 = np.full(n_samples, 3, dtype=int)    # all 3s (wrong)
    label_2 = np.full(n_samples, 4, dtype=int)    # all 4s (wrong)

    # --- R=1 on line ---
    sim_r1 = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="line",
        rounds=1, seed=seed
    )
    sim_r1.set_node_data(0, label_0)
    sim_r1.set_node_data(1, label_1)
    sim_r1.set_node_data(2, label_2)
    result_r1 = sim_r1.run()

    # --- R=2 on line ---
    sim_r2 = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="line",
        rounds=2, seed=seed
    )
    sim_r2.set_node_data(0, label_0)
    sim_r2.set_node_data(1, label_1)
    sim_r2.set_node_data(2, label_2)
    result_r2 = sim_r2.run()

    # --- Assertions ---

    node2_r1 = len(sim_r1.node_states[2].accumulated_labels)
    node2_r2 = len(sim_r2.node_states[2].accumulated_labels)

    # At R=1 line: node 2 has [self_wrong, neighbor_wrong_from_node1] = 2 entries
    assert node2_r1 == 2, (
        f"Node 2 at R=1 line should have 2 accumulated labels, got {node2_r1}"
    )

    # At R=2 line: node 2 SHOULD have more than R=1 if information propagates.
    # Due to bug (sending local_label not accumulated), node 2 STILL only
    # gets node 1's original local_label, not node 0's correct data.
    # The accumulated count grows (duplicates accumulate) but the WRONG
    # information accumulates.

    # The key test: node 2's accumulated count should grow from R=1 to R=2.
    assert node2_r2 > node2_r1, (
        f"Node 2 accumulated labels at R=2 ({node2_r2}) must exceed R=1 ({node2_r1}). "
        f"If they are equal, information is NOT propagating beyond 1 hop — "
        f"the bug where nodes send local_label instead of accumulated state is confirmed."
    )

    print(f"[test_rounds] Node2 accumulated: R=1: {node2_r1}, R=2: {node2_r2}")
    print(f"[test_rounds] R=1 predictions: {result_r1.final_predictions[:5]}")
    print(f"[test_rounds] R=2 predictions: {result_r2.final_predictions[:5]}")

    # Additional check: node 2's accumulated labels at R=2 should include
    # data from node 0 (correct label) IF information propagates correctly.
    # Due to bug: node 2 only gets copies of local_labels, never node 0's correct data.
    node2_accumulated_r2 = sim_r2.node_states[2].accumulated_labels
    # Count how many entries match the correct label (class 0)
    correct_count_r2 = sum(
        int(np.all(arr == 0)) for arr in node2_accumulated_r2
    )
    # Due to bug: node 2 should NOT have any correct label entries at any R
    # (it only receives node 1's wrong label)
    # CORRECT implementation: at R=2, node 2 should receive node 0's correct data
    # via node 1's forwarding.
    print(f"[test_rounds] Node2 correct entries at R=2: {correct_count_r2} (should be > 0 if info propagates)")

    # CRITICAL BUG DETECTION: R=2 should NOT make predictions WORSE than R=1.
    # Due to the bug where nodes send local_label (not accumulated state),
    # node 2 accumulates MORE copies of the WRONG label at R=2, which can
    # flip its majority vote to the wrong class.
    # This assertion catches that regression.
    assert result_r2.fusion_f1 >= result_r1.fusion_f1, (
        f"R=2 fusion_f1 ({result_r2.fusion_f1:.4f}) should NOT be worse than "
        f"R=1 fusion_f1 ({result_r1.fusion_f1:.4f}). If it is, the bug is confirmed: "
        f"more rounds causes wrong labels to accumulate and dominate the majority vote."
    )


# =============================================================================
# Test 4: representation matters — internal state differs
# =============================================================================

def test_representation_differs_internally():
    """Case 4: label_only vs full_logits produce different internal representations.

    The two representations accumulate fundamentally different data:
    - label_only: accumulates class indices (Numpy int arrays)
    - full_logits: accumulates logit vectors (N, num_classes) float arrays

    While they may produce the same final F1 in some configurations (due to
    bugs in _compute_logits_predictions), their INTERNAL state differs.

    This test verifies that:
    1. label_only has accumulated_labels (not accumulated_logits)
    2. full_logits has accumulated_logits (not accumulated_labels)
    3. The accumulated state types differ as expected
    """
    assert HAS_SIMULATOR, "simulator module not available"

    num_nodes = 3
    num_classes = 5
    n_samples = 5
    seed = 777

    y_test = np.zeros(n_samples, dtype=int)

    np.random.seed(seed)
    label_0 = np.zeros(n_samples, dtype=int)
    label_1 = np.ones(n_samples, dtype=int)
    label_2 = np.full(n_samples, 2, dtype=int)

    # Build logits where each node favors a different class
    logits_0 = np.zeros((n_samples, num_classes), dtype=np.float32)
    logits_0[:, 0] = 10.0  # node 0 favors class 0
    logits_0[:, 1] = 1.0

    logits_1 = np.zeros((n_samples, num_classes), dtype=np.float32)
    logits_1[:, 0] = 1.0
    logits_1[:, 1] = 10.0  # node 1 favors class 1

    logits_2 = np.zeros((n_samples, num_classes), dtype=np.float32)
    logits_2[:, 0] = 1.0
    logits_2[:, 2] = 10.0  # node 2 favors class 2

    # --- label_only ---
    sim_label = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="full",
        rounds=1, seed=seed
    )
    sim_label.set_node_data(0, label_0)
    sim_label.set_node_data(1, label_1)
    sim_label.set_node_data(2, label_2)
    result_label = sim_label.run()

    # --- full_logits ---
    sim_logits = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="full_logits", topology="full",
        rounds=1, seed=seed
    )
    sim_logits.set_node_data(0, label_0, logits=logits_0)
    sim_logits.set_node_data(1, label_1, logits=logits_1)
    sim_logits.set_node_data(2, label_2, logits=logits_2)
    result_logits = sim_logits.run()

    # --- Assertions ---

    # label_only: nodes should have accumulated_labels, NOT accumulated_logits
    for node_id in range(num_nodes):
        state = sim_label.node_states[node_id]
        assert len(state.accumulated_labels) > 0, (
            f"label_only node {node_id} should have accumulated_labels"
        )
        assert len(state.accumulated_logits) == 0, (
            f"label_only node {node_id} should NOT have accumulated_logits, "
            f"but has {len(state.accumulated_logits)}"
        )

    # full_logits: nodes should have accumulated_logits, NOT accumulated_labels
    for node_id in range(num_nodes):
        state = sim_logits.node_states[node_id]
        assert len(state.accumulated_logits) > 0, (
            f"full_logits node {node_id} should have accumulated_logits"
        )
        # Note: full_logits also populates accumulated_labels from set_node_data
        # So we can't assert accumulated_labels is empty

    # The accumulated state type differs between representations
    label_has_labels = any(
        len(s.accumulated_labels) > 0 for s in sim_label.node_states
    )
    logits_has_logits = any(
        len(s.accumulated_logits) > 0 for s in sim_logits.node_states
    )
    assert label_has_labels, "label_only representation should accumulate labels"
    assert logits_has_logits, "full_logits representation should accumulate logits"

    print(f"[test_representation] label_only: accumulated_labels present={label_has_labels}")
    print(f"[test_representation] full_logits: accumulated_logits present={logits_has_logits}")
    print(f"[test_representation] label_only predictions: {result_label.final_predictions}")
    print(f"[test_representation] full_logits predictions: {result_logits.final_predictions}")

    # Note: Due to a bug in _compute_logits_predictions, the final predictions
    # may be the same even though the internal representations differ.
    # The bug is that _compute_logits_predictions uses majority_label_consensus(node_labels)
    # where node_labels = argmax(accumulated_logits[0]) — ignoring the averaged logits.
    # This test documents that the internal state IS different even if final predictions coincide.


# =============================================================================
# Test 5: Debug mode — expose internal per-node state
# =============================================================================

def _run_with_debug(
    num_nodes: int,
    num_classes: int,
    representation: str,
    topology: str,
    rounds: int,
    node_data: list,  # list of (label, logits, topk) tuples per node
    seed: int = 42,
) -> dict:
    """Run simulator and return debug dict with per-node internal state.

    Returns a dict with:
        - final_predictions: (N,) array
        - per_node: list of dicts with node_id, accumulated_labels, accumulated_logits
        - metrics: fusion_f1, fusion_accuracy, etc.
    """
    assert HAS_SIMULATOR, "simulator module not available"

    sim = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation=representation, topology=topology,
        rounds=rounds, seed=seed
    )

    for i, (label, logits, topk) in enumerate(node_data):
        sim.set_node_data(i, label, logits=logits, topk_data=topk)

    result = sim.run()

    per_node_debug = []
    for state in sim.node_states:
        node_info = {
            "node_id": state.node_id,
            "local_label": state.local_label,
            "accumulated_labels_count": len(state.accumulated_labels),
            "accumulated_labels": [
                arr.tolist() if isinstance(arr, np.ndarray) else arr
                for arr in state.accumulated_labels
            ],
        }
        if representation == "full_logits":
            node_info["accumulated_logits_count"] = len(state.accumulated_logits)
        if representation == "topk_logits":
            node_info["accumulated_topk_count"] = len(state.accumulated_topk)
        per_node_debug.append(node_info)

    return {
        "final_predictions": result.final_predictions.tolist(),
        "fusion_f1": result.fusion_f1,
        "fusion_accuracy": result.fusion_accuracy,
        "local_mean_f1": result.local_mean_f1,
        "per_node": per_node_debug,
        "topology": topology,
        "rounds": rounds,
        "representation": representation,
    }


def test_debug_mode_exposes_internal_state():
    """Debug mode test: verify we can inspect per-node accumulated state.

    This test doesn't assert failure — it verifies the debug interface works
    and prints internal state for manual inspection.
    """
    assert HAS_SIMULATOR, "simulator module not available"

    num_nodes = 3
    num_classes = 5
    n_samples = 8
    seed = 42

    y_test = np.zeros(n_samples, dtype=int)

    np.random.seed(seed)
    label_0 = y_test.copy()
    label_1 = np.full(n_samples, 1, dtype=int)
    label_2 = np.full(n_samples, 2, dtype=int)

    node_data = [
        (label_0, None, None),
        (label_1, None, None),
        (label_2, None, None),
    ]

    debug_r0 = _run_with_debug(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="full",
        rounds=0, node_data=node_data, seed=seed
    )

    debug_r1 = _run_with_debug(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="full",
        rounds=1, node_data=node_data, seed=seed
    )

    print("\n=== DEBUG MODE: R=0 ===")
    for node in debug_r0["per_node"]:
        print(f"  Node {node['node_id']}: accumulated_labels_count={node['accumulated_labels_count']}")
        print(f"    accumulated_labels = {node['accumulated_labels']}")

    print("\n=== DEBUG MODE: R=1 ===")
    for node in debug_r1["per_node"]:
        print(f"  Node {node['node_id']}: accumulated_labels_count={node['accumulated_labels_count']}")
        print(f"    accumulated_labels = {node['accumulated_labels']}")

    print(f"\nR=0 predictions: {debug_r0['final_predictions']}, F1={debug_r0['fusion_f1']:.4f}")
    print(f"R=1 predictions: {debug_r1['final_predictions']}, F1={debug_r1['fusion_f1']:.4f}")

    # Verify accumulated counts are as expected
    for node_r0, node_r1 in zip(debug_r0["per_node"], debug_r1["per_node"]):
        assert node_r0["accumulated_labels_count"] == 1, "R=0 should have 1 label per node"
        assert node_r1["accumulated_labels_count"] == 3, "R=1 full topology should have 3 labels per node"


# =============================================================================
# Test 6: Multi-hop information propagation bug (line topology, R=2)
# =============================================================================

def test_multihop_information_propagation():
    """Critical test: verify whether information can propagate >1 hop.

    Setup: 4 nodes in line (0—1—2—3), only node 0 has correct labels.
    Node0: correct (class 0)
    Node1: wrong (class 1)
    Node2: wrong (class 2)
    Node3: wrong (class 3)
    y_test: all class 0

    With CORRECT implementation: at R=2, node 3 should receive node 0's correct
    label via forwarding through nodes 1 and 2.

    With BUG (sending local_label): node 3 only ever receives node 2's original
    wrong label. Node 3's accumulated state at R=2 should NOT contain class 0.

    This test exposes the core bug: nodes forward only their original local_label,
    not what they accumulated from their neighbors.
    """
    assert HAS_SIMULATOR, "simulator module not available"

    num_nodes = 4
    num_classes = 6
    n_samples = 10
    seed = 999

    y_test = np.zeros(n_samples, dtype=int)  # all class 0

    np.random.seed(seed)
    label_0 = y_test.copy()                         # all 0s (correct)
    label_1 = np.full(n_samples, 1, dtype=int)      # all 1s (wrong)
    label_2 = np.full(n_samples, 2, dtype=int)      # all 2s (wrong)
    label_3 = np.full(n_samples, 3, dtype=int)      # all 3s (wrong)

    # --- R=1 on 4-node line ---
    sim_r1 = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="line",
        rounds=1, seed=seed
    )
    sim_r1.set_node_data(0, label_0)
    sim_r1.set_node_data(1, label_1)
    sim_r1.set_node_data(2, label_2)
    sim_r1.set_node_data(3, label_3)
    result_r1 = sim_r1.run()

    # --- R=2 on 4-node line ---
    sim_r2 = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="line",
        rounds=2, seed=seed
    )
    sim_r2.set_node_data(0, label_0)
    sim_r2.set_node_data(1, label_1)
    sim_r2.set_node_data(2, label_2)
    sim_r2.set_node_data(3, label_3)
    result_r2 = sim_r2.run()

    # --- R=3 on 4-node line ---
    sim_r3 = GossipSimulator(
        num_nodes=num_nodes, num_classes=num_classes,
        representation="label_only", topology="line",
        rounds=3, seed=seed
    )
    sim_r3.set_node_data(0, label_0)
    sim_r3.set_node_data(1, label_1)
    sim_r3.set_node_data(2, label_2)
    sim_r3.set_node_data(3, label_3)
    result_r3 = sim_r3.run()

    # --- Analyze accumulated state at each node ---

    def get_correct_count(state):
        """Count how many accumulated label entries are the correct class (0)."""
        return sum(int(np.all(arr == 0)) for arr in state.accumulated_labels)

    print("\n=== Multi-hop propagation test ===")
    for r, sim in [(1, sim_r1), (2, sim_r2), (3, sim_r3)]:
        print(f"\nR={r}:")
        for node_id in range(num_nodes):
            s = sim.node_states[node_id]
            correct = get_correct_count(s)
            print(f"  Node {node_id}: accumulated={len(s.accumulated_labels)}, "
                  f"correct_entries={correct}, labels={s.accumulated_labels}")

    # --- Key assertions ---

    # Node 3 (farthest from source) at R=1:
    # With the fix, node 3 receives node 2's accumulated[-1]=[0] (node0's label)
    # at edge (2,3), giving accumulated=[self=3, node2's_forwarded=0] = 2 entries.
    # correct_entries = 1 (node0's label is class 0)
    node3_r1 = sim_r1.node_states[3]
    assert len(node3_r1.accumulated_labels) == 2, (
        f"Node 3 at R=1 should have 2 accumulated labels, got {len(node3_r1.accumulated_labels)}"
    )
    assert get_correct_count(node3_r1) == 1, "Node 3 at R=1 should have 1 correct entry (node0's label=0)"

    # Node 3 at R=2: with correct forwarding, should have
    # [self_wrong=3, node2_wrong=2, node1_wrong=1, node0_correct=0] = 4 entries
    # With BUG (sending local_label): node 3 only gets node 2's original wrong label,
    # so still [self=3, node2=2] = 2 entries (or more if duplicates accumulate)
    node3_r2 = sim_r2.node_states[3]
    node3_r3 = sim_r3.node_states[3]

    # BUG DETECTION: If node 3 has the same number of accumulated labels at R=2
    # as at R=1, information is NOT propagating.
    len_r1 = len(node3_r1.accumulated_labels)
    len_r2 = len(node3_r2.accumulated_labels)
    len_r3 = len(node3_r3.accumulated_labels)

    print(f"\nNode 3 accumulated count: R=1:{len_r1}, R=2:{len_r2}, R=3:{len_r3}")

    # The bug: node 3's accumulated state does NOT grow with R because
    # node 2 only sends its original local_label=2, never forwarding node 0's correct label.
    # At R=2, node 3 might have more entries (duplicates of original labels)
    # but they are all copies of local_labels, not propagated information.

    # CORRECT IMPLEMENTATION: node 3 at R=3 should have ALL 4 nodes' labels,
    # giving 4 entries with 1 correct (from node 0).

    # For this test, we verify that accumulated state grows with R.
    # If it doesn't, the bug is confirmed.
    assert len_r3 > len_r1, (
        f"Node 3 accumulated count at R=3 ({len_r3}) must exceed R=1 ({len_r1}). "
        f"If it does not, information is not propagating multi-hop."
    )

    # CRITICAL BUG ASSERTION: Node 3 should have received CORRECT information
    # from node 0 by R=3 (3 hops away, diameter=3).
    # Due to the bug (sending local_label, not accumulated state), node 3 NEVER
    # receives node 0's correct label. Node 3's correct_entries should be > 0
    # at R=3 if information propagates correctly.
    correct_r3 = get_correct_count(node3_r3)
    assert correct_r3 > 0, (
        f"Node 3 at R=3 should have received correct label from node 0 "
        f"(3 hops away, diameter=3), but correct_entries={correct_r3}. "
        f"This confirms the bug: nodes send local_label (original) instead of "
        f"accumulated state, so node 1 forwards only its own original wrong label, "
        f"never what it received from node 0."
    )


# =============================================================================
# Run all tests
# =============================================================================

if __name__ == "__main__":
    import sys

    tests = [
        ("test_r0_vs_r1_accumulated_state_differs", test_r0_vs_r1_accumulated_state_differs),
        ("test_topology_affects_accumulated_state_at_r1", test_topology_affects_accumulated_state_at_r1),
        ("test_rounds_affect_accumulated_state_on_line", test_rounds_affect_accumulated_state_on_line),
        ("test_representation_differs_internally", test_representation_differs_internally),
        ("test_debug_mode_exposes_internal_state", test_debug_mode_exposes_internal_state),
        ("test_multihop_information_propagation", test_multihop_information_propagation),
    ]

    passed = 0
    failed = 0
    results = []

    for name, fn in tests:
        try:
            print(f"\n{'='*60}")
            print(f"Running: {name}")
            print('='*60)
            fn()
            print(f"PASSED: {name}")
            results.append((name, "PASSED"))
            passed += 1
        except AssertionError as e:
            print(f"FAILED: {name}")
            print(f"  AssertionError: {e}")
            results.append((name, f"FAILED: {e}"))
            failed += 1
        except Exception as e:
            print(f"ERROR: {name}")
            print(f"  {type(e).__name__}: {e}")
            results.append((name, f"ERROR: {type(e).__name__}: {e}"))
            failed += 1

    print(f"\n{'='*60}")
    print(f"SUMMARY: {passed} passed, {failed} failed out of {len(tests)} tests")
    print('='*60)
    for name, status in results:
        print(f"  {status}: {name}")

    sys.exit(0 if failed == 0 else 1)
