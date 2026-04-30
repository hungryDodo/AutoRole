"""Tests for communication rounds simulator."""
import numpy as np

# Import from the simulator module when available
try:
    from swarm_sense.protocols.gossip.simulator import GossipSimulator
    HAS_SIMULATOR = True
except ImportError:
    HAS_SIMULATOR = False


def test_r0_no_communication():
    """R=0: local-only, no gossip exchange."""
    assert HAS_SIMULATOR, "simulator module not yet implemented by protocol-design-agent"
    np.random.seed(42)
    num_nodes = 3
    num_classes = 8
    n_samples = 50

    # Random logits
    logits = [np.random.randn(n_samples, num_classes).astype(np.float32) for _ in range(num_nodes)]
    labels = np.random.randint(0, num_classes, size=n_samples)

    sim = GossipSimulator(
        num_nodes=num_nodes,
        num_classes=num_classes,
        representation="full_logits",
        topology="full",
        rounds=0,
        top_k=1,
        seed=42,
    )

    for i in range(num_nodes):
        sim.set_node_data(i, labels, logits=logits[i])

    result = sim.run()

    # R=0: no communication, each node predicts from its own logits only
    assert result.rounds == 0
    assert result.total_messages == 0


def test_bits_total_calculation():
    """Verify bits_total = bits_per_message × messages_per_round × rounds."""
    assert HAS_SIMULATOR, "simulator module not yet implemented by protocol-design-agent"
    sim = GossipSimulator(
        num_nodes=3,
        num_classes=8,
        representation="label_only",
        topology="full",
        rounds=4,
        top_k=1,
        seed=42,
    )

    bits_per_msg = sim.bits_per_message
    edges_per_round = sim.topology.edges_per_round
    messages_per_round = sim.messages_per_round  # bidirectional: edges * 2

    expected_total = bits_per_msg * messages_per_round * 4
    # After setting data
    np.random.seed(42)
    for i in range(3):
        sim.set_node_data(i, np.array([0, 1, 2]), logits=np.random.randn(3, 8).astype(np.float32))
    result = sim.run()

    assert result.estimated_bits_total == expected_total
    assert result.messages_per_round == messages_per_round


def test_simulator_smoke_label_only():
    """Smoke test: simulator runs with label_only representation."""
    assert HAS_SIMULATOR, "simulator module not yet implemented by protocol-design-agent"
    np.random.seed(42)
    num_nodes = 3
    num_classes = 8
    n_samples = 20
    labels = np.random.randint(0, num_classes, size=n_samples)

    sim = GossipSimulator(
        num_nodes=num_nodes,
        num_classes=num_classes,
        representation="label_only",
        topology="line",
        rounds=2,
        top_k=1,
        seed=42,
    )

    for i in range(num_nodes):
        sim.set_node_data(i, labels)

    result = sim.run()
    assert result.fusion_f1 >= 0.0
    assert result.fusion_f1 <= 1.0


def test_simulator_smoke_full_logits():
    """Smoke test: simulator runs with full_logits representation."""
    assert HAS_SIMULATOR, "simulator module not yet implemented by protocol-design-agent"
    np.random.seed(42)
    num_nodes = 3
    num_classes = 8
    n_samples = 20
    labels = np.random.randint(0, num_classes, size=n_samples)
    logits = [np.random.randn(n_samples, num_classes).astype(np.float32) for _ in range(num_nodes)]

    sim = GossipSimulator(
        num_nodes=num_nodes,
        num_classes=num_classes,
        representation="full_logits",
        topology="full",
        rounds=1,
        top_k=1,
        seed=42,
    )

    for i in range(num_nodes):
        sim.set_node_data(i, labels, logits=logits[i])

    result = sim.run()
    assert result.fusion_f1 >= 0.0
    assert result.fusion_f1 <= 1.0


def test_simulator_smoke_topk_logits():
    """Smoke test: simulator runs with topk_logits representation."""
    assert HAS_SIMULATOR, "simulator module not yet implemented by protocol-design-agent"
    np.random.seed(42)
    num_nodes = 3
    num_classes = 8
    n_samples = 20
    k = 2
    labels = np.random.randint(0, num_classes, size=n_samples)

    # topk_data shape: (N, k, 2) with [class_idx, logit_value]
    topk = np.zeros((n_samples, k, 2), dtype=np.float32)
    for j in range(n_samples):
        for ki in range(k):
            topk[j, ki, 0] = np.random.randint(0, num_classes)
            topk[j, ki, 1] = np.random.randn()

    sim = GossipSimulator(
        num_nodes=num_nodes,
        num_classes=num_classes,
        representation="topk_logits",
        topology="ring",
        rounds=2,
        top_k=k,
        seed=42,
    )

    for i in range(num_nodes):
        sim.set_node_data(i, labels, topk_data=topk)

    result = sim.run()
    assert result.fusion_f1 >= 0.0
    assert result.fusion_f1 <= 1.0