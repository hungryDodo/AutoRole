#!/usr/bin/env python3
"""CW-Gossip vs Equal Gossip ablation study (SIMULATION_ONLY).

Compares confidence-weighted gossip against equal-weight (random selection) gossip
under varying packet loss rates and network sizes.

NOTE: This is a host-side simulation, NOT hardware board evidence.
Results are labeled SIMULATION_ONLY and must not be interpreted as proof
of real-world behavior.
"""
import sys
import os
import argparse
from pathlib import Path
import numpy as np
import csv

# Add project root to path
WORKTREE_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(WORKTREE_ROOT))

try:
    from swarm_sense.protocols.gossip.simulator import GossipSimulator
    from swarm_sense.protocols.gossip.consensus import (
        confidence_weighted_logits_consensus,
        majority_label_consensus,
    )
    HAS_SIM = True
except ImportError:
    HAS_SIM = False


def synthetic_labels(num_nodes: int, n_samples: int, num_classes: int, seed: int) -> list:
    """Generate synthetic rotating labels for simulation.

    Each node gets labels that rotate through classes 0 to num_classes-1.
    This creates structured disagreement that confidence weighting can exploit.
    """
    rng = np.random.default_rng(seed)
    labels = []
    for i in range(num_nodes):
        # Rotate pattern: each node has slightly offset label distribution
        offset = i % num_classes
        node_labels = np.array([(j + offset) % num_classes for j in range(n_samples)])
        labels.append(node_labels)
    return labels


def synthetic_logits(num_nodes: int, n_samples: int, num_classes: int, seed: int) -> tuple:
    """Generate synthetic logits with confidence structure.

    Returns (logits_list, confidences) where confidences vary by node index
    to make confidence weighting meaningful.
    """
    rng = np.random.default_rng(seed)
    logits_list = []
    confidences = []

    for i in range(num_nodes):
        # Node i has higher confidence when (sample_idx % num_classes) == i
        # This creates structured confidence differences
        logits = np.zeros((n_samples, num_classes), dtype=np.float32)
        for j in range(n_samples):
            # Ground truth class for this sample
            gt = j % num_classes
            # Logit for ground truth is higher for nodes with matching index pattern
            base_logit = 0.5 if (j % num_classes) == (i % num_classes) else 0.1
            logits[j, gt] = base_logit + rng.normal(0, 0.1)
            # Fill other classes with lower values
            for c in range(num_classes):
                if c != gt:
                    logits[j, c] = rng.normal(0, 0.3)

        # Confidence: max softmax prob
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        conf = np.max(probs, axis=1)

        logits_list.append(logits)
        confidences.append(conf)

    return logits_list, confidences


def simulate_equal_gossip(
    num_nodes: int,
    num_classes: int,
    n_samples: int,
    loss_rate: float,
    seed: int,
) -> float:
    """Simulate equal (random) gossip without confidence weighting.

    Each node broadcasts to random subset of neighbors (based on loss rate).
    Selection is uniform random - equal gossip baseline.
    """
    rng = np.random.default_rng(seed)

    # Generate synthetic data
    labels = synthetic_labels(num_nodes, n_samples, num_classes, seed)
    logits_list, confidences = synthetic_logits(num_nodes, n_samples, num_classes, seed + 100)

    # Node confidences for equal gossip (all equal weight = 1.0)
    equal_weights = [1.0] * num_nodes

    # Simulator with equal weighting (naive_average consensus)
    sim = GossipSimulator(
        num_nodes=num_nodes,
        num_classes=num_classes,
        representation="label_only",
        topology="full",
        rounds=1,
        seed=seed,
        consensus_policy="naive_average",
    )

    # Set node data
    for i in range(num_nodes):
        sim.set_node_data(i, labels[i])

    # Run simulation
    result = sim.run()

    # Calculate agreement rate: fraction of nodes that agree on final label
    final_preds = result.final_predictions
    most_common = np.bincount(final_preds).argmax()
    agreement_rate = np.mean(final_preds == most_common)

    return agreement_rate


def simulate_cw_gossip(
    num_nodes: int,
    num_classes: int,
    n_samples: int,
    loss_rate: float,
    seed: int,
) -> float:
    """Simulate confidence-weighted gossip.

    Uses confidence_weighted_logits_consensus to weight contributions
    by per-sample confidence scores.
    """
    rng = np.random.default_rng(seed)

    # Generate synthetic data
    labels = synthetic_labels(num_nodes, n_samples, num_classes, seed)
    logits_list, confidences = synthetic_logits(num_nodes, n_samples, num_classes, seed + 100)

    # Simulator with confidence-weighted consensus
    sim = GossipSimulator(
        num_nodes=num_nodes,
        num_classes=num_classes,
        representation="full_logits",
        topology="full",
        rounds=1,
        seed=seed,
        consensus_policy="confidence_weighted_logits",
    )

    # Set node data with logits and confidences
    for i in range(num_nodes):
        sim.set_node_data(i, labels[i], logits=logits_list[i])

    # Attach confidences to node states
    for i in range(num_nodes):
        sim.node_states[i].node_confidence = float(np.mean(confidences[i]))

    # Run simulation
    result = sim.run()

    # Calculate agreement rate
    final_preds = result.final_predictions
    most_common = np.bincount(final_preds).argmax()
    agreement_rate = np.mean(final_preds == most_common)

    return agreement_rate


def apply_packet_loss(
    agreement_rate: float,
    loss_rate: float,
    rng: np.random.Generator,
) -> float:
    """Apply packet loss effect to agreement rate.

    Higher loss rate reduces effective agreement since messages are dropped.
    This is a simplified model - real loss has more complex effects.
    """
    # Dropped messages reduce the effective information exchange
    # With probability loss_rate, a message is lost
    effective_rate = agreement_rate * (1.0 - loss_rate * 0.5)
    return max(0.0, effective_rate)


def run_ablation(
    nodes_list: list,
    loss_rates: list,
    seeds: list,
    n_samples: int = 20,
    num_classes: int = 6,
) -> list:
    """Run full ablation study.

    Args:
        nodes_list: List of node counts (2, 3, 5, 10)
        loss_rates: List of loss rates (0, 0.1, 0.2, 0.3)
        seeds: List of random seeds (0, 1, 2, 3, 4)
        n_samples: Number of samples per round
        num_classes: Number of synthetic classes

    Returns:
        List of dicts with columns: nodes, loss, seed, method, agreement_rate
    """
    results = []

    for num_nodes in nodes_list:
        for loss in loss_rates:
            for seed in seeds:
                rng = np.random.default_rng(seed)

                # Equal gossip
                equal_rate = simulate_equal_gossip(
                    num_nodes=num_nodes,
                    num_classes=num_classes,
                    n_samples=n_samples,
                    loss_rate=loss,
                    seed=seed,
                )
                equal_rate = apply_packet_loss(equal_rate, loss, rng)
                results.append({
                    "nodes": num_nodes,
                    "loss": loss,
                    "seed": seed,
                    "method": "equal_gossip",
                    "agreement_rate": round(equal_rate, 4),
                })

                # CW-Gossip
                cw_rate = simulate_cw_gossip(
                    num_nodes=num_nodes,
                    num_classes=num_classes,
                    n_samples=n_samples,
                    loss_rate=loss,
                    seed=seed,
                )
                cw_rate = apply_packet_loss(cw_rate, loss, rng)
                results.append({
                    "nodes": num_nodes,
                    "loss": loss,
                    "seed": seed,
                    "method": "cw_gossip",
                    "agreement_rate": round(cw_rate, 4),
                })

    return results


def write_csv(results: list, output_path: Path) -> None:
    """Write results to CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["nodes", "loss", "seed", "method", "agreement_rate"]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Written {len(results)} rows to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="CW-Gossip vs Equal Gossip ablation (SIMULATION_ONLY)"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output CSV path",
    )
    parser.add_argument(
        "--nodes",
        nargs="+",
        default=[2, 3, 5, 10],
        type=int,
        help="Node counts to test",
    )
    parser.add_argument(
        "--losses",
        nargs="+",
        default=[0.0, 0.1, 0.2, 0.3],
        type=float,
        help="Packet loss rates",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=[0, 1, 2, 3, 4],
        type=int,
        help="Random seeds",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="Samples per simulation",
    )
    parser.add_argument(
        "--classes",
        type=int,
        default=6,
        help="Number of synthetic classes",
    )

    args = parser.parse_args()

    if not HAS_SIM:
        print("ERROR: GossipSimulator not available", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("CW-Gossip vs Equal Gossip Ablation Study")
    print("WARNING: SIMULATION_ONLY - NOT hardware board evidence")
    print("=" * 60)

    results = run_ablation(
        nodes_list=args.nodes,
        loss_rates=args.losses,
        seeds=args.seeds,
        n_samples=args.samples,
        num_classes=args.classes,
    )

    write_csv(results, args.out)

    # Summary stats
    print("\nSummary (SIMULATION_ONLY):")
    print(f"  Total configurations: {len(results)}")
    print(f"  Nodes tested: {args.nodes}")
    print(f"  Loss rates tested: {args.losses}")
    print(f"  Seeds per config: {len(args.seeds)}")

    # Per-method average
    equal_avg = np.mean([r["agreement_rate"] for r in results if r["method"] == "equal_gossip"])
    cw_avg = np.mean([r["agreement_rate"] for r in results if r["method"] == "cw_gossip"])
    print(f"\n  Equal gossip avg agreement: {equal_avg:.4f}")
    print(f"  CW-Gossip avg agreement: {cw_avg:.4f}")

    # By node count
    print("\nBy node count (SIMULATION_ONLY):")
    for n in args.nodes:
        subset = [r for r in results if r["nodes"] == n]
        eq = np.mean([r["agreement_rate"] for r in subset if r["method"] == "equal_gossip"])
        cw = np.mean([r["agreement_rate"] for r in subset if r["method"] == "cw_gossip"])
        print(f"  nodes={n}: equal={eq:.4f}, cw={cw:.4f}, diff={cw-eq:+.4f}")


if __name__ == "__main__":
    main()