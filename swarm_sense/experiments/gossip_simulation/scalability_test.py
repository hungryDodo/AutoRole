"""
Scalability test for CW-Gossip protocol.
Test N ∈ {3, 5, 10} nodes with random geometric graph topology.
Measure: F1, convergence rounds, bytes per round vs N.
"""
import numpy as np
import sys
import os
import json

sys.path.insert(0, '/home/appuser/projects/AutoRole')
from swarm_sense.gossip.cw_gossip import CWGossipProtocol

def random_geometric_graph(n, radius=0.5, seed=42):
    """Generate random geometric graph adjacency matrix."""
    np.random.seed(seed)
    positions = np.random.rand(n, 2)
    adj = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            dist = np.linalg.norm(positions[i] - positions[j])
            if dist < radius:
                adj[i,j] = adj[j,i] = 1.0
    # Ensure connectivity (connect isolated nodes to nearest neighbor)
    degrees = adj.sum(axis=1)
    for i in range(n):
        if degrees[i] == 0:
            distances = [np.linalg.norm(positions[i] - positions[j]) for j in range(n) if j != i]
            nearest = np.argmin(distances)
            adj[i, nearest] = adj[nearest, i] = 1.0
    return adj

def generate_scalability_scenario(n_nodes, n_classes=12, seed=42):
    """Generate a scenario with diverse node beliefs.

    Each node has a "preferred" class that's either correct or wrong,
    with varying confidence levels. The scenario tests whether
    gossip can reach correct consensus despite individual errors.
    """
    np.random.seed(seed)
    labels = [3] * n_nodes  # all nodes should predict class 3

    initial_probs = []
    for i in range(n_nodes):
        probs = np.ones(n_classes) * 0.02

        # Some nodes are correct, some are wrong
        # For n=3: nodes 0,1 wrong; node 2 correct
        # For n=5: nodes 0,1,2 wrong; nodes 3,4 correct
        # For n=10: nodes 0-4 wrong; nodes 5-9 correct
        correct_threshold = n_nodes // 2

        if i < correct_threshold:
            # Wrong node: prefers wrong class with high conf
            wrong_class = (i * 7 + 5) % n_classes  # diverse wrong classes
            probs[wrong_class] = 0.85 - i * 0.05
            probs[3] = 0.05 + i * 0.02  # true class has small probability
        else:
            # Correct node: prefers true class with moderate conf
            probs[3] = 0.70 - (i - correct_threshold) * 0.03
            second_class = (3 + (i - correct_threshold) * 2) % n_classes
            probs[second_class] = 0.15

        probs /= probs.sum()
        initial_probs.append(probs)

    return initial_probs, labels

def run_scalability_test(out_dir):
    """Test scalability for N ∈ {3, 5, 10} nodes."""
    results = []

    for n in [3, 5, 10]:
        # Generate adjacency (random geometric graph for n > 3)
        if n == 3:
            adj = np.array([[0,1,1],[1,0,1],[1,1,0]], dtype=float)
        else:
            radius = 0.55 if n <= 5 else 0.45
            adj = random_geometric_graph(n, radius=radius, seed=42*n)

        initial_probs, labels = generate_scalability_scenario(n, seed=100+n)

        # CW-Gossip
        protocol = CWGossipProtocol(n_nodes=n, n_classes=12, alpha=0.5, quantize_fp16=False)
        result = protocol.run_simulation(initial_probs, labels, adj,
                                        node_positions=list(range(n)),
                                        max_rounds=50, epsilon=0.01)

        # Equal-gossip
        equal_protocol = CWGossipProtocol(n_nodes=n, n_classes=12, alpha=0.0, quantize_fp16=False)
        equal_result = equal_protocol.run_simulation(initial_probs, labels, adj,
                                                     node_positions=list(range(n)),
                                                     max_rounds=50, epsilon=0.01)

        n_neighbors = adj.sum(axis=1).mean()
        bytes_per_round = int(31 * n_neighbors)

        # Single best node
        individual_accs = [1.0 if np.argmax(p) == labels[0] else 0.0 for p in initial_probs]
        single_best = max(individual_accs)

        # Majority vote
        aggregated = np.array(initial_probs).sum(axis=0)
        majority_pred = np.argmax(aggregated)
        majority_acc = 1.0 if majority_pred == labels[0] else 0.0

        results.append({
            'n_nodes': n,
            'cw_gossip_f1': float(result['collective_f1_final']),
            'cw_gossip_rounds': result['convergence_round'],
            'equal_gossip_f1': float(equal_result['collective_f1_final']),
            'equal_gossip_rounds': equal_result['convergence_round'],
            'single_best_f1': float(single_best),
            'majority_vote_f1': float(majority_acc),
            'per_node_f1': result['per_node_f1'],
            'n_neighbors': float(n_neighbors),
            'bytes_per_round': bytes_per_round,
            'total_bytes_cw': bytes_per_round * result['convergence_round'],
            'total_bytes_equal': bytes_per_round * equal_result['convergence_round'],
            'improvement_cw_over_single': float(result['collective_f1_final'] - single_best),
            'improvement_cw_over_equal': float(result['collective_f1_final'] - equal_result['collective_f1_final']),
            'adjacency': adj.tolist(),
        })

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'scalability_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print("=== SCALABILITY RESULTS ===")
    print(f"{'N':>4} {'Single':>8} {'MajVote':>8} {'Equal':>8} {'CW-Gossip':>10} {'EqRounds':>8} {'CwRounds':>8}")
    for r in results:
        print(f"{r['n_nodes']:>4} {r['single_best_f1']:>8.4f} {r['majority_vote_f1']:>8.4f} "
              f"{r['equal_gossip_f1']:>8.4f} {r['cw_gossip_f1']:>10.4f} "
              f"{r['equal_gossip_rounds']:>8} {r['cw_gossip_rounds']:>8}")

    return results

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='/home/appuser/projects/AutoRole/docs/planning/phase4_15_scalability_results/')
    args = parser.parse_args()

    run_scalability_test(args.out)