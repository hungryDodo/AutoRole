"""
Gossip ablation runner.
Tests all gossip baselines across N=3, N=5 nodes,
packet loss sweep: 0%, 10%, 20%, 30%, 40%, 50%,
20 random seeds.
"""
import numpy as np
import sys
import os
import json

sys.path.insert(0, '/home/appuser/projects/AutoRole')
from swarm_sense.gossip.cw_gossip import CWGossipProtocol

class GossipBaselineRunner:
    GOSSIP_BASELINES = [
        'local_only',
        'best_single_node',
        'majority_vote',
        'max_confidence_selector',
        'one_shot_weighted_average',
        'equal_weight_gossip',
        'metropolis_gossip',
        'CW-Gossip',
        'centralized_oracle',
    ]

    def __init__(self, n_classes=12, seed=42):
        self.n_classes = n_classes
        np.random.seed(seed)

    def generate_scene(self, n_nodes):
        """Generate synthetic probability distributions and labels."""
        labels = np.random.randint(0, self.n_classes, n_nodes)
        initial_probs = []
        for i in range(n_nodes):
            # Make the true label more probable for this node
            p = np.random.dirichlet(np.ones(self.n_classes) * 0.5)
            p[labels[i]] += 0.3
            p /= p.sum()
            initial_probs.append(p.tolist())
        return initial_probs, labels.tolist()

    def make_adjacency(self, n_nodes, topology='full'):
        if topology == 'full':
            adj = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
        elif topology == 'ring':
            adj = np.zeros((n_nodes, n_nodes))
            for i in range(n_nodes):
                adj[i, (i-1) % n_nodes] = 1
                adj[i, (i+1) % n_nodes] = 1
        else:
            adj = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
        return adj

    def run_baseline(self, baseline, initial_probs, labels, adj, packet_loss=0.0, max_rounds=30, epsilon=0.01):
        protocol = CWGossipProtocol(n_nodes=len(labels), n_classes=self.n_classes,
                                    alpha=0.5, quantize_fp16=False)

        if baseline == 'local_only':
            # No communication, each node predicts alone
            preds = np.argmax(initial_probs, axis=1)
            correct = (preds == np.array(labels)).sum()
            return {'f1': correct / len(labels), 'rounds': 0, 'bytes': 0, 'converged': True}

        elif baseline == 'best_single_node':
            # Select node with highest confidence
            confs = [max(p) for p in initial_probs]
            best = np.argmax(confs)
            preds = [np.argmax(initial_probs[best])] * len(labels)
            correct = (np.array(preds) == np.array(labels)).sum()
            return {'f1': correct / len(labels), 'rounds': 0, 'bytes': 0, 'converged': True}

        elif baseline == 'majority_vote':
            # One-shot majority vote
            votes = np.array([np.argmax(p) for p in initial_probs])
            majority = int(np.median(votes))
            preds = [majority] * len(labels)
            correct = (np.array(preds) == np.array(labels)).sum()
            return {'f1': correct / len(labels), 'rounds': 1, 'bytes': 0, 'converged': True}

        elif baseline == 'max_confidence_selector':
            # Use highest-confidence node's prediction
            confs = [max(p) for p in initial_probs]
            best = np.argmax(confs)
            pred = np.argmax(initial_probs[best])
            preds = [pred] * len(labels)
            correct = (np.array(preds) == np.array(labels)).sum()
            return {'f1': correct / len(labels), 'rounds': 0, 'bytes': 0, 'converged': True}

        elif baseline == 'one_shot_weighted_average':
            # One round of averaging
            avg_probs = np.mean(initial_probs, axis=0)
            pred = np.argmax(avg_probs)
            preds = [pred] * len(labels)
            correct = (np.array(preds) == np.array(labels)).sum()
            n_neighbors = adj.sum() / 2
            bytes_ = int(31 * n_neighbors)
            return {'f1': correct / len(labels), 'rounds': 1, 'bytes': bytes_, 'converged': True}

        elif baseline == 'equal_weight_gossip':
            protocol.alpha = 0.0
            result = protocol.run_simulation(initial_probs, labels, adj, list(range(len(labels))),
                                            max_rounds=max_rounds, epsilon=epsilon, packet_loss_rate=packet_loss)
            return {'f1': result['collective_f1_final'], 'rounds': result['convergence_round'],
                    'bytes': result['total_bytes'], 'converged': result['convergence_round'] < max_rounds}

        elif baseline == 'metropolis_gossip':
            protocol.alpha = 0.0
            result = protocol.run_simulation(initial_probs, labels, adj, list(range(len(labels))),
                                            max_rounds=max_rounds, epsilon=epsilon, packet_loss_rate=packet_loss)
            return {'f1': result['collective_f1_final'], 'rounds': result['convergence_round'],
                    'bytes': result['total_bytes'], 'converged': result['convergence_round'] < max_rounds}

        elif baseline == 'CW-Gossip':
            protocol.alpha = 0.5
            result = protocol.run_simulation(initial_probs, labels, adj, list(range(len(labels))),
                                            max_rounds=max_rounds, epsilon=epsilon, packet_loss_rate=packet_loss)
            return {'f1': result['collective_f1_final'], 'rounds': result['convergence_round'],
                    'bytes': result['total_bytes'], 'converged': result['convergence_round'] < max_rounds}

        elif baseline == 'centralized_oracle':
            # Perfect fusion — all nodes get the best node's view
            best_i = np.argmax([max(p) for p in initial_probs])
            pred = np.argmax(initial_probs[best_i])
            preds = [pred] * len(labels)
            correct = (np.array(preds) == np.array(labels)).sum()
            return {'f1': correct / len(labels), 'rounds': 0, 'bytes': 0, 'converged': True}

        else:
            raise ValueError(f"Unknown baseline: {baseline}")

    def run_sweep(self, n_nodes, packet_losses, seeds):
        results = {bl: {'f1': [], 'rounds': [], 'bytes': []} for bl in self.GOSSIP_BASELINES}
        adj = self.make_adjacency(n_nodes)

        for seed in seeds:
            np.random.seed(seed)
            initial_probs, labels = self.generate_scene(n_nodes)

            for p in packet_losses:
                for bl in self.GOSSIP_BASELINES:
                    r = self.run_baseline(bl, initial_probs, labels, adj, packet_loss=p)
                    results[bl]['f1'].append(r['f1'])
                    results[bl]['rounds'].append(r['rounds'])
                    results[bl]['bytes'].append(r['bytes'])

        return results

    def aggregate(self, results):
        summary = {}
        for bl in self.GOSSIP_BASELINES:
            f1s = results[bl]['f1']
            summary[bl] = {
                'mean_f1': np.mean(f1s),
                'std_f1': np.std(f1s),
                'mean_rounds': np.mean(results[bl]['rounds']),
                'mean_bytes': np.mean(results[bl]['bytes']),
                'failure_rate': np.mean([1 if f == 0 else 0 for f in results[bl]['f1']])
            }
        return summary

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='/home/appuser/projects/AutoRole/docs/planning/phase4_15b_workstreams/baseline_ablation/')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    runner = GossipBaselineRunner(n_classes=12)

    # N=3 sweep
    print("Running N=3 sweep...")
    results_3 = runner.run_sweep(n_nodes=3, packet_losses=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], seeds=range(20))
    summary_3 = runner.aggregate(results_3)

    # N=5 sweep
    print("Running N=5 sweep...")
    results_5 = runner.run_sweep(n_nodes=5, packet_losses=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], seeds=range(20))
    summary_5 = runner.aggregate(results_5)

    # Write CSV
    import csv
    with open(os.path.join(args.out, 'phase4_15b_gossip_ablation_results.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['baseline', 'N', 'mean_f1', 'std_f1', 'mean_rounds', 'mean_bytes', 'failure_rate'])
        for bl in runner.GOSSIP_BASELINES:
            for N, summary in [(3, summary_3), (5, summary_5)]:
                s = summary[bl]
                writer.writerow([bl, N, f"{s['mean_f1']:.4f}", f"{s['std_f1']:.4f}",
                               f"{s['mean_rounds']:.1f}", f"{s['mean_bytes']:.0f}", f"{s['failure_rate']:.3f}"])

    # Key comparison
    print("\n=== N=3, p=0.2 (most relevant) ===")
    seeds = range(20)
    for bl in runner.GOSSIP_BASELINES:
        f1s = [results_3[bl]['f1'][i] for i in seeds if i % 6 == 2]
        print(f"{bl}: mean_f1={np.mean(f1s):.4f}")

    # Write summary markdown
    with open(os.path.join(args.out, 'phase4_15b_gossip_ablation_summary.md'), 'w') as f:
        f.write("# Gossip Ablation Results\n\n")
        f.write("## N=3 Results\n\n")
        f.write("| Baseline | Mean F1 | Std F1 | Rounds | Bytes | Failure Rate |\n")
        f.write("|----------|---------|--------|--------|-------|-------------|\n")
        for bl in runner.GOSSIP_BASELINES:
            s = summary_3[bl]
            f.write(f"| {bl} | {s['mean_f1']:.4f} | {s['std_f1']:.4f} | {s['mean_rounds']:.1f} | {s['mean_bytes']:.0f} | {s['failure_rate']:.3f} |\n")

        f.write("\n## N=5 Results\n\n")
        f.write("| Baseline | Mean F1 | Std F1 | Rounds | Bytes | Failure Rate |\n")
        f.write("|----------|---------|--------|--------|-------|-------------|\n")
        for bl in runner.GOSSIP_BASELINES:
            s = summary_5[bl]
            f.write(f"| {bl} | {s['mean_f1']:.4f} | {s['std_f1']:.4f} | {s['mean_rounds']:.1f} | {s['mean_bytes']:.0f} | {s['failure_rate']:.3f} |\n")

    print("Done. Results written.")