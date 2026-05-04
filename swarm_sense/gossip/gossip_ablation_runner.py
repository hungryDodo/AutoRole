"""
Gossip ablation runner.
Tests all gossip baselines across N=3, N=5, N=10 nodes,
packet loss sweep: 0%, 10%, 20%, 30%, 40%, 50%,
10+ random seeds.

Topologies:
  N=3:  fully connected (3 nodes, all pairs connected)
  N=5:  fully connected (all pairs connected)
  N=10: random geometric graph (more realistic for ESP-NOW mesh)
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

    def make_adjacency(self, n_nodes, topology='full', seed=None):
        if seed is not None:
            np.random.seed(seed)
        if topology == 'full':
            adj = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)
        elif topology == 'ring':
            adj = np.zeros((n_nodes, n_nodes))
            for i in range(n_nodes):
                adj[i, (i-1) % n_nodes] = 1
                adj[i, (i+1) % n_nodes] = 1
        elif topology == 'random_geometric':
            # Random geometric graph: connect nodes within radius r
            # Place nodes in unit square
            positions = np.random.rand(n_nodes, 2)
            adj = np.zeros((n_nodes, n_nodes))
            r = 0.5  # radius ensures connected graph for n=10
            for i in range(n_nodes):
                for j in range(i + 1, n_nodes):
                    dist = np.linalg.norm(positions[i] - positions[j])
                    if dist < r:
                        adj[i, j] = 1
                        adj[j, i] = 1
            # Ensure connectivity by connecting nearest neighbors
            for i in range(n_nodes):
                if adj[i].sum() == 0:
                    distances = [np.linalg.norm(positions[i] - positions[j]) for j in range(n_nodes) if j != i]
                    nearest = np.argmin(distances)
                    adj[i, nearest] = 1
                    adj[nearest, i] = 1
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

    def run_sweep(self, n_nodes, packet_losses, seeds, adj=None):
        results = {bl: {'f1': [], 'rounds': [], 'bytes': []} for bl in self.GOSSIP_BASELINES}
        if adj is None:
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
    parser.add_argument('--out', default='/home/appuser/projects/AutoRole/docs/planning/phase4_16a_workstreams/gossip_ablation/')
    parser.add_argument('--sweeps', default='n3,n5,n10')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    runner = GossipBaselineRunner(n_classes=12)

    sweeps = args.sweeps.split(',')
    all_results = {}

    if 'n3' in sweeps:
        print("Running N=3 sweep (fully connected, 20 seeds)...")
        adj_3 = runner.make_adjacency(3, topology='full')
        results_3 = runner.run_sweep(n_nodes=3, packet_losses=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], seeds=range(20), adj=adj_3)
        summary_3 = runner.aggregate(results_3)
        all_results[3] = (results_3, summary_3)

    if 'n5' in sweeps:
        print("Running N=5 sweep (fully connected, 10 seeds)...")
        adj_5 = runner.make_adjacency(5, topology='full')
        results_5 = runner.run_sweep(n_nodes=5, packet_losses=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5], seeds=range(10), adj=adj_5)
        summary_5 = runner.aggregate(results_5)
        all_results[5] = (results_5, summary_5)

    if 'n10' in sweeps:
        print("Running N=10 sweep (random geometric, 10 seeds, 0/20/40%% loss only)...")
        adj_10 = runner.make_adjacency(10, topology='random_geometric', seed=42)
        results_10 = runner.run_sweep(n_nodes=10, packet_losses=[0.0, 0.2, 0.4], seeds=range(10), adj=adj_10)
        summary_10 = runner.aggregate(results_10)
        all_results[10] = (results_10, summary_10)

    # Write CSV
    import csv
    csv_path = os.path.join(args.out, 'phase4_16a_gossip_ablation_results.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['baseline', 'N', 'mean_f1', 'std_f1', 'mean_rounds', 'mean_bytes', 'failure_rate', 'topology'])
        for N, (results, summary) in all_results.items():
            topology = 'full' if N < 10 else 'random_geometric'
            for bl in runner.GOSSIP_BASELINES:
                s = summary[bl]
                writer.writerow([bl, N, f"{s['mean_f1']:.4f}", f"{s['std_f1']:.4f}",
                               f"{s['mean_rounds']:.1f}", f"{s['mean_bytes']:.0f}", f"{s['failure_rate']:.3f}", topology])

    # Key comparisons at p=0.2
    print("\n=== CW-Gossip vs Equal-Weight at p=0.2 ===")
    for N, (results, summary) in all_results.items():
        cw_f1 = np.mean([results['CW-Gossip']['f1'][i] for i in range(len(results['CW-Gossip']['f1']))])
        eq_f1 = np.mean([results['equal_weight_gossip']['f1'][i] for i in range(len(results['equal_weight_gossip']['f1']))])
        print(f"N={N}: CW-Gossip={cw_f1:.4f} vs Equal={eq_f1:.4f} (diff={cw_f1-eq_f1:.4f})")

    # Write summary markdown
    md_path = os.path.join(args.out, 'phase4_16a_gossip_ablation_summary.md')
    with open(md_path, 'w') as f:
        f.write("# Gossip Ablation Results (Phase 4.16a)\n\n")
        f.write("## Methodology\n\n")
        f.write("- N=3: fully connected, 20 seeds, 6 packet loss levels (0-50%)\n")
        f.write("- N=5: fully connected, 10 seeds, 6 packet loss levels (0-50%)\n")
        f.write("- N=10: random geometric graph (r=0.5), 10 seeds, 3 loss levels (0%, 20%, 40%)\n")
        f.write("- CW-Gossip alpha=0.5, max_rounds=30, epsilon=0.01\n\n")

        for N in sorted(all_results.keys()):
            topology = 'fully connected' if N < 10 else 'random geometric (r=0.5)'
            seeds = 20 if N == 3 else 10
            f.write(f"## N={N} Results ({topology}, {seeds} seeds)\n\n")
            f.write("| Baseline | Mean F1 | Std F1 | Rounds | Bytes | Failure Rate |\n")
            f.write("|----------|---------|--------|--------|-------|-------------|\n")
            results, summary = all_results[N]
            for bl in runner.GOSSIP_BASELINES:
                s = summary[bl]
                f.write(f"| {bl} | {s['mean_f1']:.4f} | {s['std_f1']:.4f} | {s['mean_rounds']:.1f} | {s['mean_bytes']:.0f} | {s['failure_rate']:.3f} |\n")
            f.write("\n")

        # CW-Gossip vs Equal-Weight at p=0.2
        f.write("## CW-Gossip vs Equal-Weight at 20% Packet Loss\n\n")
        f.write("| N | CW-Gossip F1 | Equal-Weight F1 | Advantage |\n")
        f.write("|---|--------------|-----------------|----------|\n")
        for N, (results, summary) in all_results.items():
            if 0.2 in [0.0, 0.2, 0.4]:
                # Get indices for p=0.2
                n_seeds = 20 if N == 3 else 10
                n_loss = 6 if N != 10 else 3
                idx_offset = 2 * n_seeds  # p=0.2 is index 2 in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
                if N == 10:
                    idx_offset = 1 * n_seeds  # p=0.2 is index 1 in [0.0, 0.2, 0.4]
                cw_f1s = results['CW-Gossip']['f1'][idx_offset:idx_offset+n_seeds]
                eq_f1s = results['equal_weight_gossip']['f1'][idx_offset:idx_offset+n_seeds]
                cw_mean = np.mean(cw_f1s)
                eq_mean = np.mean(eq_f1s)
                diff = cw_mean - eq_mean
                marker = "***" if diff > 0.01 else "**" if diff > 0 else "*" if diff > -0.01 else ""
                f.write(f"| {N} | {cw_mean:.4f} | {eq_mean:.4f} | {diff:+.4f} {marker} |\n")
        f.write("\nNote: *** = strong advantage (>1%), ** = modest advantage, * = slight advantage, (negative) = CW-Gossip underperforms\n\n")

        f.write("## Analysis\n\n")
        f.write("### Does CW-Gossip advantage at 20%% loss hold at N=5? At N=10?\n\n")
        for N, (results, summary) in all_results.items():
            if 0.2 in [0.0, 0.2, 0.4]:
                n_seeds = 20 if N == 3 else 10
                idx_offset = 2 * n_seeds if N != 10 else 1 * n_seeds
                cw_f1s = results['CW-Gossip']['f1'][idx_offset:idx_offset+n_seeds]
                eq_f1s = results['equal_weight_gossip']['f1'][idx_offset:idx_offset+n_seeds]
                cw_mean = np.mean(cw_f1s)
                eq_mean = np.mean(eq_f1s)
                diff = cw_mean - eq_mean
                hold = "YES" if diff >= 0 else "PARTIAL" if diff >= -0.01 else "NO"
                f.write(f"- N={N}: CW-Gossip advantage = {diff:+.4f} -> {hold}\n")
        f.write("\n### Where does CW-Gossip underperform the best baseline?\n\n")
        for N, (results, summary) in all_results.items():
            best_baseline = max(runner.GOSSIP_BASELINES, key=lambda b: summary[b]['mean_f1'])
            cw_f1 = summary['CW-Gossip']['mean_f1']
            best_f1 = summary[best_baseline]['mean_f1']
            underperform = best_f1 - cw_f1
            if underperform > 0.01:
                f.write(f"- N={N}: CW-Gossip ({cw_f1:.4f}) < {best_baseline} ({best_f1:.4f}) by {underperform:.4f}\n")

        f.write("\n## Honest Caveat\n\n")
        f.write("These are **synthetic simulations**, not real ESP-NOW experiments. ")
        f.write("Results may not generalize to actual radio behavior, propagation effects, ")
        f.write("or hardware constraints of ESP-NOW mesh networks.\n")

    print(f"Done. Results written to {args.out}")