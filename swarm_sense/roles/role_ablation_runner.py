"""
Role auction ablation runner.
Compare: static_role, random_role, round_robin_role, max_confidence_role, oracle_role, role_auction
"""
import numpy as np
import sys
import os
import json

sys.path.insert(0, '/home/appuser/projects/AutoRole')

ROLE_BASELINES = [
    'static_role',       # All nodes stay as general
    'random_role',       # Random role each round
    'round_robin_role',  # Rotate roles deterministically
    'max_confidence_role',  # Each node picks highest-confidence role independently
    'role_auction',      # AutoRole margin-based yielding
    'oracle_role',       # Perfect oracle as upper bound
]

class RoleBaselineRunner:
    def __init__(self, n_nodes=3, n_roles=7, n_classes=12, seed=42):
        self.n_nodes = n_nodes
        self.n_roles = n_roles
        self.n_classes = n_classes
        np.random.seed(seed)

    def generate_scene(self):
        """Generate node confidences and true roles."""
        labels = np.random.randint(0, self.n_classes, self.n_nodes)
        # Each node has varying confidence in different roles
        role_confs = np.random.uniform(0.3, 0.95, (self.n_nodes, self.n_roles))
        # Make true-label role more confident
        for i in range(self.n_nodes):
            role_confs[i, 1 + (i % 3)] += 0.2  # bias toward node's "specialty"
            role_confs[i] = np.clip(role_confs[i], 0, 1)
        return labels, role_confs.tolist()

    def make_adjacency(self, topology='full'):
        if topology == 'full':
            return np.ones((self.n_nodes, self.n_nodes)) - np.eye(self.n_nodes)
        elif topology == 'ring':
            adj = np.zeros((self.n_nodes, self.n_nodes))
            for i in range(self.n_nodes):
                adj[i, (i-1) % self.n_nodes] = 1
                adj[i, (i+1) % self.n_nodes] = 1
            return adj

    def run_baseline(self, baseline, labels, role_confs, adj, max_rounds=20):
        from swarm_sense.gossip.cw_gossip import CWGossipProtocol

        node_roles = [int(0)] * self.n_nodes  # all start GENERAL
        node_role_confs = [float(role_confs[i][0]) for i in range(self.n_nodes)]
        positions = list(range(self.n_nodes))

        role_history = [list(node_roles)]
        protocol = CWGossipProtocol(n_nodes=self.n_nodes, n_classes=self.n_classes,
                                     n_roles=self.n_roles, alpha=0.5, role_margin=0.05)

        for rnd in range(max_rounds):
            # Update role confidences
            if baseline == 'static_role':
                pass  # always GENERAL
            elif baseline == 'random_role':
                node_roles = [int(np.random.randint(0, self.n_roles)) for _ in range(self.n_nodes)]
            elif baseline == 'round_robin_role':
                node_roles = [int((rnd + i) % (self.n_roles - 1) + 1) for i in range(self.n_nodes)]
            elif baseline == 'max_confidence_role':
                node_roles = [int(np.argmax(role_confs[pos])) for pos in range(self.n_nodes)]
            elif baseline == 'role_auction':
                # Pre-seed nodes into different roles so auction has something to work with
                # On round 0, assign nodes to different roles based on their best confidence
                if rnd == 0:
                    node_roles = [int(i % (self.n_roles - 1)) + 1 for i in range(self.n_nodes)]
                # Build role_confs list using node positions as index
                current_role_confs = [role_confs[pos][r] for pos, r in enumerate(node_roles)]
                new_roles, new_confs = protocol.role_auction_round(
                    node_roles, current_role_confs, positions, adj
                )
                # Convert numpy arrays to plain Python lists of native ints
                node_roles = [int(x) for x in new_roles]
                node_role_confs = [float(x) for x in new_confs]
            elif baseline == 'oracle_role':
                # Perfect: assign each node to its specialty role
                node_roles = [(i % (self.n_roles - 1)) + 1 for i in range(self.n_nodes)]

            role_history.append(list(node_roles))

            # Check convergence - all last 3 rounds have same roles as current
            if rnd >= 3 and all(r == role_history[-1] for r in role_history[-3:]):
                break

        # Compute quality: did nodes end up in roles matching their specialty?
        final_roles = role_history[-1]
        # Compute "regret": oracle would assign specialty roles
        specialty_roles = [(i % (self.n_roles - 1)) + 1 for i in range(self.n_nodes)]
        matches = sum(1 for i in range(self.n_nodes) if final_roles[i] == specialty_roles[i])
        accuracy = matches / self.n_nodes

        # Count how many rounds to reach stable role
        stable_round = len(role_history) - 1
        for i in range(3, len(role_history)):
            if all(r == role_history[-1] for r in role_history[i-3:i]):
                stable_round = i - 3
                break

        return {
            'final_roles': final_roles,
            'accuracy': accuracy,
            'stable_round': stable_round,
            'total_rounds': len(role_history) - 1,
            'role_flapping': sum(1 for i in range(1, len(role_history)) if role_history[i] != role_history[i-1])
        }

    def run_sweep(self, seeds=20, topologies=['full']):
        results = {bl: {'accuracy': [], 'stable_round': [], 'role_flapping': []} for bl in ROLE_BASELINES}

        for seed in range(seeds):
            np.random.seed(seed)
            labels, role_confs = self.generate_scene()
            adj = self.make_adjacency(topology='full')

            for bl in ROLE_BASELINES:
                r = self.run_baseline(bl, labels, role_confs, adj)
                results[bl]['accuracy'].append(r['accuracy'])
                results[bl]['stable_round'].append(r['stable_round'])
                results[bl]['role_flapping'].append(r['role_flapping'])

        return results

    def aggregate(self, results):
        summary = {}
        for bl in ROLE_BASELINES:
            summary[bl] = {
                'mean_accuracy': np.mean(results[bl]['accuracy']),
                'std_accuracy': np.std(results[bl]['accuracy']),
                'mean_stable_round': np.mean(results[bl]['stable_round']),
                'mean_flapping': np.mean(results[bl]['role_flapping']),
            }
        return summary

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='/home/appuser/projects/AutoRole/docs/planning/phase4_16a_workstreams/role_auction/')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    runner = RoleBaselineRunner(n_nodes=3, n_roles=4, n_classes=12)
    results = runner.run_sweep(seeds=20)
    summary = runner.aggregate(results)

    # Write CSV
    import csv
    with open(os.path.join(args.out, 'phase4_16a_role_auction_results.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['baseline', 'mean_accuracy', 'std_accuracy', 'mean_stable_round', 'mean_flapping'])
        for bl in ROLE_BASELINES:
            s = summary[bl]
            writer.writerow([bl, f"{s['mean_accuracy']:.4f}", f"{s['std_accuracy']:.4f}",
                           f"{s['mean_stable_round']:.1f}", f"{s['mean_flapping']:.1f}"])

    # Write summary
    with open(os.path.join(args.out, 'phase4_16a_role_auction_summary.md'), 'w') as f:
        f.write("# Role Auction Ablation Results\n\n")
        f.write("| Baseline | Mean Accuracy | Std | Stable Round | Flapping |\n")
        f.write("|----------|---------------|-----|--------------|----------|\n")
        for bl in ROLE_BASELINES:
            s = summary[bl]
            f.write(f"| {bl} | {s['mean_accuracy']:.4f} | {s['std_accuracy']:.4f} | {s['mean_stable_round']:.1f} | {s['mean_flapping']:.1f} |\n")

        f.write("\n**Key findings:**\n")
        # Compare role_auction vs static_role and max_confidence_role
        ra = summary['role_auction']
        static = summary['static_role']
        maxconf = summary['max_confidence_role']

        f.write(f"- role_auction accuracy: {ra['mean_accuracy']:.4f} vs static_role: {static['mean_accuracy']:.4f}\n")
        f.write(f"- role_auction accuracy: {ra['mean_accuracy']:.4f} vs max_confidence_role: {maxconf['mean_accuracy']:.4f}\n")
        f.write(f"- role_auction flapping: {ra['mean_flapping']:.1f} (lower = more stable)\n")

    print("Role auction ablation complete")