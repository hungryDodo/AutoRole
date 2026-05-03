"""
Role auction simulation: 3 nodes start as GENERAL,
compete for specialized roles based on position-matched confidence.
"""
import numpy as np
import sys
import os
import json

sys.path.insert(0, '/home/appuser/projects/AutoRole')
from swarm_sense.gossip.cw_gossip import CWGossipProtocol

def simulate_role_auction(n_nodes=3, max_rounds=50, verbose=True):
    """
    Simulate role auction among n_nodes.
    All start as ROLE_GENERAL (0).
    Run role_auction_round until convergence or max_rounds.

    Returns: {
        'role_convergence_round': int,
        'final_roles': List[int],
        'role_history': List[List[int]],
        'auction_rounds': int  # how many auction rounds ran
    }
    """
    protocol = CWGossipProtocol(n_nodes=n_nodes, n_classes=12, n_roles=7,
                                alpha=0.5, role_margin=0.05)

    # All start as GENERAL
    node_roles = [0] * n_nodes
    node_role_confs = [0.5] * n_nodes  # initial confidence
    node_positions = list(range(n_nodes))  # 0=wrist, 1=chest, 2=ankle

    # Simulate increasing confidence as they "learn" their position
    adj = np.ones((n_nodes, n_nodes)) - np.eye(n_nodes)  # fully connected

    role_history = [list(node_roles)]

    for rnd in range(max_rounds):
        # Simulate each node getting better at its position over time
        # Node i becomes more confident in role (i+1) as rounds progress
        for i in range(n_nodes):
            target_role = (i % (n_nodes - 1)) + 1  # 1,2,3 for n_nodes=3
            # Confidence grows with rounds, with some noise
            base_conf = 0.4 + 0.01 * rnd + np.random.uniform(0, 0.1)
            node_role_confs[i] = min(0.95, base_conf)

        # Run role auction round
        new_roles, new_confs = protocol.role_auction_round(
            node_roles, node_role_confs, node_positions, adj
        )

        node_roles = new_roles
        node_role_confs = new_confs
        role_history.append(list(node_roles))

        # Check convergence: all roles stable for 3 consecutive rounds
        if rnd >= 5:
            last3 = role_history[-3:]
            if all(r == last3[0] for r in last3):
                if verbose:
                    print(f"Role convergence at round {rnd}")
                break

    return {
        'role_convergence_round': len(role_history) - 1,
        'final_roles': node_roles,
        'role_history': role_history,
        'auction_rounds': len(role_history) - 1
    }

def test_position_mismatch():
    """
    Test what happens when two nodes are in the same position.
    They should compete fairly and the more confident one wins.
    """
    protocol = CWGossipProtocol(n_nodes=3, n_classes=12, n_roles=7,
                                alpha=0.5, role_margin=0.05)

    adj = np.ones((3, 3)) - np.eye(3)

    # Node 0 and 1 both claim wrist position (same)
    positions = [0, 0, 1]  # two wrist, one chest

    scenarios = []

    # Scenario 1: Node 0 clearly more confident
    node_confs = [0.9, 0.5, 0.7]
    roles = [1, 1, 2]  # both claim wrist initially
    new_roles, _ = protocol.role_auction_round(roles, node_confs, positions, adj)
    scenarios.append({
        'name': 'node0_dominant',
        'initial_confs': node_confs,
        'initial_roles': roles,
        'result_roles': new_roles
    })

    # Scenario 2: Very close confidence
    node_confs = [0.7, 0.68, 0.6]
    roles = [1, 1, 2]
    new_roles, _ = protocol.role_auction_round(roles, node_confs, positions, adj)
    scenarios.append({
        'name': 'close_competition',
        'initial_confs': node_confs,
        'initial_roles': roles,
        'result_roles': new_roles
    })

    return scenarios

def compute_cluster_f1_improvement():
    """
    Compute: does role differentiation improve cluster F1 vs all GENERAL?
    """
    protocol = CWGossipProtocol(n_nodes=3, n_classes=12, n_roles=7,
                                alpha=0.5, role_margin=0.05)

    np.random.seed(42)
    adj = np.ones((3, 3)) - np.eye(3)

    # All GENERAL: each node uses general head
    all_general_probs = np.random.dirichlet(np.ones(12), 3)
    labels = np.random.randint(0, 12, 3)

    # With role differentiation: nodes use specialized heads
    # Simulate specialized heads getting +10% accuracy boost
    role_probs = []
    for i in range(3):
        base = np.random.dirichlet(np.ones(12))
        true_label = labels[i]
        base[true_label] += 0.15  # boost true class
        base /= base.sum()
        role_probs.append(base)

    # Run gossip with both setups
    result_all_general = protocol.run_simulation(
        all_general_probs.tolist(), labels.tolist(), adj, [0,1,2],
        max_rounds=20, epsilon=0.01
    )

    result_role_diff = protocol.run_simulation(
        role_probs, labels.tolist(), adj, [0,1,2],
        max_rounds=20, epsilon=0.01
    )

    return {
        'all_general_f1': result_all_general['collective_f1_final'],
        'role_differentiated_f1': result_role_diff['collective_f1_final'],
        'improvement': result_role_diff['collective_f1_final'] - result_all_general['collective_f1_final']
    }

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--confidence-source',
                        default='/home/appuser/projects/AutoRole/docs/planning/phase4_15_backbone_head_results/')
    parser.add_argument('--out',
                        default='/home/appuser/projects/AutoRole/docs/planning/phase4_15_role_auction_results/')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # Basic auction simulation
    results = {'scenarios': []}

    for n_runs in range(10):
        np.random.seed(n_runs)
        r = simulate_role_auction(n_nodes=3, max_rounds=50, verbose=False)
        results['scenarios'].append(r)

    avg_convergence = np.mean([s['role_convergence_round'] for s in results['scenarios']])

    # Position mismatch scenarios
    mismatch_results = test_position_mismatch()
    results['mismatch_scenarios'] = mismatch_results

    # F1 improvement
    f1_improvement = compute_cluster_f1_improvement()
    results['f1_improvement'] = f1_improvement

    with open(os.path.join(args.out, 'auction_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Avg role convergence: {avg_convergence:.1f} rounds")
    print(f"F1 improvement from role differentiation: {f1_improvement['improvement']:.4f}")
    print(f"  All GENERAL F1: {f1_improvement['all_general_f1']:.4f}")
    print(f"  Role differentiated F1: {f1_improvement['role_differentiated_f1']:.4f}")

    print("\nMismatch scenarios:")
    for s in mismatch_results:
        print(f"  {s['name']}: {s['initial_roles']} -> {s['result_roles']}")