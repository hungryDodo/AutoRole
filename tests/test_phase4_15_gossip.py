"""Phase 4.15 gossip tests."""
import numpy as np
import sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_mixing_matrix_row_stochastic():
    from swarm_sense.gossip.cw_gossip import CWGossipProtocol
    protocol = CWGossipProtocol(n_nodes=3, n_classes=4)
    confs = [0.9, 0.8, 0.7]
    adj = np.array([[0,1,1],[1,0,1],[1,1,0]], dtype=float)
    W = protocol.compute_mixing_matrix(confs, adj)
    assert np.allclose(W.sum(axis=1), 1.0), "Mixing matrix rows must sum to 1"
    print("mixing_matrix_row_stochastic: PASS")

def test_spectral_gap_positive():
    from swarm_sense.gossip.convergence_analysis import compute_spectral_gap
    adj = np.array([[0,1,1],[1,0,1],[1,1,0]], dtype=float)
    W = np.eye(3) * 0.5
    for i in range(3):
        for j in range(3):
            if i != j:
                W[i,j] = 0.25
    rho = compute_spectral_gap(W)
    assert rho > 0, f"Spectral gap must be positive, got {rho}"
    print(f"spectral_gap: {rho:.4f} PASS")

def test_gossip_round_prob_sum():
    from swarm_sense.gossip.cw_gossip import CWGossipProtocol
    protocol = CWGossipProtocol(n_nodes=3, n_classes=4)
    probs = [[0.7,0.1,0.1,0.1],[0.6,0.2,0.1,0.1],[0.5,0.2,0.2,0.1]]
    confs = [0.7, 0.6, 0.5]
    adj = np.array([[0,1,1],[1,0,1],[1,1,0]], dtype=float)
    new_probs, new_confs = protocol.gossip_round(probs, confs, adj)
    for i, p in enumerate(new_probs):
        assert abs(sum(p) - 1.0) < 1e-6, f"Node {i} probs sum to {sum(p)}"
    print("gossip_round_prob_sum: PASS")

def test_full_convergence():
    from swarm_sense.gossip.cw_gossip import CWGossipProtocol
    protocol = CWGossipProtocol(n_nodes=3, n_classes=4)
    # Full connected, no packet loss - should converge fast
    initial = [[0.8,0.1,0.05,0.05],[0.7,0.15,0.1,0.05],[0.6,0.2,0.1,0.1]]
    labels = [0, 0, 0]
    adj = np.array([[0,1,1],[1,0,1],[1,1,0]], dtype=float)
    positions = [0, 1, 2]
    result = protocol.run_simulation(initial, labels, adj, positions, max_rounds=10, epsilon=0.01)
    assert result['convergence_round'] <= 10, f"Did not converge in 10 rounds: {result['convergence_round']}"
    print(f"full_convergence: {result['convergence_round']} rounds PASS")

def test_quantization_error_bound():
    from swarm_sense.gossip.convergence_analysis import quantization_error_bound
    eps = quantization_error_bound(bits=16, spectral_gap=0.1)
    assert eps < 0.001, f"Quantization error too large: {eps}"
    print(f"quantization_error_bound: {eps:.6f} PASS")

if __name__ == "__main__":
    test_mixing_matrix_row_stochastic()
    test_spectral_gap_positive()
    test_gossip_round_prob_sum()
    test_full_convergence()
    test_quantization_error_bound()
    print("All gossip tests passed")