"""Phase 4.16a gossip ablation tests."""
import sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_cw_gossip_beats_equal_n5():
    from swarm_sense.gossip.gossip_ablation_runner import GossipBaselineRunner
    runner = GossipBaselineRunner(n_classes=12, seed=42)
    adj = runner.make_adjacency(5, topology='full')
    initial_probs, labels = runner.generate_scene(5)

    r_cw = runner.run_baseline('CW-Gossip', initial_probs, labels, adj, packet_loss=0.2)
    r_equal = runner.run_baseline('equal_weight_gossip', initial_probs, labels, adj, packet_loss=0.2)

    assert r_cw['f1'] >= r_equal['f1'], f"CW should beat equal at N=5: {r_cw['f1']} vs {r_equal['f1']}"
    print(f"N=5, p=0.2: CW-Gossip={r_cw['f1']:.4f} >= Equal={r_equal['f1']:.4f}")

def test_cw_gossip_beats_equal_n10():
    from swarm_sense.gossip.gossip_ablation_runner import GossipBaselineRunner
    runner = GossipBaselineRunner(n_classes=12, seed=42)
    adj = runner.make_adjacency(10, topology='random_geometric', seed=42)
    initial_probs, labels = runner.generate_scene(10)

    r_cw = runner.run_baseline('CW-Gossip', initial_probs, labels, adj, packet_loss=0.2)
    r_equal = runner.run_baseline('equal_weight_gossip', initial_probs, labels, adj, packet_loss=0.2)

    assert r_cw['f1'] >= r_equal['f1'], f"CW should beat equal at N=10: {r_cw['f1']} vs {r_equal['f1']}"
    print(f"N=10, p=0.2: CW-Gossip={r_cw['f1']:.4f} >= Equal={r_equal['f1']:.4f}")

if __name__ == "__main__":
    test_cw_gossip_beats_equal_n5()
    test_cw_gossip_beats_equal_n10()
    print("N=5 and N=10 CW-Gossip tests passed")