"""Phase 4.15b gossip ablation tests."""
import sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_all_baselines_run():
    from swarm_sense.gossip.gossip_ablation_runner import GossipBaselineRunner
    runner = GossipBaselineRunner(n_classes=12, seed=42)
    adj = runner.make_adjacency(3)
    initial_probs, labels = runner.generate_scene(3)
    for bl in runner.GOSSIP_BASELINES:
        r = runner.run_baseline(bl, initial_probs, labels, adj, packet_loss=0.0)
        assert 'f1' in r, f"Baseline {bl} missing f1"
    print("All baselines run OK")

def test_cw_gossip_beats_equal_at_loss():
    from swarm_sense.gossip.gossip_ablation_runner import GossipBaselineRunner
    runner = GossipBaselineRunner(n_classes=12, seed=42)
    adj = runner.make_adjacency(3)
    initial_probs, labels = runner.generate_scene(3)

    r_cw = runner.run_baseline('CW-Gossip', initial_probs, labels, adj, packet_loss=0.2)
    r_equal = runner.run_baseline('equal_weight_gossip', initial_probs, labels, adj, packet_loss=0.2)

    assert r_cw['f1'] >= r_equal['f1'], f"CW should beat equal: {r_cw['f1']} vs {r_equal['f1']}"
    print(f"CW-Gossip={r_cw['f1']:.4f} >= Equal={r_equal['f1']:.4f} at 20% loss")

if __name__ == "__main__":
    test_all_baselines_run()
    test_cw_gossip_beats_equal_at_loss()
    print("All ablation tests passed")