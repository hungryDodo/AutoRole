"""Role auction baseline tests."""
import sys
sys.path.insert(0, '/home/appuser/projects/AutoRole')

def test_role_auction_beats_static():
    from swarm_sense.roles.role_ablation_runner import RoleBaselineRunner, ROLE_BASELINES
    runner = RoleBaselineRunner(n_nodes=3, n_roles=4, n_classes=12, seed=42)
    labels, role_confs = runner.generate_scene()
    adj = runner.make_adjacency('full')

    r_auction = runner.run_baseline('role_auction', labels, role_confs, adj)
    r_static = runner.run_baseline('static_role', labels, role_confs, adj)

    # role_auction should at least match or beat static (oracle does better than both)
    assert r_auction['accuracy'] >= r_static['accuracy'], \
        f"role_auction {r_auction['accuracy']:.4f} should beat static {r_static['accuracy']:.4f}"
    print(f"role_auction={r_auction['accuracy']:.4f} >= static={r_static['accuracy']:.4f}")

def test_oracle_upper_bound():
    from swarm_sense.roles.role_ablation_runner import RoleBaselineRunner
    runner = RoleBaselineRunner(n_nodes=3, n_roles=4, n_classes=12, seed=42)
    labels, role_confs = runner.generate_scene()
    adj = runner.make_adjacency('full')

    r_oracle = runner.run_baseline('oracle_role', labels, role_confs, adj)
    r_auction = runner.run_baseline('role_auction', labels, role_confs, adj)
    r_static = runner.run_baseline('static_role', labels, role_confs, adj)

    # Oracle should be upper bound
    assert r_oracle['accuracy'] >= r_auction['accuracy'], "oracle should be >= auction"
    assert r_oracle['accuracy'] >= r_static['accuracy'], "oracle should be >= static"
    # Auction should be between static and oracle
    assert r_static['accuracy'] <= r_auction['accuracy'] <= r_oracle['accuracy'], \
        f"static({r_static['accuracy']:.4f}) <= auction({r_auction['accuracy']:.4f}) <= oracle({r_oracle['accuracy']:.4f})"
    print(f"oracle={r_oracle['accuracy']:.4f} >= auction={r_auction['accuracy']:.4f} >= static={r_static['accuracy']:.4f}")

if __name__ == "__main__":
    test_role_auction_beats_static()
    test_oracle_upper_bound()
    print("Role auction baseline tests passed")