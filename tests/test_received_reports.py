"""Sourcefree synchronous information cuts, not a transport benchmark."""
import numpy as np
import pytest

from autorole.graph.topology import radius_topology
from autorole.sim.causal_mesh import CausalMeshSimulator
from autorole.sim.received_reports import visible_report_keys, report_receive_mask


def test_countmatched_origins_preserve_volume_own_reports_order_and_prefix():
    from autorole.sim.received_reports import count_matched_receive_mask
    mesh = CausalMeshSimulator(node_count=5, topology='line')
    actions = np.tile(np.array([[0, 2, 4], [1, 2, 3], [0, 1, 4]]), (4, 1))
    for observer in range(5):
        reference = report_receive_mask(mesh, actions, observer=observer, horizon=1)
        control = count_matched_receive_mask(mesh, actions, observer=observer, horizon=1, seed=617)
        np.testing.assert_array_equal(reference.sum(1), control.sum(1))
        assert np.all(control[actions == observer])
        np.testing.assert_array_equal(control[:5], count_matched_receive_mask(
            mesh, actions[:5], observer=observer, horizon=1, seed=617))
        reversed_order = count_matched_receive_mask(mesh, actions[:, ::-1], observer=observer, horizon=1, seed=617)
        np.testing.assert_array_equal(control, reversed_order[:, ::-1])
        for horizon in (0, 'global'):
            np.testing.assert_array_equal(count_matched_receive_mask(mesh, actions, observer=observer,
                horizon=horizon, seed=617), report_receive_mask(mesh, actions, observer=observer, horizon=horizon))
    with pytest.raises(ValueError, match='seed'):
        count_matched_receive_mask(mesh, actions, observer=0, horizon=1, seed=True)


def test_line_horizons_and_global_oracle():
    mesh = CausalMeshSimulator(node_count=5, topology='line')
    keys = [(1, i) for i in range(5)]
    for h in (0, 1, 2):
        assert visible_report_keys(mesh, keys, observer=0, step=1, horizon=h) == tuple(keys[:h + 1])
    assert visible_report_keys(mesh, keys, observer=0, step=1, horizon='global') == tuple(keys)


def test_cycle_duplicate_routes_do_not_duplicate_observations():
    mesh = CausalMeshSimulator(node_count=4, topology='ring')
    keys = [(7, 2), (7, 1), (7, 2), (7, 1)]
    assert visible_report_keys(mesh, keys, observer=0, step=7, horizon=2) == ((7, 1), (7, 2))
    assert mesh.routes == ()  # ideal information cut must not pretend to transmit


def test_disconnected_graph_does_not_become_connected_at_max_hops():
    topology = radius_topology(np.array([[0., 0.], [1., 0.], [10., 0.]]), 1.1, 2)
    with pytest.raises(ValueError, match='connected'):
        CausalMeshSimulator(node_count=3, topology=None, exact_topology=topology)
    mesh = CausalMeshSimulator(node_count=3, topology=None, exact_topology=topology, allow_disconnected=True)
    keys = [(1, 0), (1, 2)]
    assert visible_report_keys(mesh, keys, observer=0, step=1, horizon=3) == ((1, 0),)
    assert visible_report_keys(mesh, keys, observer=0, step=1, horizon='global') == tuple(keys)


def test_two_isolated_nodes_never_match_unreachable_sentinel_at_three_hops():
    topology = radius_topology(np.array([[0., 0.], [10., 0.]]), 1., 1)
    mesh = CausalMeshSimulator(node_count=2, topology=None, exact_topology=topology, allow_disconnected=True)
    assert mesh.nodes_within_hops(0, 3) == (0,)
    assert mesh.route_payload(0, 1, payload_bytes=4, horizon=3).status == 'unreachable'


@pytest.mark.parametrize('keys', [[(0, 1)], [(2, 1)], [(1, -1)], [(1, 4)], [(1, True)]])
def test_stale_future_and_invalid_identity_rejected(keys):
    mesh = CausalMeshSimulator(node_count=4)
    with pytest.raises(ValueError):
        visible_report_keys(mesh, keys, observer=0, step=1, horizon=2)


def test_action_mask_cannot_grant_unselected_observations():
    mesh = CausalMeshSimulator(node_count=4, topology='line')
    actions = np.array([[0, 3], [1, 2], [2, 3]])
    mask = report_receive_mask(mesh, actions, observer=0, horizon=1)
    np.testing.assert_array_equal(mask, [[True, False], [True, False], [False, False]])
    np.testing.assert_array_equal(report_receive_mask(mesh, actions, observer=0, horizon='global'), True)
    with pytest.raises(ValueError):
        report_receive_mask(mesh, np.array([[0, 0]]), observer=0, horizon=1)


def test_global_filter_limit_and_hidden_remote_values():
    from autorole.data.indoor_spatial_temporal_state import replay_temporal_state
    mesh = CausalMeshSimulator(node_count=4, topology='line')
    values = np.arange(16, dtype=float).reshape(4, 4) / 10
    actions = np.array([[0, 3], [1, 2], [2, 3]])
    args = (actions, [0.3, -0.1], np.eye(4) * .1, np.eye(12), np.ones(4) * .2)
    dense = replay_temporal_state(values, *args)
    full = replay_temporal_state(values, *args, receive_mask=report_receive_mask(mesh, actions, observer=0, horizon='global'))
    for field in ('base', 'final_state', 'final_covariance', 'report_mask'):
        np.testing.assert_array_equal(full[field], dense[field])
    mask = report_receive_mask(mesh, actions, observer=0, horizon=1)
    hidden = values.copy()
    for t, row in enumerate(actions):
        hidden[t + 1, row[~mask[t]]] = np.nan
    local = replay_temporal_state(hidden, *args, receive_mask=mask)
    reference = replay_temporal_state(values, *args, receive_mask=mask)
    np.testing.assert_array_equal(local['base'], reference['base'])
    assert not local['report_mask'][-1].any()
