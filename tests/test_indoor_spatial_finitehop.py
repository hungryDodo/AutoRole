import numpy as np
import pytest

from autorole.data.indoor_spatial_finitehop import (
    geometry_connected_radius,
    replay_finitehop_teacher,
)
from autorole.data.indoor_spatial_temporal_state import replay_temporal_state
from autorole.sim.causal_mesh import CausalMeshSimulator


def _inputs():
    values = np.arange(12, dtype=float).reshape(4, 3) / 10
    actions = np.array([[0, 2], [1, 2], [0, 1]])
    return values, actions, np.array([.3, -.1]), np.eye(3) * .2, np.eye(9), np.ones(3) * .3


def test_global_assembles_the_existing_central_oracle_and_counts_actual_filters():
    values, actions, coefficients, process, initial, measurement = _inputs()
    result = replay_finitehop_teacher(
        values, actions, coefficients, process, initial, measurement,
        mesh=CausalMeshSimulator(node_count=3, topology="line"), horizon="global",
    )
    central = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    np.testing.assert_array_equal(result["base"], central["base"])
    np.testing.assert_array_equal(result["received_counts"], 2)
    assert result["work"]["shared_model_count"] == result["work"]["shared_bootstrap_count"] == 1
    assert result["work"]["observer_filter_count"] == 3
    assert result["work"]["actual_selected_innovation_solves"] == 9
    assert result["claims"] == {
        "shared_global_bootstrap_and_model": True, "ideal_synchronous_information_cut": True,
        "transport_cost_measured": False, "deployment_algorithm": False,
    }


def test_horizon_zero_reads_only_selected_own_reports_and_tolerates_hidden_values():
    values, actions, coefficients, process, initial, measurement = _inputs()
    hidden = values.copy()
    for step, row in enumerate(actions):
        hidden[step + 1, [node for node in range(3) if node not in row]] = np.nan
    result = replay_finitehop_teacher(
        hidden, actions, coefficients, process, initial, measurement,
        mesh=CausalMeshSimulator(node_count=3, topology="line"), horizon=0,
    )
    expected = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]])
    np.testing.assert_array_equal(result["received_counts"], expected)
    for step, row in enumerate(actions):
        for node in row:
            assert result["base"][step, node] == values[step + 1, node]
    assert result["work"]["actual_selected_innovation_solves"] == int(expected.sum())


def test_line_horizon_one_and_isolated_mesh_have_exact_local_counts():
    values, actions, coefficients, process, initial, measurement = _inputs()
    result = replay_finitehop_teacher(
        values, actions, coefficients, process, initial, measurement,
        mesh=CausalMeshSimulator(node_count=3, topology="line"), horizon=1,
    )
    np.testing.assert_array_equal(result["received_counts"], [[1, 2, 1], [1, 2, 2], [2, 2, 1]])
    # An explicit radius cut supplies a fully isolated exact topology.
    from autorole.graph.topology import radius_topology
    isolated = CausalMeshSimulator(node_count=3, topology=None,
        exact_topology=radius_topology(np.array([[0., 0.], [10., 0.], [20., 0.]]), .1, 2),
        allow_disconnected=True)
    local = replay_finitehop_teacher(values, actions, coefficients, process, initial, measurement,
        mesh=isolated, horizon=1)
    np.testing.assert_array_equal(local["received_counts"], [[1, 0, 1], [0, 1, 1], [1, 1, 0]])


def test_geometry_connected_radius_is_minimal_coordinate_only_graph():
    mesh, metadata = geometry_connected_radius(np.array([[0., 0.], [1., 0.], [3., 0.]]))
    assert metadata["radius"] == pytest.approx(2.)
    assert metadata["edge_count"] == 2
    assert metadata["physical_positions"] == [[0., 0.], [1., 0.], [3., 0.]]
    assert metadata["topology"] == "minimum_connected_radius_from_coordinates"
    assert metadata["topology_explicit"] is True
    assert metadata["simulated_radio"] is True and metadata["ble"] is False
    assert mesh.nodes_within_hops(0, 2) == (0, 1, 2)
    with pytest.raises(ValueError, match="positions"):
        geometry_connected_radius(np.array([[0., np.nan], [1., 0.]]))
