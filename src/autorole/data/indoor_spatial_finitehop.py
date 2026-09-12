"""Exact, deliberately dense per-observer finite-hop temporal teachers."""
from __future__ import annotations

import numpy as np

from autorole.data.indoor_spatial_temporal_state import replay_temporal_state
from autorole.graph.topology import radius_topology
from autorole.sim.causal_mesh import CausalMeshSimulator
from autorole.sim.received_reports import report_receive_mask, count_matched_receive_mask


def geometry_connected_radius(positions: np.ndarray) -> tuple[CausalMeshSimulator, dict]:
    """Make the smallest connected radius graph implied by finite coordinates.

    This is geometry-derived topology only.  It neither observes outcomes nor
    claims a measured radio or BLE transport.
    """
    if np.iscomplexobj(positions):
        raise ValueError('positions must be real')
    coordinates = np.asarray(positions, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[0] < 2 or coordinates.shape[1] < 1:
        raise ValueError("positions must be a [node, coordinate] array with at least two nodes")
    if not np.isfinite(coordinates).all():
        raise ValueError("positions must be finite")
    nodes = coordinates.shape[0]
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=-1)
    reached = np.zeros(nodes, dtype=bool)
    reached[0] = True
    radius = 0.0
    for _ in range(nodes - 1):
        candidates = np.where(reached[:, None] & ~reached[None, :], distances, np.inf)
        flat = int(np.argmin(candidates))
        left, right = divmod(flat, nodes)
        radius = max(radius, float(distances[left, right]))
        reached[right] = True
    topology = radius_topology(coordinates, radius, max_neighbors=nodes - 1)
    mesh = CausalMeshSimulator(node_count=nodes, topology=None, exact_topology=topology)
    edge_count = int(np.count_nonzero(topology.neighbors >= 0) // 2)
    return mesh, {
        "radius": radius,
        "edge_count": edge_count,
        "undirected_edges": [[i, int(j)] for i, row in enumerate(topology.neighbors) for j in row if j > i],
        "physical_positions": coordinates.tolist(),
        "topology": "minimum_connected_radius_from_coordinates",
        "topology_explicit": True,
        "simulated_radio": True,
        "ble": False,
        "transport_cost_measured": False,
    }


def replay_finitehop_teacher(
    values: np.ndarray,
    actions: np.ndarray,
    coefficients: np.ndarray,
    process_covariance: np.ndarray,
    initial_covariance: np.ndarray,
    measurement_variance: np.ndarray,
    *,
    mesh: CausalMeshSimulator,
    horizon: int | str,
    origin_control_seed: int | None = None,
) -> dict:
    """Replay one full dense filter per observer and retain only its own level.

    ``global`` is the centralized exact oracle: every observer still executes a
    separate filter so its work remains explicit rather than optimized away.
    """
    if np.iscomplexobj(values):
        raise ValueError('values must be real')
    source = np.asarray(values, dtype=np.float64)
    if source.ndim != 2 or source.shape[0] < 2 or source.shape[1] != mesh.node_count:
        raise ValueError("values must be [time, mesh.node_count] with at least two rows")
    steps, nodes = source.shape[0] - 1, mesh.node_count
    if horizon != "global" and (type(horizon) is not int or horizon not in (0, 1, 2, 3)):
        raise ValueError("horizon must be 0, 1, 2, 3, or 'global'")
    base = np.empty((steps, nodes), dtype=np.float64)
    received_counts = np.empty((steps, nodes), dtype=np.intp)
    report_masks = np.zeros((steps, nodes, nodes), dtype=bool)
    filters = []
    for observer in range(nodes):
        receive_mask = (report_receive_mask(mesh, actions, observer=observer, horizon=horizon)
            if origin_control_seed is None else count_matched_receive_mask(
                mesh, actions, observer=observer, horizon=horizon, seed=origin_control_seed))
        result = replay_temporal_state(
            source, actions, coefficients, process_covariance, initial_covariance,
            measurement_variance, receive_mask=receive_mask,
        )
        base[:, observer] = result["base"][:, observer]
        received_counts[:, observer] = receive_mask.sum(axis=1, dtype=np.intp)
        report_masks[:, observer] = result["report_mask"]
        filters.append(result)
    state_dimension = 3 * nodes
    solve_count = sum(int(result["work"]["selected_innovation_solves"]) for result in filters)
    return {
        "base": base,
        "received_counts": received_counts,
        "report_masks": report_masks,
        "work": {
            "shared_model_count": 1,
            "shared_bootstrap_count": 1,
            "observer_filter_count": nodes,
            "per_observer_dense_state_scalars": state_dimension,
            "per_observer_dense_covariance_scalars": state_dimension ** 2,
            "all_observer_dense_state_scalars": nodes * state_dimension,
            "all_observer_dense_covariance_scalars": nodes * state_dimension ** 2,
            "actual_selected_innovation_solves": solve_count,
        },
        "claims": {
            "shared_global_bootstrap_and_model": True,
            "ideal_synchronous_information_cut": True,
            "transport_cost_measured": False,
            "deployment_algorithm": False,
        },
    }


def replay_finitehop_bank(values, actions, banks, *, mesh, horizon):
    """Same received subset for the existing bank, retaining its native units.

    Global bootstrap is explicit. Undelivered values are finite placeholders for
    the legacy feature API, never observations; zero-receipt steps predict only.
    """
    from autorole.data.indoor_spatial_shared_residual import received_features
    if np.iscomplexobj(values):
        raise ValueError('values must be real')
    source = np.asarray(values, dtype=float)
    if source.ndim != 3 or source.shape[0] < 3 or source.shape[1] != mesh.node_count:
        raise ValueError('bank values must be [time, mesh.node_count, channel]')
    selected = np.asarray(actions)
    if selected.shape[0] != len(source) - 1:
        raise ValueError('actions and source time differ')
    base = np.empty_like(source[1:])
    counts = np.zeros((len(source) - 1, mesh.node_count), dtype=int)
    for observer in range(mesh.node_count):
        visible = report_receive_mask(mesh, selected, observer=observer, horizon=horizon)
        delivered = np.zeros(source.shape[:2], dtype=bool)
        delivered[0] = True
        for t, row in enumerate(selected):
            delivered[t + 1, row[visible[t]]] = True
        result = received_features(np.where(delivered[:, :, None], source, 0.), banks,
            delivered, reporter_copy='output_only', allow_empty_reports=True)
        base[:, observer] = result['base'][:, observer]
        counts[:, observer] = visible.sum(axis=1)
    return {'base': base, 'received_counts': counts,
            'work': {'observer_filter_banks': mesh.node_count, 'experts_per_channel': len(banks[0]),
                     'channels': len(banks), 'transport_cost_measured': False,
                     'shared_global_bootstrap_and_model': True}}


__all__ = ("geometry_connected_radius", "replay_finitehop_teacher", "replay_finitehop_bank")
