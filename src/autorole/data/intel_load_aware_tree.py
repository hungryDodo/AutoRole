"""Validation-rate-aware collection trees over public Intel aggregate PRR.

This is a deterministic bounded-beam engineering optimizer, not a globally exact
solver and not a native link-trace model.  It consumes no task audit outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Mapping

from autorole.data.intel_directed_link import (
    AGGREGATE_IID_SENSITIVITY,
    PUBLIC_AGGREGATE_SCOPE,
    DirectedDataTree,
    SelectedPrrMatrix,
    build_directed_data_tree,
    tree_from_parents,
)


OBJECTIVE_ORDER = (
    "maximum_expected_node_tx_bytes",
    "total_expected_tx_bytes",
    "total_bidirectional_etx",
    "canonical_parent_vector",
)


def _node_id(value: object) -> str:
    if isinstance(value, bool):
        raise ValueError("node IDs must be integers or non-empty strings")
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("node IDs must be integers or non-empty strings")


@dataclass(frozen=True)
class ExpectedNodeTxLoad:
    node_id: str
    source_packet_rate: float
    subtree_packet_rate: float
    expected_data_tx_bytes: float
    expected_ack_tx_bytes: float
    expected_tx_bytes: float


@dataclass(frozen=True)
class ValidationRateCollectionTree:
    tree: DirectedDataTree
    node_loads: tuple[ExpectedNodeTxLoad, ...]
    maximum_expected_node_tx_bytes: float
    total_expected_tx_bytes: float
    total_bidirectional_etx: float
    canonical_parent_vector: tuple[int, ...]
    data_frame_bytes: int
    ack_bytes: int
    max_retries: int
    beam_width: int
    states_expanded: int
    complete_trees_scored: int
    reliability_constrained: bool
    minimum_forward_delivery_ratio_to_floor: float | None
    minimum_reverse_delivery_ratio_to_floor: float | None
    objective_order: tuple[str, ...] = OBJECTIVE_ORDER
    prr_provenance: str = "public_asymmetric_aggregate_prr"
    rate_provenance: str = "validation_packet_rates_only_no_audit_outcomes"
    flow_provenance: str = "unattenuated_logical_subtree_packet_rate"
    attempt_provenance: str = "one_plus_retry_times_one_minus_data_ack_product"
    optimizer_provenance: str = "deterministic_bounded_beam_not_global_optimum"
    link_semantics: str = AGGREGATE_IID_SENSITIVITY
    uses_audit_outcomes: bool = False
    global_optimum_certified: bool = False
    native_trace: bool = False

    def load_for(self, node: object) -> ExpectedNodeTxLoad:
        node_id = _node_id(node)
        for load in self.node_loads:
            if load.node_id == node_id:
                return load
        raise KeyError(f"node is outside collection-tree loads: {node_id}")


def _validate_rates(
    matrix: SelectedPrrMatrix, packet_rates: Mapping[object, float]
) -> dict[str, float]:
    if not isinstance(packet_rates, Mapping):
        raise TypeError("packet_rates must be a node-to-rate mapping")
    rates: dict[str, float] = {}
    for raw_node, raw_rate in packet_rates.items():
        node = _node_id(raw_node)
        if node in rates:
            raise ValueError(f"duplicate packet-rate node identity: {node}")
        if isinstance(raw_rate, bool):
            raise ValueError("packet rates must be finite and non-negative")
        try:
            rate = float(raw_rate)
        except (TypeError, ValueError) as exc:
            raise ValueError("packet rates must be finite and non-negative") from exc
        if not math.isfinite(rate) or rate < 0.0:
            raise ValueError("packet rates must be finite and non-negative")
        rates[node] = rate
    if set(rates) != set(matrix.node_ids):
        raise ValueError("packet_rates must cover exactly the selected motes")
    return rates


def end_to_end_delivery_probabilities(
    tree: DirectedDataTree, *, max_retries: int,
) -> dict[str, tuple[float, float]]:
    """Return forward and reverse data-arrival probability for each source path."""

    if not isinstance(tree, DirectedDataTree):
        raise TypeError("tree must be DirectedDataTree")
    if type(max_retries) is not int or max_retries not in (0, 1):
        raise ValueError("max_retries must be zero or one")
    result = {}
    for path in tree.paths:
        forward = reverse = 1.0
        for child, parent in zip(path.nodes, path.nodes[1:]):
            data = tree.matrix.probability(child, parent)
            feedback = tree.matrix.probability(parent, child)
            if data is None or feedback is None:
                raise ValueError("tree path contains an unmeasured directed link")
            forward *= 1.0 - (1.0 - data) ** (max_retries + 1)
            reverse *= 1.0 - (1.0 - feedback) ** (max_retries + 1)
        result[path.source] = (forward, reverse)
    return result


def _validate_delivery_floors(
    matrix: SelectedPrrMatrix,
    raw: Mapping[object, tuple[float, float]] | None,
) -> dict[str, tuple[float, float]] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise TypeError("delivery_probability_floors must be a node mapping")
    floors = {}
    for raw_node, pair in raw.items():
        node = _node_id(raw_node)
        if node in floors or not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("delivery probability floors are invalid")
        values = tuple(map(float, pair))
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("delivery probability floors are invalid")
        floors[node] = values
    if set(floors) != set(matrix.node_ids):
        raise ValueError("delivery probability floors must cover every selected mote")
    return floors


def _meets_delivery_floors(
    state: tuple[int, ...],
    root: int,
    floors: tuple[tuple[float, float], ...] | None,
    forward_success: tuple[tuple[float, ...], ...],
    reverse_success: tuple[tuple[float, ...], ...],
    *,
    require_complete: bool,
) -> bool:
    if floors is None:
        return True
    for origin, (forward_floor, reverse_floor) in enumerate(floors):
        forward = reverse = 1.0
        cursor = origin
        while cursor != root:
            parent = state[cursor]
            if parent < 0:
                if require_complete:
                    return False
                break
            forward *= forward_success[cursor][parent]
            reverse *= reverse_success[cursor][parent]
            cursor = parent
        if cursor != root:
            continue
        if forward + 1.0e-15 < forward_floor or reverse + 1.0e-15 < reverse_floor:
            return False
    return True


def _state_is_bounded(
    state: tuple[int, ...], root: int, order: tuple[int, ...], max_hops: int
) -> bool:
    for node in order:
        cursor, hops, seen = node, 0, set()
        while cursor != root and state[cursor] >= 0:
            if cursor in seen:
                return False
            seen.add(cursor)
            cursor, hops = state[cursor], hops + 1
            if hops > max_hops:
                return False
        if cursor != root and hops >= max_hops:
            return False
    return True


def _score_state(
    state: tuple[int, ...], root: int, rates: tuple[float, ...],
    data_coeff: tuple[tuple[float, ...], ...],
    ack_coeff: tuple[tuple[float, ...], ...],
    etx: tuple[tuple[float, ...], ...], complete: bool,
) -> tuple[
    tuple[float, float, float, tuple[int, ...]],
    tuple[tuple[float, float, float], ...],
]:
    size = len(state)
    data, ack, flow = [0.0] * size, [0.0] * size, [0.0] * size
    flow[root] = sum(rates)
    stopped = [0.0] * size
    path_etx = 0.0
    for origin, rate in enumerate(rates):
        cursor = origin
        while cursor != root and state[cursor] >= 0:
            parent = state[cursor]
            flow[cursor] += rate
            data[cursor] += rate * data_coeff[cursor][parent]
            ack[parent] += rate * ack_coeff[cursor][parent]
            path_etx += etx[cursor][parent]
            cursor = parent
        if cursor != root:
            stopped[cursor] += rate
    if not complete:
        for node, rate in enumerate(stopped):
            eligible = [value for value in data_coeff[node] if math.isfinite(value)]
            if rate and eligible:
                data[node] += rate * min(eligible)
        for origin in range(size):
            cursor = origin
            while cursor != root and state[cursor] >= 0:
                cursor = state[cursor]
            if cursor != root:
                path_etx += min(value for value in etx[cursor] if math.isfinite(value))
    loads = tuple((flow[node], data[node], ack[node]) for node in range(size))
    expected = tuple(data[node] + ack[node] for node in range(size))
    canonical = tuple(state[node] if state[node] >= 0 else size for node in range(size)
                      if node != root)
    return (max(expected), sum(expected), path_etx, canonical), loads


def build_validation_rate_aware_collection_tree(
    matrix: SelectedPrrMatrix,
    *,
    root: object,
    max_hops: int,
    packet_rates: Mapping[object, float],
    min_prr: float,
    data_frame_bytes: int = 11,
    ack_bytes: int = 4,
    max_retries: int = 1,
    beam_width: int = 4096,
    delivery_probability_floors: Mapping[object, tuple[float, float]] | None = None,
) -> ValidationRateCollectionTree:
    """Choose the best completed tree retained by a deterministic bounded beam.

    For child-to-parent flow ``r``, expected attempts are
    ``1 + max_retries * (1 - p_data * p_ack)``.  The child pays full data-frame
    TX bytes and the parent pays ACK TX bytes after successful data receptions.
    """

    if not isinstance(matrix, SelectedPrrMatrix):
        raise TypeError("matrix must be SelectedPrrMatrix")
    if matrix.evidence_scope != PUBLIC_AGGREGATE_SCOPE:
        raise ValueError("rate-aware routing requires public aggregate PRR values")
    root_id = _node_id(root)
    if root_id not in matrix.node_ids:
        raise ValueError("root must be one selected Intel mote")
    if type(max_hops) is not int or max_hops < 1:
        raise ValueError("max_hops must be a positive integer")
    if isinstance(min_prr, bool):
        raise ValueError("min_prr must be finite and in (0,1]")
    try:
        threshold = float(min_prr)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_prr must be finite and in (0,1]") from exc
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("min_prr must be finite and in (0,1]")
    if type(data_frame_bytes) is not int or data_frame_bytes <= 0:
        raise ValueError("data_frame_bytes must be a positive integer")
    if type(ack_bytes) is not int or ack_bytes <= 0:
        raise ValueError("ack_bytes must be a positive integer")
    if type(max_retries) is not int or max_retries not in (0, 1):
        raise ValueError("max_retries must be zero or one")
    if type(beam_width) is not int or beam_width < 1:
        raise ValueError("beam_width must be a positive integer")
    rate_map = _validate_rates(matrix, packet_rates)
    floor_map = _validate_delivery_floors(matrix, delivery_probability_floors)

    nodes, size = matrix.node_ids, len(matrix.node_ids)
    root_index = nodes.index(root_id)
    rates = tuple(rate_map[node] for node in nodes)
    candidates: list[list[int]] = [[] for _ in nodes]
    data_coeff = [[math.inf] * size for _ in nodes]
    ack_coeff = [[math.inf] * size for _ in nodes]
    etx = [[math.inf] * size for _ in nodes]
    forward_success = [[0.0] * size for _ in nodes]
    reverse_success = [[0.0] * size for _ in nodes]
    for child in range(size):
        for parent in range(size):
            pd = matrix.probabilities[child][parent]
            pa = matrix.probabilities[parent][child]
            if child == parent or pd is None or pa is None:
                continue
            if pd < threshold or pa < threshold:
                continue
            attempts = 1.0 + max_retries * (1.0 - pd * pa)
            candidates[child].append(parent)
            data_coeff[child][parent] = attempts * data_frame_bytes
            ack_coeff[child][parent] = pd * attempts * ack_bytes
            etx[child][parent] = 1.0 / (pd * pa)
            forward_success[child][parent] = 1.0 - (1.0 - pd) ** (max_retries + 1)
            reverse_success[child][parent] = 1.0 - (1.0 - pa) ** (max_retries + 1)
    nonroot = tuple(node for node in range(size) if node != root_index)
    if any(not candidates[node] for node in nonroot):
        raise ValueError("no eligible bidirectional collection tree exists")
    for child in nonroot:
        candidates[child].sort(key=lambda parent: (
            rates[child] * (data_coeff[child][parent] + ack_coeff[child][parent]),
            etx[child][parent], parent,
        ))
    order = tuple(sorted(nonroot, key=lambda node: (len(candidates[node]), node)))
    data_tuple = tuple(tuple(row) for row in data_coeff)
    ack_tuple = tuple(tuple(row) for row in ack_coeff)
    etx_tuple = tuple(tuple(row) for row in etx)
    forward_tuple = tuple(tuple(row) for row in forward_success)
    reverse_tuple = tuple(tuple(row) for row in reverse_success)
    floor_tuple = (
        None if floor_map is None else tuple(floor_map[node] for node in nodes)
    )
    initial = tuple(root_index if node == root_index else -1 for node in range(size))
    beam, states_expanded = [initial], 0
    for child in order:
        expanded = []
        for state in beam:
            for parent in candidates[child]:
                candidate = state[:child] + (parent,) + state[child + 1:]
                states_expanded += 1
                if _state_is_bounded(
                    candidate, root_index, nonroot, max_hops
                ) and _meets_delivery_floors(
                    candidate, root_index, floor_tuple, forward_tuple, reverse_tuple,
                    require_complete=False,
                ):
                    bound, _ = _score_state(
                        candidate, root_index, rates, data_tuple, ack_tuple,
                        etx_tuple, False,
                    )
                    expanded.append((bound, candidate))
        if not expanded:
            beam = []
            break
        expanded.sort(key=lambda row: (row[0], row[1]))
        beam = [state for _, state in expanded[:beam_width]]

    complete = []
    for state in beam:
        if not _meets_delivery_floors(
            state, root_index, floor_tuple, forward_tuple, reverse_tuple,
            require_complete=True,
        ):
            continue
        score, loads = _score_state(
            state, root_index, rates, data_tuple, ack_tuple, etx_tuple, True
        )
        complete.append((score, state, loads))
    try:
        baseline = build_directed_data_tree(
            matrix, root=root_id, min_prr=threshold, max_hops=max_hops
        )
    except ValueError:
        baseline = None
    if baseline is not None:
        parent_ids = dict(baseline.parent_edges)
        state = tuple(
            root_index if node == root_index else nodes.index(parent_ids[nodes[node]])
            for node in range(size)
        )
        if _meets_delivery_floors(
            state, root_index, floor_tuple, forward_tuple, reverse_tuple,
            require_complete=True,
        ) and all(state != row[1] for row in complete):
            score, loads = _score_state(
                state, root_index, rates, data_tuple, ack_tuple, etx_tuple, True
            )
            complete.append((score, state, loads))
    if not complete:
        raise ValueError("bounded beam found no collection tree within max_hops")
    score, state, raw_loads = min(complete, key=lambda row: (row[0], row[1]))
    parents = {nodes[node]: nodes[state[node]] for node in nonroot}
    tree = tree_from_parents(matrix, root_id, threshold, max_hops, parents)
    node_loads = tuple(ExpectedNodeTxLoad(
        nodes[node], rates[node], raw_loads[node][0], raw_loads[node][1],
        raw_loads[node][2], raw_loads[node][1] + raw_loads[node][2],
    ) for node in range(size))
    realized = end_to_end_delivery_probabilities(tree, max_retries=max_retries)
    forward_ratio = reverse_ratio = None
    if floor_map is not None:
        forward_ratio = min(
            realized[node][0] / floor_map[node][0]
            for node in nodes if floor_map[node][0] > 0
        )
        reverse_ratio = min(
            realized[node][1] / floor_map[node][1]
            for node in nodes if floor_map[node][1] > 0
        )
    return ValidationRateCollectionTree(
        tree, node_loads, score[0], score[1], score[2], score[3],
        data_frame_bytes, ack_bytes, max_retries, beam_width,
        states_expanded, len(complete),
        floor_map is not None, forward_ratio, reverse_ratio,
    )


build_validation_rate_collection_tree = build_validation_rate_aware_collection_tree


__all__ = [
    "ExpectedNodeTxLoad",
    "ValidationRateCollectionTree",
    "build_validation_rate_aware_collection_tree",
    "build_validation_rate_collection_tree",
    "end_to_end_delivery_probabilities",
]
