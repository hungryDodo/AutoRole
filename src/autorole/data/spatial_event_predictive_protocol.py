"""Paid finite-hop execution for trusted predictive moment selectors."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.spatial_event_network import (
    GeometryTree,
    KeyedFrameTransport,
    NetworkWork,
    quantized_coordinates,
)
from autorole.data.spatial_event_predictive_models import (
    MomentBeliefSelector,
    PredictiveBeliefSpec,
)
from autorole.data.spatial_event_protocols import (
    ProtocolResult,
    _deliver_assignments,
    _radio,
    _tree_moment_uplink,
    _tree_topk_uplink,
    json_action_bytes,
)
from autorole.sim.event_network_types import BurstLossConfig


@dataclass(frozen=True)
class PredictiveProtocolResult:
    protocol: ProtocolResult
    belief_trace: tuple[dict[str, Any], ...]


def _run_predictive_protocol(
    arm: str,
    codes: np.ndarray,
    tree: GeometryTree,
    coords_xy: np.ndarray,
    *,
    k: int,
    static: tuple[int, ...],
    trigger_code: int,
    transport_config: Mapping[str, object],
    loss_config: Mapping[str, object],
    seed: int,
    cadence: int,
    sigma_m: float,
    spec: PredictiveBeliefSpec,
    codec: str,
) -> PredictiveProtocolResult:
    matrix = np.asarray(codes)
    coords = np.asarray(coords_xy, dtype=np.float64)
    if (
        matrix.ndim != 2
        or matrix.dtype != np.uint8
        or matrix.shape[1] != tree.node_count
        or coords.shape != (tree.node_count, 2)
        or len(matrix) < 2
        or len(static) != k
        or type(cadence) is not int
        or cadence < 1
        or codec not in ("moment", "exact_topk")
    ):
        raise ValueError("predictive protocol shape, budget, or cadence changed")
    loss = BurstLossConfig(**{name: loss_config[name] for name in (
        "good_drop_probability",
        "bad_drop_probability",
        "good_to_bad_probability",
        "bad_to_good_probability",
        "initial_bad",
    )})
    uplink_transport = KeyedFrameTransport(
        tree.node_count,
        seed=seed,
        radio=_radio(transport_config),
        loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    assignment_transport = KeyedFrameTransport(
        tree.node_count,
        seed=seed,
        radio=_radio(transport_config),
        loss=loss,
        receive_window_us=int(transport_config["scheduled_receive_window_us"]),
    )
    selector = MomentBeliefSelector(
        spec, coords, k=k, fallback=static, cadence=cadence, sigma_m=sigma_m,
        trigger_code=trigger_code,
    )
    qcoords = quantized_coordinates(coords)
    requested: list[tuple[int, ...]] = []
    realized: list[tuple[int, ...]] = []
    uplink_latencies: list[int] = []
    assignment_latencies: list[int] = []
    held_requested, held_realized = static, static
    additions = multiplies = compares = 0
    for step in range(len(matrix) - 1):
        if step % cadence:
            requested.append(held_requested)
            realized.append(held_realized)
            uplink_latencies.append(0)
            assignment_latencies.append(0)
            continue
        if codec == "moment":
            summary, uplink_latency, local_adds, local_multiplies = _tree_moment_uplink(
                matrix[step], tree, coords, uplink_transport,
                step=step, trigger=trigger_code,
            )
            selected = selector.select_from_moment(summary, qcoords)
            local_compares = tree.node_count
        else:
            summary, uplink_latency, local_compares = _tree_topk_uplink(
                matrix[step], tree, uplink_transport,
                step=step, trigger=trigger_code, k=k,
            )
            selected = selector.select_from_topk(summary)
            local_adds = local_multiplies = 0
        delivered, assignment_latency = _deliver_assignments(
            selected, tree, assignment_transport, step=step,
        )
        if uplink_latency + assignment_latency > int(transport_config["deadline_us"]):
            raise RuntimeError("predictive protocol exceeded its frozen step deadline")
        held_requested, held_realized = selected, delivered
        requested.append(selected)
        realized.append(delivered)
        uplink_latencies.append(uplink_latency)
        assignment_latencies.append(assignment_latency)
        additions += local_adds
        multiplies += local_multiplies
        compares += local_compares
    combined = NetworkWork(tree.node_count)
    combined.add(uplink_transport.work)
    combined.add(assignment_transport.work)
    action_bytes = json_action_bytes(requested, realized)
    total_requested = (len(matrix) - 1) * k
    total_realized = sum(len(row) for row in realized)
    protocol = ProtocolResult(
        arm=arm,
        requested_actions=tuple(requested),
        realized_actions=tuple(realized),
        work=combined.summary(),
        rich_sensing_requests=total_requested,
        rich_sensing_realized=total_realized,
        assignment_failures=total_requested - total_realized,
        integer_adds=additions,
        integer_multiplies=multiplies,
        integer_compares=compares,
        uplink_latencies_us=tuple(uplink_latencies),
        assignment_latencies_us=tuple(assignment_latencies),
        action_sha256=hashlib.sha256(action_bytes).hexdigest(),
        uplink_work=uplink_transport.work.summary(),
        assignment_work=assignment_transport.work.summary(),
    )
    return PredictiveProtocolResult(protocol=protocol, belief_trace=tuple(selector.trace))


def run_predictive_moment_protocol(
    arm: str,
    codes: np.ndarray,
    tree: GeometryTree,
    coords_xy: np.ndarray,
    **kwargs: Any,
) -> PredictiveProtocolResult:
    return _run_predictive_protocol(
        arm, codes, tree, coords_xy, codec="moment", **kwargs,
    )


def run_predictive_topk_protocol(
    arm: str,
    codes: np.ndarray,
    tree: GeometryTree,
    coords_xy: np.ndarray,
    **kwargs: Any,
) -> PredictiveProtocolResult:
    return _run_predictive_protocol(
        arm, codes, tree, coords_xy, codec="exact_topk", **kwargs,
    )


__all__ = [
    "PredictiveProtocolResult",
    "run_predictive_moment_protocol",
    "run_predictive_topk_protocol",
]
