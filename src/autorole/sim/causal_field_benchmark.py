"""Exploratory scalable version of the S8-style causal localization task.

The benchmark preserves the useful S8 ingredients (a moving spatial field,
persistent local history, ACK-conditioned reliability, a fixed report budget,
and privileged versus legal selectors) while parameterizing node count and
network horizon.  It is an exploratory benchmark, not a reinterpretation or
rerun of the frozen five-node S8 result.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
import math
from typing import Iterable

import numpy as np

from autorole.graph.topology import Topology
from autorole.sim.causal_mesh import CausalMeshSimulator, Horizon, TopologyName
from autorole.sim.event_network import BurstLossConfig, RadioProfile
from autorole.sim.physical_world import PhysicalRadioGraph


BASELINE_POLICIES = (
    "best_static",
    "periodic",
    "legal_heuristic",
    "global_oracle",
    "h_hop_causal_oracle",
)


@dataclass(frozen=True)
class CausalFieldConfig:
    node_count: int
    steps: int = 32
    horizon: Horizon = 2
    topology: TopologyName = "ring"
    seed: int = 20260825
    topology_seed: int | None = None
    transport_seed: int | None = None
    keyed_transport: bool = False
    scale_invariant_field: bool = False
    report_budget: int = 2
    payload_bytes: int = 4
    drop_probability: float = 0.08
    max_retries: int = 2
    bitrate_bps: int = 1_000_000

    def __post_init__(self) -> None:
        if type(self.node_count) is not int or self.node_count < 2:
            raise ValueError("node_count must be an integer >= 2")
        if type(self.steps) is not int or self.steps < 2:
            raise ValueError("steps must be an integer >= 2")
        if self.horizon not in (0, 1, 2, 3, "adaptive"):
            raise ValueError("horizon must be 0/1/2/3/adaptive")
        if self.topology not in ("line", "star", "ring", "mesh", "random_connected"):
            raise ValueError("unsupported topology")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.topology_seed is not None and (
                type(self.topology_seed) is not int or self.topology_seed < 0):
            raise ValueError("topology_seed must be a non-negative integer or None")
        if self.transport_seed is not None and (
                type(self.transport_seed) is not int or self.transport_seed < 0):
            raise ValueError("transport_seed must be a non-negative integer or None")
        if type(self.keyed_transport) is not bool:
            raise ValueError("keyed_transport must be a boolean")
        if type(self.scale_invariant_field) is not bool:
            raise ValueError("scale_invariant_field must be a boolean")
        if type(self.report_budget) is not int or not 1 <= self.report_budget <= self.node_count:
            raise ValueError("report_budget must be in [1, node_count]")
        if type(self.payload_bytes) is not int or self.payload_bytes < 1:
            raise ValueError("payload_bytes must be positive")
        if not 0.0 <= self.drop_probability <= 1.0:
            raise ValueError("drop_probability must be in [0, 1]")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if type(self.bitrate_bps) is not int or self.bitrate_bps <= 0:
            raise ValueError("bitrate_bps must be positive")


def run_causal_field_benchmark(
    config: CausalFieldConfig,
    *,
    policies: Iterable[str] = BASELINE_POLICIES,
) -> dict[str, object]:
    """Run matched task/seed baselines and return JSON-serializable evidence."""

    if not isinstance(config, CausalFieldConfig):
        raise TypeError("config must be CausalFieldConfig")
    selected_policies = tuple(policies)
    if not selected_policies or len(selected_policies) != len(set(selected_policies)):
        raise ValueError("policies must be a non-empty unique sequence")
    unknown = set(selected_policies).difference(BASELINE_POLICIES)
    if unknown:
        raise ValueError(f"unknown policies: {sorted(unknown)}")
    positions = _node_positions(config.node_count, config.topology)
    values, centers = _generate_field(config, positions, seed=config.seed)
    train_values, train_centers = _generate_field(
        config, positions, seed=config.seed + 1_000_003
    )
    static_nodes = ({hop: _select_static_nodes(
        config, positions, train_values, train_centers, horizon=hop) for hop in range(4)}
                    if config.horizon == "adaptive" else
                    _select_static_nodes(config, positions, train_values, train_centers))
    raw = {
        policy: _run_policy(
            config,
            policy,
            positions,
            values,
            centers,
            static_nodes,
        )
        for policy in selected_policies
    }
    summary = {
        policy: {
            "mean_localization_error": row["mean_localization_error"],
            "schedule_change_fraction": row["schedule_change_fraction"],
            "delivery_fraction": row["delivery_fraction"],
            "mean_selected_hops": row["mean_selected_hops"],
            "network": row["network"],
        }
        for policy, row in raw.items()
    }
    return {
        "schema": "autorole.scalable-causal-field.exploration.v1",
        "config": asdict(config),
        "static_train_seed": config.seed + 1_000_003,
        "selected_static_nodes": ({str(hop): list(nodes) for hop, nodes in static_nodes.items()}
                                  if isinstance(static_nodes, dict) else list(static_nodes)),
        "summary": summary,
        "raw": raw,
    }


def _run_policy(
    config: CausalFieldConfig,
    policy: str,
    positions: np.ndarray,
    values: np.ndarray,
    centers: np.ndarray,
    static_nodes: tuple[int, ...] | dict[int, tuple[int, ...]],
    *,
    exact_topology: Topology | None = None,
    physical_radio_graph: PhysicalRadioGraph | None = None,
) -> dict[str, object]:
    radio = RadioProfile(
        bitrate_bps=config.bitrate_bps,
        frame_overhead_bytes=9,
        ack_bytes=5,
        propagation_delay_us=1,
        ack_turnaround_us=192,
        retry_backoff_us=320,
        max_retries=config.max_retries,
    )
    loss = BurstLossConfig(
        good_drop_probability=config.drop_probability,
        bad_drop_probability=config.drop_probability,
        good_to_bad_probability=0.0,
        bad_to_good_probability=0.0,
    )
    simulator = CausalMeshSimulator(
        node_count=config.node_count,
        topology=(config.topology if exact_topology is None and physical_radio_graph is None
                  else None),
        exact_topology=exact_topology,
        physical_radio_graph=physical_radio_graph,
        seed=config.seed if config.topology_seed is None else config.topology_seed,
        transport_seed=config.transport_seed,
        keyed_transport=config.keyed_transport,
        radio=radio,
        burst_loss=loss,
        run_id=f"causal-field-{policy}-n{config.node_count}-h{config.horizon}",
    )
    estimate = np.asarray((0.5, 0.5), dtype=np.float64)
    previous_estimate = estimate.copy()
    known_values = np.zeros(config.node_count, dtype=np.float64)
    prior_sink_value = 0.0
    reliability = np.full(config.node_count, 1.0 - config.drop_probability, dtype=np.float64)
    report_age = np.full(config.node_count, 8, dtype=np.int16)
    errors: list[float] = []
    selected_rows: list[list[int]] = []
    delivered_rows: list[list[int]] = []
    route_status_rows: list[list[str]] = []
    selected_hops: list[int] = []
    failure_streak = 0
    for step in range(config.steps):
        actual_hops = _step_horizon(config.horizon, prior_sink_value, failure_streak)
        candidates = simulator.nodes_within_hops(0, actual_hops)
        eligible_static = static_nodes[actual_hops] if isinstance(static_nodes, dict) else static_nodes
        selected = _select_nodes(
            policy=policy,
            step=step,
            budget=config.report_budget,
            candidates=candidates,
            static_nodes=eligible_static,
            positions=positions,
            current_values=values[step],
            known_values=known_values,
            center=centers[step],
            estimate=estimate,
            previous_estimate=previous_estimate,
            reliability=reliability,
            report_age=report_age,
        )
        eligible_count = min(config.report_budget, len(candidates))
        if len(selected) != eligible_count or len(set(selected)) != eligible_count:
            raise AssertionError("policy must select exact eligible reporter count")
        if not set(selected).issubset(candidates):
            raise AssertionError("policy selected a reporter outside the actual-hop candidates")
        delivered: list[int] = []
        route_statuses: list[str] = []
        for node in selected:
            route = simulator.route_payload(
                node,
                0,
                payload_bytes=config.payload_bytes,
                horizon=("adaptive" if config.horizon == "adaptive" else actual_hops),
                adaptive_hops=(actual_hops if config.horizon == "adaptive" else None),
                logical_step=(step if config.keyed_transport else None),
                logical_packet=int(node),
            )
            success = route.status in ("local", "delivered", "delivered_unconfirmed")
            if route.status == "outside_horizon":
                raise AssertionError("eligible selected route cannot be outside_horizon")
            route_statuses.append(route.status)
            reliability[node] = 0.8 * reliability[node] + 0.2 * float(success)
            if success:
                delivered.append(node)
        previous_estimate, estimate = estimate, _decode_position(
            values[step], delivered, positions, estimate
        )
        errors.append(_localization_error(estimate, centers[step]))
        report_age = np.minimum(report_age + 1, 32)
        if selected:
            report_age[list(selected)] = 0
        if delivered:
            known_values[delivered] = values[step, delivered]
        prior_sink_value = float(values[step, 0])
        failure_streak = 0 if delivered else failure_streak + 1
        selected_rows.append(list(selected))
        delivered_rows.append(delivered)
        route_status_rows.append(route_statuses)
        selected_hops.append(actual_hops)
    network = simulator.accounting().as_dict()
    changes = sum(left != right for left, right in zip(selected_rows, selected_rows[1:]))
    result = {
        "mean_localization_error": float(math.fsum(errors) / len(errors)),
        "schedule_change_fraction": changes / max(len(selected_rows) - 1, 1),
        "delivery_fraction": sum(map(len, delivered_rows)) / max(sum(map(len, selected_rows)), 1),
        "mean_selected_hops": math.fsum(selected_hops) / len(selected_hops),
        "step_localization_error": errors,
        "selected_nodes": selected_rows,
        "delivered_nodes": delivered_rows,
        "route_statuses": route_status_rows,
        "selected_hops": selected_hops,
        "network": network,
    }
    if exact_topology is not None or physical_radio_graph is not None:
        result["network_scenario_hash"] = simulator.scenario_hash
    if physical_radio_graph is not None:
        result["coordinate_sha256"] = physical_radio_graph.coordinate_sha256
    return result


def _select_nodes(
    *,
    policy: str,
    step: int,
    budget: int,
    candidates: tuple[int, ...],
    static_nodes: tuple[int, ...],
    positions: np.ndarray,
    current_values: np.ndarray,
    known_values: np.ndarray,
    center: np.ndarray,
    estimate: np.ndarray,
    previous_estimate: np.ndarray,
    reliability: np.ndarray,
    report_age: np.ndarray,
) -> tuple[int, ...]:
    count = min(budget, len(candidates))
    if count == 0:
        return ()
    if policy == "best_static":
        return tuple(static_nodes[:budget])
    if policy == "periodic":
        start = (step * count) % len(candidates)
        extended = candidates + candidates
        return tuple(sorted(extended[start : start + count]))
    if policy == "legal_heuristic":
        scores = known_values * reliability + 0.75 * np.minimum(report_age, 16)
        return _top_nodes(scores, candidates, count)
    combos = combinations(candidates, count)
    if policy == "global_oracle":
        return min(
            combos,
            key=lambda nodes: (
                _localization_error(
                    _decode_position(current_values, nodes, positions, estimate), center
                ),
                nodes,
            ),
        )
    if policy == "h_hop_causal_oracle":
        forecast = np.clip(estimate + (estimate - previous_estimate), 0.0, 1.0)
        weighted_previous = known_values * reliability
        return min(
            combos,
            key=lambda nodes: (
                _localization_error(
                    _decode_position(weighted_previous, nodes, positions, estimate),
                    forecast,
                ),
                nodes,
            ),
        )
    raise RuntimeError(f"unhandled policy: {policy}")


def _select_static_nodes(
    config: CausalFieldConfig,
    positions: np.ndarray,
    values: np.ndarray,
    centers: np.ndarray,
    *,
    horizon: int | None = None,
    exact_topology: Topology | None = None,
    physical_radio_graph: PhysicalRadioGraph | None = None,
) -> tuple[int, ...]:
    simulator = CausalMeshSimulator(
        node_count=config.node_count,
        topology=(config.topology if exact_topology is None and physical_radio_graph is None
                  else None),
        exact_topology=exact_topology,
        physical_radio_graph=physical_radio_graph,
        seed=config.seed if config.topology_seed is None else config.topology_seed,
    )
    maximum_hops = ((3 if config.horizon == "adaptive" else int(config.horizon))
                    if horizon is None else horizon)
    candidates = simulator.nodes_within_hops(0, maximum_hops)
    count = min(config.report_budget, len(candidates))
    combos = combinations(candidates, count)
    return min(
        combos,
        key=lambda nodes: (
            math.fsum(
                _localization_error(
                    _decode_position(values[step], nodes, positions, np.asarray((0.5, 0.5))),
                    centers[step],
                )
                for step in range(config.steps)
            ),
            nodes,
        ),
    )


def _top_nodes(scores: np.ndarray, candidates: tuple[int, ...], count: int) -> tuple[int, ...]:
    ranked = sorted(candidates, key=lambda node: (-float(scores[node]), node))
    return tuple(sorted(ranked[:count]))


def _step_horizon(horizon: Horizon, prior_sink_value: float, failure_streak: int) -> int:
    if horizon != "adaptive":
        return int(horizon)
    if failure_streak >= 2:
        return 3
    if prior_sink_value >= 96.0:
        return 0
    if prior_sink_value >= 64.0:
        return 1
    if prior_sink_value >= 32.0:
        return 2
    return 3


def _decode_position(
    current_values: np.ndarray,
    delivered_nodes: Iterable[int],
    positions: np.ndarray,
    previous_estimate: np.ndarray,
) -> np.ndarray:
    nodes = tuple(delivered_nodes)
    if not nodes:
        return np.asarray(previous_estimate, dtype=np.float64).copy()
    weights = np.maximum(np.asarray(current_values, dtype=np.float64)[list(nodes)], 1.0)
    return np.sum(positions[list(nodes)] * weights[:, None], axis=0) / float(weights.sum())


def _localization_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(estimate) - np.asarray(truth)) / math.sqrt(2.0))


def _generate_field(
    config: CausalFieldConfig,
    positions: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if config.scale_invariant_field:
        values, centers, _, _ = _generate_field_components(config, positions, seed=seed)
        return values, centers
    return _generate_legacy_field(config, positions, seed=seed)


def _generate_legacy_field(config, positions, *, seed):
    """Retain the exact pre-scale-seam RNG order for existing experiments."""

    rng = np.random.default_rng(np.random.SeedSequence([0xA170, 0xCA05, seed]))
    center = rng.uniform(0.20, 0.80, size=2)
    velocity = rng.normal(0.0, 0.018, size=2)
    background = rng.normal(0.0, 0.015, size=config.node_count)
    centers = np.zeros((config.steps, 2), dtype=np.float64)
    values = np.zeros((config.steps, config.node_count), dtype=np.float64)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    for step in range(config.steps):
        velocity = 0.94 * velocity + rng.normal(0.0, 0.004, size=2)
        speed = float(np.linalg.norm(velocity))
        if speed > 0.035:
            velocity *= 0.035 / speed
        center += velocity
        for axis in range(2):
            if center[axis] < 0.08:
                center[axis] = 0.16 - center[axis]
                velocity[axis] = abs(velocity[axis])
            elif center[axis] > 0.92:
                center[axis] = 1.84 - center[axis]
                velocity[axis] = -abs(velocity[axis])
        centers[step] = center
        background = 0.93 * background + rng.normal(0.0, 0.012, size=config.node_count)
        amplitude = 0.68 + 0.24 * math.sin(2.0 * math.pi * step / 53.0 + phase)
        distance2 = np.sum((positions - center) ** 2, axis=1)
        field = amplitude * np.exp(-distance2 / (2.0 * 0.22**2)) + background
        values[step] = np.rint(np.clip(field, 0.0, 1.0) * 127.0)
    return values, centers


def _generate_field_components(config, positions, *, seed):
    """Use N-invariant task motion and node-keyed background streams."""

    task_rng = np.random.default_rng(np.random.SeedSequence([0xA170, 0xCA05, seed, 0]))
    node_rngs = [np.random.default_rng(np.random.SeedSequence(
        [0xA170, 0xCA05, seed, 1, node])) for node in range(config.node_count)]
    center = task_rng.uniform(0.20, 0.80, size=2)
    velocity = task_rng.normal(0.0, 0.018, size=2)
    background = np.asarray([rng.normal(0.0, 0.015) for rng in node_rngs])
    centers = np.zeros((config.steps, 2), dtype=np.float64)
    values = np.zeros((config.steps, config.node_count), dtype=np.float64)
    amplitudes = np.zeros(config.steps, dtype=np.float64)
    backgrounds = np.zeros_like(values)
    phase = float(task_rng.uniform(0.0, 2.0 * math.pi))
    for step in range(config.steps):
        velocity = 0.94 * velocity + task_rng.normal(0.0, 0.004, size=2)
        speed = float(np.linalg.norm(velocity))
        if speed > 0.035:
            velocity *= 0.035 / speed
        center += velocity
        for axis in range(2):
            if center[axis] < 0.08:
                center[axis] = 0.16 - center[axis]
                velocity[axis] = abs(velocity[axis])
            elif center[axis] > 0.92:
                center[axis] = 1.84 - center[axis]
                velocity[axis] = -abs(velocity[axis])
        centers[step] = center
        background = 0.93 * background + np.asarray(
            [rng.normal(0.0, 0.012) for rng in node_rngs])
        amplitude = 0.68 + 0.24 * math.sin(2.0 * math.pi * step / 53.0 + phase)
        backgrounds[step], amplitudes[step] = background, amplitude
        distance2 = np.sum((positions - center) ** 2, axis=1)
        field = amplitude * np.exp(-distance2 / (2.0 * 0.22**2)) + background
        values[step] = np.rint(np.clip(field, 0.0, 1.0) * 127.0)
    return values, centers, amplitudes, backgrounds


def _node_positions(node_count: int, topology: TopologyName) -> np.ndarray:
    if topology == "line":
        return np.column_stack(
            (np.linspace(0.08, 0.92, node_count), np.full(node_count, 0.5))
        )
    if topology in ("ring", "star"):
        angles = np.arange(node_count, dtype=np.float64) * (2.0 * math.pi / node_count)
        positions = np.column_stack((0.5 + 0.42 * np.cos(angles), 0.5 + 0.42 * np.sin(angles)))
        if topology == "star":
            positions[0] = (0.5, 0.5)
        return positions
    side = int(math.ceil(math.sqrt(node_count)))
    axis = np.linspace(0.08, 0.92, side)
    return np.asarray([(x, y) for y in axis for x in axis][:node_count], dtype=np.float64)


__all__ = [
    "BASELINE_POLICIES",
    "CausalFieldConfig",
    "run_causal_field_benchmark",
]
