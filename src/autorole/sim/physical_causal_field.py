"""Physical-world v2 entry point for the scalable causal-field benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable

import numpy as np

from autorole.sim.causal_field_benchmark import (
    BASELINE_POLICIES,
    CausalFieldConfig,
    _run_policy,
    _select_static_nodes,
)
from autorole.sim.causal_mesh import Horizon
from autorole.sim.physical_world import (
    PhysicalFieldSpec,
    PhysicalWorld,
    PhysicalWorldSpec,
    RadioGraphKind,
    RadioGraphSpec,
)


@dataclass(frozen=True)
class PhysicalCausalFieldConfig:
    node_count: int
    steps: int = 32
    horizon: Horizon = 2
    task_seed: int = 20260825
    layout_seed: int = 20260826
    radio_seed: int = 20260827
    transport_seed: int = 20260828
    radio_graph_kind: RadioGraphKind = "geometric_radius"
    radio_max_range_m: float = 60.0
    radio_link_retention_probability: float = 0.85
    extent_m: tuple[float, float] = (100.0, 100.0)
    sensing_neighbors: int = 4
    report_budget: int = 2
    payload_bytes: int = 4
    drop_probability: float = 0.08
    max_retries: int = 2
    bitrate_bps: int = 1_000_000

    def __post_init__(self) -> None:
        world_spec = PhysicalWorldSpec(
            node_count=self.node_count,
            layout_seed=self.layout_seed,
            extent_m=self.extent_m,
            sensing_neighbors=self.sensing_neighbors,
        )
        radio_spec = RadioGraphSpec(
            kind=self.radio_graph_kind,
            seed=self.radio_seed,
            max_range_m=self.radio_max_range_m,
            link_retention_probability=self.radio_link_retention_probability,
        )
        PhysicalFieldSpec(steps=self.steps, task_seed=self.task_seed)
        _control_config(self)
        object.__setattr__(self, "extent_m", world_spec.extent_m)
        object.__setattr__(self, "radio_max_range_m", radio_spec.max_range_m)
        object.__setattr__(
            self,
            "radio_link_retention_probability",
            radio_spec.link_retention_probability,
        )


def run_physical_causal_field_benchmark(
    config: PhysicalCausalFieldConfig,
    *,
    policies: Iterable[str] = BASELINE_POLICIES,
) -> dict[str, object]:
    """Run one geometry-coherent field/network task without altering legacy v1."""

    if not isinstance(config, PhysicalCausalFieldConfig):
        raise TypeError("config must be PhysicalCausalFieldConfig")
    selected_policies = tuple(policies)
    if not selected_policies or len(selected_policies) != len(set(selected_policies)):
        raise ValueError("policies must be a non-empty unique sequence")
    unknown = set(selected_policies).difference(BASELINE_POLICIES)
    if unknown:
        raise ValueError(f"unknown policies: {sorted(unknown)}")

    world = PhysicalWorld.generate(PhysicalWorldSpec(
        node_count=config.node_count,
        layout_seed=config.layout_seed,
        extent_m=config.extent_m,
        sensing_neighbors=config.sensing_neighbors,
    ))
    radio_graph = world.radio_graph(RadioGraphSpec(
        kind=config.radio_graph_kind,
        seed=config.radio_seed,
        max_range_m=config.radio_max_range_m,
        link_retention_probability=config.radio_link_retention_probability,
    ))
    field = world.field_trajectory(PhysicalFieldSpec(
        steps=config.steps, task_seed=config.task_seed
    ))
    static_seed = config.task_seed + 1_000_003
    train_field = world.field_trajectory(PhysicalFieldSpec(
        steps=config.steps, task_seed=static_seed
    ))
    control = _control_config(config)
    static_nodes = (
        {
            hop: _select_static_nodes(
                control,
                world.positions_normalized,
                train_field.values_q7,
                train_field.centers_normalized,
                horizon=hop,
                physical_radio_graph=radio_graph,
            )
            for hop in range(4)
        }
        if config.horizon == "adaptive"
        else _select_static_nodes(
            control,
            world.positions_normalized,
            train_field.values_q7,
            train_field.centers_normalized,
            physical_radio_graph=radio_graph,
        )
    )
    raw = {
        policy: _run_policy(
            control,
            policy,
            world.positions_normalized,
            field.values_q7,
            field.centers_normalized,
            static_nodes,
            physical_radio_graph=radio_graph,
        )
        for policy in selected_policies
    }
    scenario_hashes = {row["network_scenario_hash"] for row in raw.values()}
    if len(scenario_hashes) != 1:
        raise AssertionError("all policy arms must share one physical network scenario")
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
    world_manifest = world.manifest()
    world_manifest["positions_m"] = world.positions_m.tolist()
    world_manifest["sensing_topology"] = _topology_rows(
        world.sensing_topology.neighbors, world.sensing_topology.distances
    )
    radio_manifest = radio_graph.manifest()
    radio_manifest["directed_link_distances_m"] = [
        [source, destination, distance]
        for source, destination, distance in radio_graph.directed_link_distances_m
    ]
    return {
        "schema": "autorole.physical-causal-field.exploration.v2",
        "physical_semantics": "shared_world_v1",
        "evidence_scope": "shared_geometry_with_abstract_uncalibrated_radio_transport",
        "claim_boundary": (
            "Coordinates, sensing correlation and radio candidate edges share one world; "
            "loss, airtime and propagation remain protocol-level synthetic abstractions."
        ),
        "config": asdict(config),
        "physical_world": world_manifest,
        "radio_graph": radio_manifest,
        "field": field.manifest(),
        "static_train_seed": static_seed,
        "selected_static_nodes": (
            {str(hop): list(nodes) for hop, nodes in static_nodes.items()}
            if isinstance(static_nodes, dict)
            else list(static_nodes)
        ),
        "network_scenario_hash": next(iter(scenario_hashes)),
        "summary": summary,
        "raw": raw,
    }


def _control_config(config: PhysicalCausalFieldConfig) -> CausalFieldConfig:
    if not all(type(seed) is int and seed >= 0 for seed in (
        config.task_seed, config.layout_seed, config.radio_seed, config.transport_seed
    )):
        raise ValueError("task/layout/radio/transport seeds must be non-negative integers")
    if config.horizon not in (0, 1, 2, 3, "adaptive"):
        raise ValueError("horizon must be 0/1/2/3/adaptive")
    if not math.isfinite(config.radio_max_range_m):
        raise ValueError("radio_max_range_m must be finite")
    return CausalFieldConfig(
        node_count=config.node_count,
        steps=config.steps,
        horizon=config.horizon,
        topology="ring",  # Exact physical graph is injected; this is never constructed.
        seed=config.task_seed,
        topology_seed=config.radio_seed,
        transport_seed=config.transport_seed,
        keyed_transport=True,
        scale_invariant_field=True,
        report_budget=config.report_budget,
        payload_bytes=config.payload_bytes,
        drop_probability=config.drop_probability,
        max_retries=config.max_retries,
        bitrate_bps=config.bitrate_bps,
    )


def _topology_rows(neighbors: np.ndarray, distances: np.ndarray) -> list[list[dict[str, object]]]:
    return [
        [
            {"source": int(source), "distance_m": float(distances[receiver, slot])}
            for slot, source in enumerate(neighbors[receiver])
            if int(source) >= 0
        ]
        for receiver in range(neighbors.shape[0])
    ]


__all__ = ["PhysicalCausalFieldConfig", "run_physical_causal_field_benchmark"]
