"""Bounded N=50/100 coverage matrix for the existing causal-field policies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from autorole.graph.topology import is_connected
from autorole.sim.causal_field_benchmark import (
    BASELINE_POLICIES, CausalFieldConfig, run_causal_field_benchmark,
)
from autorole.sim.causal_mesh import CausalMeshSimulator

HORIZONS = (0, 1, 2, 3, "adaptive")
TOPOLOGIES = ("random_connected", "ring")
NETWORK_KEYS = (
    "logical_packets", "delivered_packets", "dropped_packets", "planned_hops",
    "executed_hops", "successful_hops", "packet_attempts", "retry_attempts",
    "tx_byte_hops", "rx_byte_hops", "rx_listening_us", "latency_total_us",
    "latency_p50_us", "latency_p95_us", "latency_p99_us", "latency_max_us",
)


@dataclass(frozen=True)
class LargeScaleMatrixConfig:
    output_json: str
    node_counts: tuple[int, ...]
    horizons: tuple[int | str, ...]
    topologies: tuple[str, ...]
    policies: tuple[str, ...]
    task_seeds: tuple[int, ...]
    topology_seeds: tuple[int, ...]
    transport_seeds: tuple[int, ...]
    steps: int = 24
    report_budget: int = 2
    payload_bytes: int = 4
    drop_probability: float = .08
    max_retries: int = 2
    bitrate_bps: int = 1_000_000
    keyed_transport: bool = True
    scale_invariant_field: bool = True

    def validate(self) -> None:
        if self.node_counts != (50, 100):
            raise ValueError("large-scale node roster must be exactly 50/100")
        if self.horizons != HORIZONS or self.topologies != TOPOLOGIES:
            raise ValueError("full H0/1/2/3/adaptive and random-connected/ring are required")
        if self.policies != BASELINE_POLICIES:
            raise ValueError("policy roster must be the unchanged causal-field baselines")
        rosters = (self.task_seeds, self.topology_seeds, self.transport_seeds)
        if any(len(row) != 3 or len(set(row)) != 3 for row in rosters):
            raise ValueError("three unique paired task/topology/transport seeds are required")
        frozen = (self.steps, self.report_budget, self.payload_bytes,
                  self.drop_probability, self.max_retries, self.bitrate_bps,
                  self.keyed_transport, self.scale_invariant_field)
        if frozen != (24, 2, 4, .08, 2, 1_000_000, True, True):
            raise ValueError("large-scale task/network semantics changed")
        if not self.output_json.startswith("outputs/exploratory/"):
            raise ValueError("output must remain in the exploratory namespace")


def matrix_cells(config: LargeScaleMatrixConfig):
    config.validate()
    cases = tuple(zip(config.task_seeds, config.topology_seeds,
                      config.transport_seeds, strict=True))
    return tuple({
        "node_count": nodes, "horizon": horizon, "topology": topology,
        "task_seed": task, "topology_seed": graph, "transport_seed": transport,
    } for nodes in config.node_counts for horizon in config.horizons
      for topology in config.topologies for task, graph, transport in cases)


def topology_readiness(config: LargeScaleMatrixConfig):
    config.validate(); rows = []
    for nodes in config.node_counts:
        for topology in config.topologies:
            for seed in config.topology_seeds:
                simulator = CausalMeshSimulator(
                    node_count=nodes, topology=topology, seed=seed)
                counts = {str(hop): len(simulator.nodes_within_hops(0, hop))
                          for hop in range(4)}
                if not is_connected(simulator.topology):
                    raise ValueError("frozen topology is disconnected")
                rows.append({"node_count": nodes, "topology": topology,
                             "topology_seed": seed, "sink_candidate_counts": counts,
                             "max_degree": simulator.topology.max_degree})
    return rows


def _mean(rows, key):
    return math.fsum(float(row[key]) for row in rows) / len(rows)


def aggregate_runs(runs):
    grouped = {}
    for run in runs:
        cfg = run["config"]
        for policy, row in run["summary"].items():
            key = (cfg["node_count"], str(cfg["horizon"]), cfg["topology"], policy)
            grouped.setdefault(key, []).append(row)
    output = []
    for key, rows in sorted(grouped.items(), key=lambda item: tuple(map(str, item[0]))):
        nodes, horizon, topology, policy = key
        output.append({
            "node_count": nodes,
            "horizon": "adaptive" if horizon == "adaptive" else int(horizon),
            "topology": topology, "policy": policy, "paired_cases": len(rows),
            "mean_localization_error": _mean(rows, "mean_localization_error"),
            "delivery_fraction": _mean(rows, "delivery_fraction"),
            "schedule_change_fraction": _mean(rows, "schedule_change_fraction"),
            "mean_selected_hops": _mean(rows, "mean_selected_hops"),
            "network_means": {name: _mean([row["network"] for row in rows], name)
                              for name in NETWORK_KEYS},
        })
    return output


def run_large_scale_matrix(config: LargeScaleMatrixConfig):
    cells = matrix_cells(config); runs = []
    for cell in cells:
        benchmark = CausalFieldConfig(
            node_count=cell["node_count"], steps=config.steps,
            horizon=cell["horizon"], topology=cell["topology"],
            seed=cell["task_seed"], topology_seed=cell["topology_seed"],
            transport_seed=cell["transport_seed"], keyed_transport=True,
            scale_invariant_field=True,
            report_budget=config.report_budget, payload_bytes=config.payload_bytes,
            drop_probability=config.drop_probability, max_retries=config.max_retries,
            bitrate_bps=config.bitrate_bps)
        runs.append(run_causal_field_benchmark(benchmark, policies=config.policies))
    return {
        "schema": "autorole.causal-field-large-scale-matrix.v1",
        "config": asdict(config), "matrix_cells": len(cells),
        "topology_readiness": topology_readiness(config),
        "summary": aggregate_runs(runs), "raw_results": runs,
        "boundary": {
            "policies": "unchanged existing five-policy benchmark roster",
            "actions": "fixed exact-K2 streamed combinations; no flat action vector",
            "transport": "semantic keyed packet outcomes with real retries and routing ledger",
            "evidence": "software scale coverage, not task superiority or deployment evidence",
        },
    }


__all__ = ["HORIZONS", "NETWORK_KEYS", "TOPOLOGIES", "LargeScaleMatrixConfig",
           "aggregate_runs", "matrix_cells", "run_large_scale_matrix",
           "topology_readiness"]
