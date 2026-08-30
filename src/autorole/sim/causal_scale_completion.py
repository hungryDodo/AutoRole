"""Complete the corrected causal-field scale matrix at N=5/10/20.

The already-frozen N=50/100 result is verified by hash and joined read-only.  This
avoids rerunning consumed cells while producing one comparable N=5--100 summary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

from autorole.graph.topology import is_connected
from autorole.sim.causal_field_benchmark import (
    BASELINE_POLICIES, CausalFieldConfig, run_causal_field_benchmark,
)
from autorole.sim.causal_large_scale_matrix import (
    HORIZONS, NETWORK_KEYS, TOPOLOGIES, aggregate_runs,
)
from autorole.sim.causal_mesh import CausalMeshSimulator

SMALL_NODE_COUNTS = (5, 10, 20)
PARENT_NODE_COUNTS = (50, 100)
PARENT_SCHEMA = "autorole.causal-field-large-scale-matrix.v1"


@dataclass(frozen=True)
class ScaleCompletionConfig:
    output_json: str
    parent_result_json: str
    parent_result_sha256: str
    parent_contract_id: str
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
        if self.node_counts != SMALL_NODE_COUNTS:
            raise ValueError("completion node roster must be exactly 5/10/20")
        if self.horizons != HORIZONS or self.topologies != TOPOLOGIES:
            raise ValueError("full H0/1/2/3/adaptive and both topologies are required")
        if self.policies != BASELINE_POLICIES:
            raise ValueError("policy roster must match the frozen large-scale parent")
        rosters = (self.task_seeds, self.topology_seeds, self.transport_seeds)
        if any(len(row) != 3 or len(set(row)) != 3 for row in rosters):
            raise ValueError("three unique paired task/topology/transport seeds are required")
        frozen = (self.steps, self.report_budget, self.payload_bytes,
                  self.drop_probability, self.max_retries, self.bitrate_bps,
                  self.keyed_transport, self.scale_invariant_field)
        if frozen != (24, 2, 4, .08, 2, 1_000_000, True, True):
            raise ValueError("corrected task/network semantics changed")
        paths = (self.output_json, self.parent_result_json)
        if any(Path(item).is_absolute() or ".." in Path(item).parts for item in paths):
            raise ValueError("result paths must be repository-relative and traversal-free")
        if not all(item.startswith("outputs/exploratory/") for item in paths):
            raise ValueError("result paths must remain in the exploratory namespace")
        if self.output_json == self.parent_result_json:
            raise ValueError("completion output cannot overwrite its frozen parent")
        if len(self.parent_result_sha256) != 64 or any(
                char not in "0123456789abcdef" for char in self.parent_result_sha256):
            raise ValueError("parent SHA-256 must be lowercase hexadecimal")
        if not self.parent_contract_id:
            raise ValueError("parent contract ID is required")


def matrix_cells(config: ScaleCompletionConfig):
    config.validate()
    cases = tuple(zip(config.task_seeds, config.topology_seeds,
                      config.transport_seeds, strict=True))
    return tuple({
        "node_count": nodes, "horizon": horizon, "topology": topology,
        "task_seed": task, "topology_seed": graph, "transport_seed": transport,
    } for nodes in config.node_counts for horizon in config.horizons
      for topology in config.topologies for task, graph, transport in cases)


def topology_readiness(config: ScaleCompletionConfig):
    config.validate(); rows = []
    for nodes in config.node_counts:
        for topology in config.topologies:
            for seed in config.topology_seeds:
                simulator = CausalMeshSimulator(
                    node_count=nodes, topology=topology, seed=seed)
                if not is_connected(simulator.topology):
                    raise ValueError("frozen topology is disconnected")
                rows.append({
                    "node_count": nodes, "topology": topology,
                    "topology_seed": seed,
                    "sink_candidate_counts": {
                        str(hop): len(simulator.nodes_within_hops(0, hop))
                        for hop in range(4)},
                    "max_degree": simulator.topology.max_degree,
                })
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_finite(value) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("parent result contains a non-finite number")
    if isinstance(value, dict):
        for nested in value.values():
            _assert_finite(nested)
    elif isinstance(value, list):
        for nested in value:
            _assert_finite(nested)


def _expected_parent_config(config: ScaleCompletionConfig):
    return {
        "output_json": config.parent_result_json,
        "node_counts": list(PARENT_NODE_COUNTS),
        "horizons": list(config.horizons),
        "topologies": list(config.topologies),
        "policies": list(config.policies),
        "task_seeds": list(config.task_seeds),
        "topology_seeds": list(config.topology_seeds),
        "transport_seeds": list(config.transport_seeds),
        "steps": config.steps,
        "report_budget": config.report_budget,
        "payload_bytes": config.payload_bytes,
        "drop_probability": config.drop_probability,
        "max_retries": config.max_retries,
        "bitrate_bps": config.bitrate_bps,
        "keyed_transport": config.keyed_transport,
        "scale_invariant_field": config.scale_invariant_field,
    }


def load_verified_parent(config: ScaleCompletionConfig, root: Path):
    config.validate(); root = root.resolve()
    path = root / config.parent_result_json
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError("parent result must be a regular in-repository file")
    actual_sha = _sha256(path)
    if actual_sha != config.parent_result_sha256:
        raise ValueError("parent result SHA-256 mismatch")
    parent = json.loads(path.read_text(encoding="utf-8"))
    _assert_finite(parent)
    if parent.get("schema") != PARENT_SCHEMA:
        raise ValueError("parent result schema mismatch")
    if parent.get("contract_id") != config.parent_contract_id:
        raise ValueError("parent contract ID mismatch")
    if parent.get("config") != _expected_parent_config(config):
        raise ValueError("parent experiment semantics do not match completion contract")
    runs = parent.get("raw_results")
    if parent.get("matrix_cells") != 60 or not isinstance(runs, list) or len(runs) != 60:
        raise ValueError("parent matrix is incomplete")
    expected = {
        (nodes, str(horizon), topology, task, graph, transport)
        for nodes in PARENT_NODE_COUNTS for horizon in config.horizons
        for topology in config.topologies
        for task, graph, transport in zip(
            config.task_seeds, config.topology_seeds, config.transport_seeds, strict=True)}
    observed = set()
    for run in runs:
        cfg = run["config"]
        observed.add((cfg["node_count"], str(cfg["horizon"]), cfg["topology"],
                      cfg["seed"], cfg["topology_seed"], cfg["transport_seed"]))
        if set(run["summary"]) != set(config.policies):
            raise ValueError("parent policy roster mismatch")
        for row in run["summary"].values():
            if not set(NETWORK_KEYS).issubset(row["network"]):
                raise ValueError("parent network ledger is incomplete")
    if observed != expected:
        raise ValueError("parent matrix cells do not match the frozen roster")
    return parent, actual_sha


def run_scale_completion(config: ScaleCompletionConfig, root: Path):
    parent, parent_sha = load_verified_parent(config, root)
    cells = matrix_cells(config); runs = []
    for cell in cells:
        benchmark = CausalFieldConfig(
            node_count=cell["node_count"], steps=config.steps,
            horizon=cell["horizon"], topology=cell["topology"],
            seed=cell["task_seed"], topology_seed=cell["topology_seed"],
            transport_seed=cell["transport_seed"], keyed_transport=True,
            scale_invariant_field=True, report_budget=config.report_budget,
            payload_bytes=config.payload_bytes,
            drop_probability=config.drop_probability, max_retries=config.max_retries,
            bitrate_bps=config.bitrate_bps)
        runs.append(run_causal_field_benchmark(benchmark, policies=config.policies))
    joined = parent["raw_results"] + runs
    return {
        "schema": "autorole.causal-field-scale-completion.v1",
        "config": asdict(config),
        "new_matrix_cells": len(cells), "joined_matrix_cells": len(joined),
        "parent_binding": {
            "result_json": config.parent_result_json, "sha256": parent_sha,
            "contract_id": config.parent_contract_id,
            "matrix_cells": parent["matrix_cells"],
        },
        "topology_readiness_new": topology_readiness(config),
        "summary": aggregate_runs(joined), "raw_results_new": runs,
        "boundary": {
            "reuse": "N50/100 is hash-verified and joined read-only; only N5/10/20 runs now",
            "comparison": "same N-invariant task, seed rosters, policy roster and keyed transport",
            "evidence": "software scale/accounting coverage only; no learner or superiority claim",
            "hardware": False,
        },
    }


__all__ = ["PARENT_NODE_COUNTS", "SMALL_NODE_COUNTS", "ScaleCompletionConfig",
           "load_verified_parent", "matrix_cells", "run_scale_completion",
           "topology_readiness"]
