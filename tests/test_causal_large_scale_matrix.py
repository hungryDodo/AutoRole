from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from autorole.sim import causal_field_benchmark as benchmark
from autorole.sim.causal_field_benchmark import (
    BASELINE_POLICIES, CausalFieldConfig, run_causal_field_benchmark,
)
from autorole.sim.causal_large_scale_matrix import (
    NETWORK_KEYS, LargeScaleMatrixConfig, matrix_cells, topology_readiness,
)
from autorole.sim.causal_mesh import CausalMeshSimulator

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/causal_field_n50_n100_full_horizon_topology_exploration_v1.json"


def config():
    raw = json.loads(CONTRACT.read_text(encoding="utf-8"))["experiment"]
    for key in ("node_counts", "horizons", "topologies", "policies", "task_seeds",
                "topology_seeds", "transport_seeds"):
        raw[key] = tuple(raw[key])
    return LargeScaleMatrixConfig(**raw)


def test_task_motion_amplitude_and_background_prefix_are_n_invariant():
    outputs = []
    for nodes in (20, 50, 100):
        cfg = CausalFieldConfig(node_count=nodes, steps=8, topology="random_connected",
                                seed=919, scale_invariant_field=True)
        positions = benchmark._node_positions(nodes, "random_connected")
        outputs.append(benchmark._generate_field_components(cfg, positions, seed=cfg.seed))
    _, centers20, amplitudes20, backgrounds20 = outputs[0]
    for _, centers, amplitudes, backgrounds in outputs[1:]:
        assert np.array_equal(centers, centers20)
        assert np.array_equal(amplitudes, amplitudes20)
        assert np.array_equal(backgrounds[:, :20], backgrounds20)


def test_default_field_mode_retains_legacy_rng_order():
    cfg = CausalFieldConfig(node_count=20, steps=5, topology="ring", seed=313)
    positions = benchmark._node_positions(20, "ring")
    actual = benchmark._generate_field(cfg, positions, seed=cfg.seed)
    legacy = benchmark._generate_legacy_field(cfg, positions, seed=cfg.seed)
    assert all(np.array_equal(left, right) for left, right in zip(actual, legacy, strict=True))


def test_frozen_matrix_has_60_paired_cells_and_connected_topologies():
    cfg = config(); cells = matrix_cells(cfg); readiness = topology_readiness(cfg)
    assert len(cells) == 2 * 5 * 2 * 3 == 60
    assert len(readiness) == 2 * 2 * 3
    assert {(row["node_count"], row["topology"]) for row in readiness} == {
        (50, "random_connected"), (50, "ring"),
        (100, "random_connected"), (100, "ring")}
    assert all(row["sink_candidate_counts"]["0"] == 1 for row in readiness)
    assert all(row["sink_candidate_counts"]["3"] <= 53 for row in readiness)


def test_large_scale_real_network_smoke_retains_full_accounting():
    cfg = CausalFieldConfig(
        node_count=50, steps=4, horizon=3, topology="random_connected",
        seed=211, topology_seed=5211, transport_seed=8211, keyed_transport=True,
        drop_probability=.08, max_retries=2)
    result = run_causal_field_benchmark(cfg)
    assert set(result["summary"]) == set(BASELINE_POLICIES)
    for row in result["summary"].values():
        assert set(NETWORK_KEYS).issubset(row["network"])
        assert row["network"]["packet_attempts"] >= row["network"]["logical_packets"]
        assert row["network"]["latency_p99_us"] <= row["network"]["latency_max_us"]
    json.dumps(result, allow_nan=False)


def test_adaptive_static_is_fit_and_selected_within_each_actual_horizon():
    cfg = CausalFieldConfig(
        node_count=50, steps=8, horizon="adaptive", topology="ring",
        seed=223, topology_seed=5221, transport_seed=8221, keyed_transport=True,
        scale_invariant_field=True, drop_probability=0.0)
    result = run_causal_field_benchmark(cfg, policies=("best_static",))
    assert set(result["selected_static_nodes"]) == {"0", "1", "2", "3"}
    simulator = CausalMeshSimulator(node_count=50, topology="ring", seed=5221)
    raw = result["raw"]["best_static"]
    for selected, hops, statuses in zip(
            raw["selected_nodes"], raw["selected_hops"], raw["route_statuses"], strict=True):
        candidates = simulator.nodes_within_hops(0, hops)
        assert len(selected) == min(cfg.report_budget, len(candidates))
        assert set(selected).issubset(candidates)
        assert "outside_horizon" not in statuses


def test_nonadaptive_static_retains_single_list_shape():
    cfg = CausalFieldConfig(node_count=20, steps=3, horizon=2, topology="ring", seed=227)
    result = run_causal_field_benchmark(cfg, policies=("best_static",))
    assert isinstance(result["selected_static_nodes"], list)


def test_exact_k2_combinations_are_streamed_not_materialized():
    selection = inspect.getsource(benchmark._select_nodes)
    static_fit = inspect.getsource(benchmark._select_static_nodes)
    assert "tuple(combinations" not in selection
    assert "tuple(combinations" not in static_fit


def test_large_scale_runner_dry_run_is_read_only():
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts/run_causal_field_large_scale_matrix.py"),
        "--contract", str(CONTRACT), "--dry-run"], cwd=ROOT, check=True,
        capture_output=True, text=True)
    payload = json.loads(completed.stdout)
    assert payload["ready"] and payload["matrix_cells"] == 60
    assert payload["policies"] == list(BASELINE_POLICIES)
    assert not payload["writes_output"] and not payload["scientific_run"]
