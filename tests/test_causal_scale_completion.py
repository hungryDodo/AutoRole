from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.sim import causal_field_benchmark as benchmark
from autorole.sim.causal_field_benchmark import CausalFieldConfig
from autorole.sim.causal_scale_completion import (
    ScaleCompletionConfig, load_verified_parent, matrix_cells, topology_readiness,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/causal_field_n5_n10_n20_scale_completion_joined_n5_n100_exploration_v1.json"


def config():
    raw = json.loads(CONTRACT.read_text(encoding="utf-8"))["experiment"]
    for key in ("node_counts", "horizons", "topologies", "policies", "task_seeds",
                "topology_seeds", "transport_seeds"):
        raw[key] = tuple(raw[key])
    return ScaleCompletionConfig(**raw)


def test_completion_has_90_new_and_150_joined_cells():
    cfg = config(); cells = matrix_cells(cfg); readiness = topology_readiness(cfg)
    parent, parent_sha = load_verified_parent(cfg, ROOT)
    assert len(cells) == 3 * 5 * 2 * 3 == 90
    assert len(readiness) == 3 * 2 * 3
    assert parent["matrix_cells"] + len(cells) == 150
    assert parent_sha == cfg.parent_result_sha256
    assert {(row["node_count"], row["topology"]) for row in readiness} == {
        (nodes, topology) for nodes in (5, 10, 20)
        for topology in ("random_connected", "ring")}


def test_corrected_task_is_invariant_across_complete_n_roster():
    outputs = []
    for nodes in (5, 10, 20, 50, 100):
        cfg = CausalFieldConfig(node_count=nodes, steps=8, topology="random_connected",
                                seed=929, scale_invariant_field=True)
        positions = benchmark._node_positions(nodes, "random_connected")
        outputs.append(benchmark._generate_field_components(cfg, positions, seed=cfg.seed))
    _, centers5, amplitudes5, backgrounds5 = outputs[0]
    for _, centers, amplitudes, backgrounds in outputs[1:]:
        assert np.array_equal(centers, centers5)
        assert np.array_equal(amplitudes, amplitudes5)
        assert np.array_equal(backgrounds[:, :5], backgrounds5)


def test_parent_binding_fails_closed_on_hash_or_semantic_mutation():
    raw = config().__dict__.copy()
    raw["parent_result_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_parent(ScaleCompletionConfig(**raw), ROOT)
    raw = config().__dict__.copy(); raw["steps"] = 23
    with pytest.raises(ValueError, match="semantics changed"):
        ScaleCompletionConfig(**raw).validate()


def test_scale_completion_runner_dry_run_is_read_only():
    output = ROOT / config().output_json
    before = hashlib.sha256(output.read_bytes()).hexdigest() if output.exists() else None
    completed = subprocess.run([
        sys.executable, str(ROOT / "scripts/run_causal_field_scale_completion.py"),
        "--contract", str(CONTRACT), "--dry-run"], cwd=ROOT, check=True,
        capture_output=True, text=True)
    payload = json.loads(completed.stdout)
    assert payload["ready"] and payload["new_matrix_cells"] == 90
    assert payload["joined_matrix_cells"] == 150
    assert payload["node_counts_joined"] == [5, 10, 20, 50, 100]
    assert payload["parent_sha256"] == config().parent_result_sha256
    assert not payload["writes_output"] and not payload["scientific_run"]
    after = hashlib.sha256(output.read_bytes()).hexdigest() if output.exists() else None
    assert not payload["hardware"] and after == before
