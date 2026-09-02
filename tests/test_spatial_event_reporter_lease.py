from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_reporter_lease import (
    LEASE_ARMS,
    fit_reporter_cadence,
    run_reporter_lease_pilot,
    validate_reporter_lease_config,
)
from autorole.data.spatial_event_task import PreparedSpatialSource


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/spatial_event_reporter_lease_pilot.yaml"
BASE_PATH = ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml"
PARENT_PATH = ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_spatial/spatial_event_reporter_lease_pilot_v1.json"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
BASE = yaml.safe_load(BASE_PATH.read_text())
PARENT = yaml.safe_load(PARENT_PATH.read_text())


def _source() -> PreparedSpatialSource:
    nodes, steps = 41, 80
    coords = np.random.default_rng(10).normal(size=(nodes, 2)) * 20.0
    background = np.zeros((steps, nodes), dtype=np.float64)
    background[:, ::5] = 0.3
    return PreparedSpatialSource(
        source_id="freiburg_weather", channel="Ta_deg_C",
        node_ids=tuple(f"node-{node}" for node in range(nodes)),
        source_node_indices=tuple(range(nodes)), coords_xy=coords,
        native_background=background, resampled_background=background.copy(),
        availability=np.ones((steps, nodes), dtype=bool),
        train_pair_availability_rate=np.ones(nodes),
        train_innovation_pools=tuple(
            np.asarray((-1.0, 0.0, 1.0), dtype=np.float64) for _ in range(nodes)
        ),
        validation_steps=np.arange(steps), sigma_m=12.0,
        calibration={"fixture": True}, native_change={"admission_eligible": False},
    )


@pytest.fixture(scope="module")
def fitted() -> dict:
    return fit_reporter_cadence(_source(), CONFIG, BASE, PARENT)


@pytest.fixture(scope="module")
def matrix() -> dict:
    return run_reporter_lease_pilot(_source(), CONFIG, BASE, PARENT)


def test_config_freezes_fit_validation_and_claim_boundaries() -> None:
    config = validate_reporter_lease_config(CONFIG)
    assert hashlib.sha256(BASE_PATH.read_bytes()).hexdigest() == config["base_pilot"]["sha256"]
    assert config["cadence_fit"]["event_seeds"] == PARENT["event_process"]["fit_seeds"]
    assert config["validation"]["event_seeds"] == PARENT["event_process"]["validation_seeds"]
    assert config["validation"]["selected_cadence_is_frozen_before_validation"]
    assert config["boundaries"]["fixed_cadence_value_is_not_autonomous_role_intelligence"]
    assert not config["boundaries"]["measured_radio_or_energy"]
    changed = copy.deepcopy(config)
    changed["arms"]["candidate"] = "outcome_selected_cadence"
    with pytest.raises(ValueError, match="arm roster"):
        validate_reporter_lease_config(changed)


def test_fit_selects_only_from_three_fit_tapes_and_strongest_whole_reference(fitted: dict) -> None:
    assert fitted["selected_cadence"] == 4
    assert fitted["validation_outcomes_used"] is False
    assert len(fitted["fit_rows"]) == 3 * 3 * 3
    assert {row["reference_arm"] for row in fitted["fit_rows"]} <= {
        "static_fit", "round_robin",
    }
    for row in fitted["fit_rows"]:
        assert row["reference_loss"] == min(row["static_loss"], row["round_robin_loss"])
        if not row["cadence_1_opportunity_positive"]:
            assert row["task_gain_retained"] == -1.0
    assert [row["cadence"] for row in fitted["candidate_rows"]] == [2, 4, 8]


def test_fit_is_invariant_to_validation_background_and_missingness(fitted: dict) -> None:
    source = _source()
    poisoned = replace(
        source,
        native_background=np.random.default_rng(99).normal(
            size=source.native_background.shape
        ) * 1e6,
        availability=np.zeros_like(source.availability),
    )
    assert fit_reporter_cadence(poisoned, CONFIG, BASE, PARENT) == fitted


def test_validation_matrix_is_complete_paired_and_uses_unique_effective_cells(matrix: dict) -> None:
    assert matrix["test_partition_used"] is False
    assert matrix["selected_cadence"] == 4
    assert len(matrix["cases"]) == 3 * 5 * 2 * len(LEASE_ARMS)
    assert len(matrix["gate"]["comparison_rows"]) == 30
    assert len(matrix["gate"]["primary_seed_rows"]) == 5
    assert len(matrix["graph_layers"]) == 3
    assert all(len(row["coordinate_sha256"]) == 64 for row in matrix["graph_layers"])
    assert {row["arm"] for row in matrix["cases"]} == set(LEASE_ARMS)
    assert {row["active_target_steps"] for row in matrix["cases"]} == {16}
    assert {
        (row["density"], row["budget_id"], row["budget_k"])
        for row in matrix["cases"]
    } == {
        ("native_full", "fixed_k_4", 4),
        ("native_full", "fixed_fraction_20pct", 8),
        ("geometry_farthest_half", "fixed_k_4", 4),
    }
    grouped: dict[tuple, set[str]] = {}
    for row in matrix["cases"]:
        key = row["density"], row["budget_id"], row["event_seed"], row["transport_profile"]
        grouped.setdefault(key, set()).add(row["arm"])
    assert len(grouped) == 30
    assert all(arms == set(LEASE_ARMS) for arms in grouped.values())


def test_gate_retention_is_fail_closed_without_positive_cadence_one_opportunity(
    matrix: dict,
) -> None:
    comparisons = matrix["gate"]["comparison_rows"]
    for row in comparisons:
        if not row["cadence_1_opportunity_positive"]:
            assert row["cadence_1_gain_retained"] == -1.0
    assert matrix["gate"]["decision"] in {
        "GO_PERSISTENT_REPORTER_LEASE",
        "REJECT_FIXED_CADENCE_RESEARCH_EVENT_TRIGGERED_WAKE",
    }


def test_cli_dry_run_is_nonwriting() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_reporter_lease.py"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert '"scientific_run": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
    assert '"validation_cells": 30' in completed.stdout
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
