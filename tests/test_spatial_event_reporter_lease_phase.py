from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_reporter_lease import run_reporter_lease_pilot
from autorole.data.spatial_event_reporter_lease_phase import (
    PHASE_ARMS,
    run_reporter_lease_phase_pilot,
    validate_reporter_lease_phase_config,
)
from autorole.data.spatial_event_task import PreparedSpatialSource


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/spatial_event_reporter_lease_phase_pilot.yaml"
LEASE_PATH = ROOT / "configs/tasks/spatial_event_reporter_lease_pilot.yaml"
BASE_PATH = ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml"
PARENT_PATH = ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_spatial/spatial_event_reporter_lease_phase_pilot_v1.json"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
LEASE = yaml.safe_load(LEASE_PATH.read_text())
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
def phase_matrix() -> dict:
    return run_reporter_lease_phase_pilot(_source(), CONFIG, LEASE, BASE, PARENT)


@pytest.fixture(scope="module")
def aligned_matrix() -> dict:
    return run_reporter_lease_pilot(_source(), LEASE, BASE, PARENT)


def test_phase_config_freezes_parent_result_offsets_and_no_refit() -> None:
    config = validate_reporter_lease_phase_config(CONFIG)
    assert hashlib.sha256(LEASE_PATH.read_bytes()).hexdigest() == (
        config["parent_lease"]["config_sha256"]
    )
    assert config["parent_lease"]["selected_cadence"] == 8
    assert config["phase_audit"]["offsets"] == list(range(8))
    assert config["phase_audit"]["refit_or_reselection_permitted"] is False
    assert config["boundaries"]["phase_shift_is_counterfactual"]
    changed = copy.deepcopy(config)
    changed["phase_audit"]["offsets"] = [0]
    with pytest.raises(ValueError, match="matrix"):
        validate_reporter_lease_phase_config(changed)


def test_phase_matrix_has_every_offset_seed_cell_and_arm(phase_matrix: dict) -> None:
    assert phase_matrix["phase_offsets"] == list(range(8))
    assert phase_matrix["selected_cadence"] == 8
    assert phase_matrix["refit_or_reselection_used"] is False
    assert phase_matrix["test_partition_used"] is False
    assert len(phase_matrix["cases"]) == 120 * len(PHASE_ARMS)
    assert len(phase_matrix["gate"]["comparison_rows"]) == 120
    assert len(phase_matrix["gate"]["phase_rows"]) == 8
    assert {row["arm"] for row in phase_matrix["cases"]} == set(PHASE_ARMS)
    grouped: dict[tuple, set[str]] = {}
    for row in phase_matrix["cases"]:
        key = row["phase_offset"], row["density"], row["budget_id"], row["event_seed"]
        grouped.setdefault(key, set()).add(row["arm"])
    assert len(grouped) == 120
    assert all(arms == set(PHASE_ARMS) for arms in grouped.values())
    assert len({row["active_target_steps"] for row in phase_matrix["cases"]}) == 1


def test_aligned_phase_reproduces_parent_cadence_independent_arm_rows(
    phase_matrix: dict, aligned_matrix: dict,
) -> None:
    # This compact fixture selects cadence four in the parent fit, while the
    # phase contract correctly freezes the real retained cadence at eight.
    # Only the three cadence-independent rows should therefore be identical.
    assert aligned_matrix["selected_cadence"] == 4
    phase_alias = {
        "static_fit": "static_fit",
        "round_robin": "round_robin",
        "cadence_1_spatial_moment_tree": "cadence_1_spatial_moment_tree",
    }
    parent_rows = {
        (row["density"], row["budget_id"], row["event_seed"], row["arm"]): row
        for row in aligned_matrix["cases"] if row["transport_profile"] == "no_loss"
    }
    for row in (
        item for item in phase_matrix["cases"]
        if item["phase_offset"] == 0 and item["arm"] in phase_alias
    ):
        parent = parent_rows[
            row["density"], row["budget_id"], row["event_seed"], phase_alias[row["arm"]]
        ]
        assert row["mean_loss"] == parent["mean_loss"]
        assert row["active_target_steps"] == parent["active_target_steps"]
        assert row["action_sha256"] == parent["action_sha256"]
        assert row["work"] == parent["work"]


def test_phase_gate_is_full_roster_and_fail_closed(phase_matrix: dict) -> None:
    gate = phase_matrix["gate"]
    assert gate["refit_or_reselection_used"] is False
    assert gate["total_comparison_cells"] == 120
    assert gate["required_passing_phases"] == 7
    assert gate["decision"] in {
        "GO_PHASE_ROBUST_FIXED_REPORTER_LEASE",
        "REJECT_PHASE_GENERAL_FIXED_LEASE_RESEARCH_EVENT_TRIGGERED_RENEWAL",
    }
    for row in gate["comparison_rows"]:
        if not row["cadence_1_opportunity_positive"]:
            assert row["cadence_1_gain_retained"] == -1.0
            assert not row["passed"]
    assert all(len(row["seed_rows"]) == 5 for row in gate["phase_rows"])


def test_cli_dry_run_is_nonwriting() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_reporter_lease_phase.py"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert '"scientific_run": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
    assert '"phase_offsets": 8' in completed.stdout
    assert '"refit_or_reselection": false' in completed.stdout
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
