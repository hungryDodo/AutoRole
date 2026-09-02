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

from autorole.data.spatial_event_task import PreparedSpatialSource
from autorole.data.spatial_event_triggered_config import (
    TRIGGER_ARMS,
    validate_event_triggered_config,
)
from autorole.data.spatial_event_triggered_fit import fit_event_trigger_delta
from autorole.data.spatial_event_triggered_gate import evaluate_event_triggered_gate
from autorole.data.spatial_event_triggered_pilot import run_event_triggered_pilot


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/spatial_event_triggered_renewal_pilot.yaml"
PHASE_PATH = ROOT / "configs/tasks/spatial_event_reporter_lease_phase_pilot.yaml"
LEASE_PATH = ROOT / "configs/tasks/spatial_event_reporter_lease_pilot.yaml"
BASE_PATH = ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml"
PARENT_PATH = ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_spatial/spatial_event_triggered_renewal_pilot_v1.json"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
PHASE = yaml.safe_load(PHASE_PATH.read_text())
LEASE = yaml.safe_load(LEASE_PATH.read_text())
BASE = yaml.safe_load(BASE_PATH.read_text())
PARENT = yaml.safe_load(PARENT_PATH.read_text())


def _source() -> PreparedSpatialSource:
    nodes, steps = 41, 80
    coords = np.random.default_rng(10).normal(size=(nodes, 2)) * 20.0
    background = np.zeros((steps, nodes), dtype=np.float64)
    background[:, ::5] = 0.3
    return PreparedSpatialSource(
        source_id="freiburg_weather",
        channel="Ta_deg_C",
        node_ids=tuple(f"node-{node}" for node in range(nodes)),
        source_node_indices=tuple(range(nodes)),
        coords_xy=coords,
        native_background=background,
        resampled_background=background.copy(),
        availability=np.ones((steps, nodes), dtype=bool),
        train_pair_availability_rate=np.ones(nodes),
        train_innovation_pools=tuple(
            np.asarray((-1.0, 0.0, 1.0), dtype=np.float64) for _ in range(nodes)
        ),
        validation_steps=np.arange(steps),
        sigma_m=12.0,
        calibration={"fixture": True},
        native_change={"admission_eligible": False},
    )


@pytest.fixture(scope="module")
def fitted() -> dict:
    return fit_event_trigger_delta(_source(), CONFIG, BASE, PARENT)


@pytest.fixture(scope="module")
def matrix() -> dict:
    return run_event_triggered_pilot(_source(), CONFIG, PHASE, LEASE, BASE, PARENT)


def test_config_freezes_parent_fit_validation_controls_and_boundaries() -> None:
    config = validate_event_triggered_config(CONFIG)
    assert hashlib.sha256(PHASE_PATH.read_bytes()).hexdigest() == (
        config["parent_phase_audit"]["config_sha256"]
    )
    assert config["fit"]["phase_offsets"] == list(range(8))
    assert config["validation"]["phase_offsets"] == list(range(8))
    assert config["arms"]["roster"] == list(TRIGGER_ARMS)
    assert config["gate"]["minimum_task_gain_vs_best_fixed_8_control"] == 0.05
    assert config["boundaries"]["consumed_validation_replay"]
    changed = copy.deepcopy(config)
    changed["local_trigger"]["forbidden"].remove("future_value")
    with pytest.raises(ValueError, match="information cut"):
        validate_event_triggered_config(changed)


def test_fit_selects_largest_eligible_delta_without_validation(fitted: dict) -> None:
    assert fitted["selected_delta_code"] == 32
    assert fitted["validation_outcomes_used"] is False
    assert len(fitted["fit_rows"]) == 3 * 8 * 3 * 4
    assert [row["delta_code"] for row in fitted["candidate_rows"]] == [8, 16, 32, 64]
    assert [row["passing_fit_phases"] for row in fitted["candidate_rows"]] == [8, 8, 8, 0]
    assert all(len(row["phase_rows"]) == 8 for row in fitted["candidate_rows"])


def test_fit_is_invariant_to_validation_background_and_missingness(fitted: dict) -> None:
    source = _source()
    poisoned = replace(
        source,
        native_background=np.random.default_rng(99).normal(
            size=source.native_background.shape
        )
        * 1e6,
        availability=np.zeros_like(source.availability),
    )
    assert fit_event_trigger_delta(poisoned, CONFIG, BASE, PARENT) == fitted


def test_validation_matrix_is_complete_and_paired(matrix: dict) -> None:
    assert matrix["selected_delta_code"] == 32
    assert matrix["test_partition_used"] is False
    assert len(matrix["cases"]) == 120 * len(TRIGGER_ARMS)
    assert len(matrix["gate"]["comparison_rows"]) == 120
    assert len(matrix["gate"]["phase_rows"]) == 8
    assert {row["arm"] for row in matrix["cases"]} == set(TRIGGER_ARMS)
    grouped: dict[tuple, dict[str, dict]] = {}
    for row in matrix["cases"]:
        key = row["phase_offset"], row["density"], row["budget_id"], row["event_seed"]
        grouped.setdefault(key, {})[row["arm"]] = row
    assert len(grouped) == 120
    for arms in grouped.values():
        assert set(arms) == set(TRIGGER_ARMS)
        candidate = arms["event_triggered_persistent"]
        for name in ("event_triggered_reset_state", "event_triggered_wrong_coordinate"):
            assert arms[name]["shared_trigger_trace_sha256"] == (
                candidate["shared_trigger_trace_sha256"]
            )
            assert arms[name]["uplink_transport_work"] == candidate["uplink_transport_work"]
            assert arms[name]["uplink_per_node_transport_work_sha256"] == (
                candidate["uplink_per_node_transport_work_sha256"]
            )
        assert len({row["active_target_steps"] for row in arms.values()}) == 1


def test_gate_is_whole_arm_full_roster_and_fail_closed(matrix: dict) -> None:
    gate = matrix["gate"]
    assert gate["total_comparison_cells"] == 120
    assert gate["required_passing_phases"] == 7
    assert gate["decision"] in {
        "GO_EVENT_TRIGGERED_PERSISTENT_CONTROLLER",
        "GO_EVENT_TRIGGERED_DIRECT_DROP_PERSISTENT_STATE_CLAIM",
        "REJECT_EVENT_TRIGGERED_RENEWAL_COMPARE_DISTRIBUTED_WAKE",
    }
    poisoned = copy.deepcopy(matrix["cases"])
    target = next(row for row in poisoned if row["arm"] == "event_triggered_reset_state")
    target["shared_trigger_trace_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="exact uplink"):
        evaluate_event_triggered_gate(poisoned, CONFIG)
    shortened = copy.deepcopy(matrix["cases"])
    shortened[0]["active_target_steps"] -= 1
    with pytest.raises(ValueError, match="denominators"):
        evaluate_event_triggered_gate(shortened, CONFIG)


def test_cli_dry_run_is_nonwriting() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_triggered_renewal.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert '"scientific_run": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
    assert '"validation_case_groups": 120' in completed.stdout
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
