from __future__ import annotations

import copy
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_finite_hop import (
    ALL_ARMS,
    run_finite_hop_pilot,
    validate_finite_hop_config,
)
from autorole.data.spatial_event_network import build_geometry_tree
from autorole.data.spatial_event_protocols import one_byte_scores, run_protocol
from autorole.data.spatial_event_task import PreparedSpatialSource


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml"
PARENT_PATH = ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml"
OUTPUT = ROOT / "outputs/p1r_spatial/spatial_event_finite_hop_pilot_v1.json"
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())
PARENT = yaml.safe_load(PARENT_PATH.read_text())


def _source(steps: int = 80, nodes: int = 12) -> PreparedSpatialSource:
    x = np.tile(np.arange(4, dtype=np.float64), 3)[:nodes]
    y = np.repeat(np.arange(3, dtype=np.float64), 4)[:nodes]
    coords = np.column_stack((x, y)) * 10.0
    availability = np.ones((steps, nodes), dtype=bool)
    background = np.zeros((steps, nodes), dtype=np.float64)
    background[:, ::3] = 0.2
    pools = tuple(np.asarray([-0.5, 0.0, 0.5]) for _ in range(nodes))
    return PreparedSpatialSource(
        source_id="freiburg_weather", channel="Ta_deg_C",
        node_ids=tuple(f"node-{node}" for node in range(nodes)),
        source_node_indices=tuple(range(nodes)), coords_xy=coords,
        native_background=background, resampled_background=background.copy(),
        availability=availability, train_pair_availability_rate=np.ones(nodes),
        train_innovation_pools=pools, validation_steps=np.arange(steps), sigma_m=12.0,
        calibration={"fixture": True}, native_change={"admission_eligible": False},
    )


def test_config_freezes_consumed_validation_and_nonmeasured_boundaries() -> None:
    config = validate_finite_hop_config(CONFIG)
    assert config["parent_task"]["test_partition_used"] is False
    assert config["pilot_matrix"]["event_seeds"] == PARENT["event_process"]["validation_seeds"]
    assert config["graph_layers"]["radio_semantics"].startswith("geometry_proxy")
    assert config["boundaries"]["measured_radio_or_energy"] is False
    assert config["boundaries"]["exact_tree_topk_and_tag_style_aggregation_are_prior_art_controls"]
    changed = copy.deepcopy(config)
    changed["gate"]["minimum_task_gain_vs_whole_static_reference"] = 0.0
    with pytest.raises(ValueError, match="gate"):
        validate_finite_hop_config(changed)


def test_small_matrix_has_complete_arms_denominators_and_graph_layers() -> None:
    result = run_finite_hop_pilot(_source(), CONFIG, PARENT)
    assert result["test_partition_used"] is False
    assert len(result["cases"]) == 2 * 2 * 2 * 5 * len(ALL_ARMS)
    assert result["gate"]["case_count"] == 40
    assert {row["arm"] for row in result["cases"]} == set(ALL_ARMS)
    assert {row["active_target_steps"] for row in result["cases"]} == {16}
    assert len(result["graph_layers"]) == 2
    for graph in result["graph_layers"]:
        assert graph["maximum_tree_hops"] <= 3
        assert len({graph["coordinate_sha256"], graph["radio_graph_sha256"], graph["data_tree_sha256"]}) == 3


def test_no_loss_exact_tree_topk_matches_individual_topk_actions() -> None:
    result = run_finite_hop_pilot(_source(), CONFIG, PARENT)
    rows = [row for row in result["cases"] if row["transport_profile"] == "no_loss"]
    grouped = {}
    for row in rows:
        key = row["density"], row["budget_id"], row["event_seed"]
        grouped.setdefault(key, {})[row["arm"]] = row
    for arms in grouped.values():
        assert arms["exact_tree_topk"]["action_sha256"] == arms["routed_individual_topk"]["action_sha256"]
        assert arms["exact_tree_topk"]["mean_loss"] == arms["routed_individual_topk"]["mean_loss"]


def test_tree_moment_reduces_full_frames_on_a_multihop_all_alert_fixture() -> None:
    coords = np.column_stack((np.arange(20, dtype=float), np.sin(np.arange(20)) * 0.1))
    tree = build_geometry_tree(coords, neighbors=2, maximum_hops=12)
    codes = np.full((8, 20), 180, dtype=np.uint8)
    kwargs = dict(
        codes=codes, tree=tree, coords=coords, k=4, static=(0, 1, 2, 3),
        sentinels=(0, 5, 10), trigger_code=51,
        transport_config=CONFIG["transport"],
        loss_config=CONFIG["transport"]["profiles"]["no_loss"], seed=303,
    )
    routed = run_protocol("routed_individual_tracker", **kwargs)
    moment = run_protocol("spatial_moment_tree", **kwargs)
    routed_bytes = routed.work["totals"]["tx_frame_bytes"] + routed.work["totals"]["rx_frame_bytes"]
    moment_bytes = moment.work["totals"]["tx_frame_bytes"] + moment.work["totals"]["rx_frame_bytes"]
    assert moment_bytes < routed_bytes
    assert moment.rich_sensing_requests == routed.rich_sensing_requests


def test_target_step_score_cannot_backfill_the_previous_decision() -> None:
    coords = _source(nodes=12).coords_xy
    tree = build_geometry_tree(coords, neighbors=5, maximum_hops=3)
    scores = np.zeros((10, 12), dtype=np.float64)
    scores[2, 9] = 8.0
    codes = one_byte_scores(scores, np.ones_like(scores, dtype=bool))
    common = dict(
        tree=tree, coords=coords, k=4, static=(0, 1, 2, 3), sentinels=(0, 1),
        trigger_code=51, transport_config=CONFIG["transport"],
        loss_config=CONFIG["transport"]["profiles"]["no_loss"], seed=44,
    )
    first = run_protocol("spatial_moment_tree", codes, **common)
    poisoned = codes.copy()
    poisoned[3, 11] = 254
    second = run_protocol("spatial_moment_tree", poisoned, **common)
    assert first.requested_actions[:3] == second.requested_actions[:3]
    assert first.requested_actions[3:] != second.requested_actions[3:]


def test_wrong_coordinate_transport_pairs_uplink_but_cannot_change_payload_size() -> None:
    coords = _source(nodes=12).coords_xy
    tree = build_geometry_tree(coords, neighbors=5, maximum_hops=3)
    codes = np.full((8, 12), 140, dtype=np.uint8)
    common = dict(
        codes=codes, tree=tree, coords=coords, k=4, static=(0, 1, 2, 3),
        sentinels=(0, 1), trigger_code=51, transport_config=CONFIG["transport"],
        loss_config=CONFIG["transport"]["profiles"]["synthetic_stress"], seed=55,
    )
    native = run_protocol("spatial_moment_tree", **common)
    wrong = run_protocol(
        "wrong_coordinate_moment_tree", **common,
        wrong_coordinate_permutation=np.arange(11, -1, -1),
    )
    for field in ("origin_payload_bytes", "data_frame_bytes", "attempts", "retries"):
        assert native.work["totals"][field] == wrong.work["totals"][field]


def test_reporter_lease_holds_actions_and_amortizes_both_protocol_phases() -> None:
    coords = _source(nodes=12).coords_xy
    tree = build_geometry_tree(coords, neighbors=5, maximum_hops=3)
    scores = np.zeros((17, 12), dtype=np.float64)
    scores[:, 8:12] = 7.0
    codes = one_byte_scores(scores, np.ones_like(scores, dtype=bool))
    common = dict(
        arm="spatial_moment_tree", codes=codes, tree=tree, coords=coords,
        k=4, static=(0, 1, 2, 3), sentinels=(0, 1), trigger_code=51,
        transport_config=CONFIG["transport"],
        loss_config=CONFIG["transport"]["profiles"]["no_loss"], seed=77,
    )
    direct = run_protocol(cadence=1, **common)
    assert direct == run_protocol(**common)
    leased = run_protocol(cadence=4, **common)
    assert all(
        len(set(leased.requested_actions[start : start + 4])) == 1
        for start in range(0, len(leased.requested_actions), 4)
    )
    assert leased.rich_sensing_requests == direct.rich_sensing_requests
    assert leased.rich_sensing_realized == direct.rich_sensing_realized
    for phase in ("uplink_work", "assignment_work"):
        assert getattr(leased, phase)["totals"]["tx_frame_bytes"] < (
            getattr(direct, phase)["totals"]["tx_frame_bytes"]
        )


def test_reporter_lease_replaces_instead_of_resurrecting_a_prior_realized_set() -> None:
    coords = np.random.default_rng(10).normal(size=(12, 2)) * 20.0
    tree = build_geometry_tree(coords, neighbors=5, maximum_hops=3)
    scores = np.zeros((13, 12), dtype=np.float64)
    scores[:, 8:12] = 7.0
    loss = {
        "good_drop_probability": 0.45, "bad_drop_probability": 0.45,
        "good_to_bad_probability": 0.0, "bad_to_good_probability": 1.0,
        "initial_bad": False,
    }
    result = run_protocol(
        "spatial_moment_tree", one_byte_scores(scores, np.ones_like(scores, dtype=bool)),
        tree, coords, k=4, static=(0, 1, 2, 3), sentinels=(0, 1), trigger_code=51,
        transport_config=CONFIG["transport"], loss_config=loss, seed=5, cadence=4,
    )
    assert result.realized_actions[:4] == (result.realized_actions[0],) * 4
    assert result.realized_actions[4:8] == (result.realized_actions[4],) * 4
    assert result.realized_actions[0] != result.realized_actions[4]
    assert set(result.realized_actions[0]) - set(result.realized_actions[4])


def test_cli_dry_run_is_nonwriting() -> None:
    before = OUTPUT.read_bytes() if OUTPUT.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_finite_hop.py"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert '"scientific_run": false' in completed.stdout
    assert '"writes_output": false' in completed.stdout
    assert (OUTPUT.read_bytes() if OUTPUT.exists() else None) == before
