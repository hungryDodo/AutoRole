from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.experiment.g2b_headroom_metric_contract import (
    CONTRACT_PATH,
    load_headroom_metric_contract,
    validate_headroom_metric_contract,
)


ROOT = Path(__file__).resolve().parents[1]


def _contract() -> dict[str, object]:
    return load_headroom_metric_contract()["contract"]


def test_design_is_non_executable_and_parent_bound() -> None:
    report = load_headroom_metric_contract()
    contract = report["contract"]
    assert report["execute_authorized"] is False
    assert report["ready_to_execute"] is False
    assert report["paper_eligible"] is False
    assert contract["parent"]["contract_id"] == "g2b_actor_observable_persistent_fault_v1"
    assert contract["execution"]["forbidden"] == [
        "simulator_rollout",
        "generator_materialization",
        "training",
        "evaluation",
        "result_write",
        "approval_create",
        "data",
        "hardware",
        "network",
    ]


def test_selected_geometry_route_is_deterministic_and_finite() -> None:
    route = _contract()["route_decision"]
    assert route["selected"] == "per_payload_inverse_polar_then_coordinate_mean"
    assert route["learned_decoder"] is False
    assert route["range_inverse"] == "sqrt(max(1/max(range_signal,0.25)-0.05,0))"
    assert route["coordinate_projection"] == "clip_each_axis_to_closed_unit_interval"
    assert route["per_payload_coordinate"] == "node_xy_plus_distance_times_cos_bearing_and_sin_bearing"
    assert route["fusion"] == "unweighted_arithmetic_mean_of_valid_h0_and_delivered_remote_estimates"
    assert route["missing_prediction_penalty"] == 2.0
    assert len(route["rejected_routes"]) == 2


def test_reference_and_candidate_are_exact_causal_protocols() -> None:
    policy = _contract()["policy"]
    reference = policy["reference"]
    candidate = policy["candidate"]
    paths = ["p24", "p34"]
    assert reference["data_routes"] == paths
    assert "data_route" not in reference
    assert reference["selection"] == "none_both_arms_retained"
    assert reference["comparison_rule"] == "candidate_must_pass_every_gate_against_each_reference_arm"
    assert reference["role_vectors_by_node"] == [[0.0] * 5] * 5
    assert reference["cadence"] == "every_step_same_arm_path"
    assert candidate["ewma_alpha"] == 0.125
    assert candidate["initial_edge_delivery_estimate"] == 0.98
    assert candidate["data_paths"] == paths
    assert candidate["selection"] == "maximize_cached_min_edge_ewma_times_cached_source_mask"
    assert candidate["tie_break"] == "canonical_path_table_order"
    assert candidate["fallback"] == "h0_node4_sense_and_fuse_only_when_all_path_scores_zero"
    assert policy["message_protocol"]["actor_timing"] == "actions_at_t_use_only_observations_completed_by_t_minus_1"
    assert policy["message_protocol"]["current_runtime_implementation_status"] == "requires_separate_implementation_child"


def test_task_recovery_and_cost_formulas_are_complete() -> None:
    contract = _contract()
    metric = contract["metric"]
    assert metric["task"]["normalizer"] == 2.0
    assert metric["task"]["per_step"] == "squared_euclidean_error_divided_by_2"
    assert metric["task"]["missing_prediction_loss"] == 1.0
    recovery = metric["recovery"]
    assert recovery["excess"] == "max(0,faulted_step_loss-minus-matched_no_fault_step_loss)"
    assert recovery["auc_rule"] == "arithmetic_mean_over_steps_64_through_255_inclusive"
    assert recovery["within_10_percent_persistence_steps"] == 8
    assert recovery["zero_baseline_rule"] == "threshold_equals_0_when_matched_no_fault_loss_equals_0"
    assert recovery["tail"] == "mean_faulted_loss_steps_192_through_255_divided_by_max(mean_matched_no_fault_same_steps,1e-12)"
    assert recovery["unrecovered"] == "no_8_consecutive_qualifying_steps_starting_in_64_through_248"
    cost = contract["cost"]
    assert len(cost["components"]) == 8
    assert cost["normalizer_fit"] == "separate_per_reference_arm_componentwise_mean_episode_total_over_same_96_preflight_episodes"
    assert cost["zero_normalizer_rule"] == "replace_exact_zero_with_one_raw_unit"
    assert cost["episode_scalar"] == "mean_of_8_component_total_divided_by_frozen_component_normalizer_for_comparison_reference_arm"
    assert cost["increase"] == "candidate_seed_macro_divided_by_same_reference_arm_seed_macro_minus_1"
    assert cost["maximum_increase"] == 0.02
    assert cost["action_projection"]["parent_rule"] == "lowest_cost_action_then_action_head_order"


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda c: c["execution"].update(execute_authorized=True), "execution"),
        (lambda c: c["parent"].update(contract_sha256="0" * 64), "parent"),
        (lambda c: c["route_decision"].update(learned_decoder=True), "decoder"),
        (lambda c: c["route_decision"].update(missing_prediction_penalty=1.0), "geometry"),
        (lambda c: c["policy"]["reference"].update(data_routes=["p24"]), "reference"),
        (lambda c: c["policy"]["reference"].update(selection="best_preflight_arm"), "reference"),
        (lambda c: c["policy"]["candidate"].update(ewma_alpha=0.25), "candidate"),
        (lambda c: c["policy"]["candidate"].update(uses_fault_labels=True), "candidate"),
        (lambda c: c["metric"]["task"].update(normalizer=1.0), "task"),
        (lambda c: c["metric"]["recovery"].update(auc_rule="trapezoid"), "recovery"),
        (lambda c: c["cost"].update(maximum_increase=0.03), "cost"),
        (lambda c: c["gate"].update(task_loss_relative_improvement_min=0.01), "gate"),
        (lambda c: c["schedule"].update(seeds=[101, 103]), "schedule"),
        (lambda c: c.update(paper_eligible=True), "paper"),
        (lambda c: c.update(extra=True), "schema"),
    ],
)
def test_semantic_tampering_fails_even_without_raw_hash_check(mutator, match) -> None:
    contract = deepcopy(_contract())
    mutator(contract)
    with pytest.raises(ValueError, match=match):
        validate_headroom_metric_contract(contract)


def test_bool_is_not_accepted_as_number() -> None:
    contract = deepcopy(_contract())
    contract["metric"]["recovery"]["within_10_percent_persistence_steps"] = True
    with pytest.raises(ValueError, match="recovery"):
        validate_headroom_metric_contract(contract)


def test_duplicate_keys_and_aliases_fail_closed(tmp_path: Path) -> None:
    raw = CONTRACT_PATH.read_text()
    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text(raw + "schema: duplicate\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_headroom_metric_contract(duplicate, require_canonical_path=False, require_expected_sha=False)
    alias = tmp_path / "alias.yaml"
    alias.write_text("schema: &x value\ncontract_id: *x\n")
    with pytest.raises(ValueError, match="alias"):
        load_headroom_metric_contract(alias, require_canonical_path=False, require_expected_sha=False)


def test_source_closure_is_exact_and_all_hashes_match() -> None:
    report = load_headroom_metric_contract()
    closure = report["source_closure"]
    assert [row["path"] for row in closure] == [
        "configs/experiments/g2b_actor_observable_persistent_fault_v1.yaml",
        "src/autorole/experiment/g2b_persistent_fault_contract.py",
        "src/autorole/experiment/g2b_persistent_fault_simulator.py",
        "src/autorole/experiment/g2b_persistent_fault_simulator_geometry.py",
        "src/autorole/experiment/g2b_persistent_fault_simulator_ledger.py",
        "src/autorole/experiment/g2b_persistent_fault_simulator_runtime.py",
    ]
    assert all(row["matches"] is True for row in closure)


def test_cli_is_deterministic_write_free_and_has_no_execute_surface() -> None:
    command = [sys.executable, "scripts/g2b_headroom_metric_contract_validate.py"]
    before = subprocess.run(
        ["git", "status", "--porcelain=v2", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    first = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    second = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
    after = subprocess.run(
        ["git", "status", "--porcelain=v2", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert first.stdout == second.stdout
    assert json.loads(first.stdout)["execute_authorized"] is False
    assert before == after
    rejected = subprocess.run(command + ["--execute"], cwd=ROOT, capture_output=True, text=True)
    assert rejected.returncode != 0
    assert "unrecognized arguments" in rejected.stderr


def test_contract_file_is_strict_yaml_mapping() -> None:
    value = yaml.safe_load(CONTRACT_PATH.read_text())
    assert isinstance(value, dict)
