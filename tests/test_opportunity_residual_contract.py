from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.train.opportunity_residual_contract import (
    _output_path,
    load_opportunity_residual_contract,
    opportunity_residual_plan,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "configs/experiments/opportunity_residual_selector_gate_v2.yaml"
CLI = ROOT / "scripts/run_opportunity_residual_gate.py"


def test_pending_plan_is_deterministic_and_not_ready() -> None:
    contract, provenance = load_opportunity_residual_contract(CONTRACT)
    first = opportunity_residual_plan(contract, provenance)
    second = opportunity_residual_plan(contract, provenance)
    assert first == second
    assert first["ready_to_execute"] is False
    assert first["archive_members_opened"] is False
    assert first["authorized_subjects"] == [1, 2]
    assert first["s3_reused"] is False
    assert first["s4_opened"] is False
    assert first["held_out_test_consulted"] is False


def test_cli_prints_identical_write_free_pending_plans() -> None:
    first = subprocess.run([sys.executable, str(CLI)], check=True, capture_output=True, text=True)
    second = subprocess.run([sys.executable, str(CLI)], check=True, capture_output=True, text=True)
    assert first.stdout == second.stdout
    assert '"archive_members_opened": false' in first.stdout
    assert '"ready_to_execute": false' in first.stdout


def test_contract_rejects_drift_and_output_escape(tmp_path: Path) -> None:
    contract, provenance = load_opportunity_residual_contract(CONTRACT)
    changed = dict(contract)
    changed["gate"] = dict(contract["gate"], min_learned_relative_gain=0.0)
    with pytest.raises(ValueError, match="changed after validation"):
        opportunity_residual_plan(changed, provenance)
    escaped = dict(contract)
    escaped["output"] = {"result": "runs/opportunity/_exploratory/../escape.json"}
    with pytest.raises(ValueError):
        opportunity_residual_plan(escaped, provenance)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("gate", "min_learned_relative_gain", 0.0),
        ("authorization", "v1_report_sha256", "0" * 64),
        ("selector", "pair_bias_formula", "post_hoc"),
        ("budget", "communication_equal_to_v1", False),
        ("__top__", "on_failure", "accept_everything"),
    ],
)
def test_reloading_modified_contract_is_rejected(
    tmp_path: Path, section: str, key: str, value: object
) -> None:
    data = yaml.safe_load(CONTRACT.read_bytes())
    if section == "__top__":
        data[key] = value
    else:
        data[section][key] = value
    changed = tmp_path / CONTRACT.name
    changed.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError):
        load_opportunity_residual_contract(changed)


def test_source_snapshot_contains_numeric_run_and_residual_dependencies() -> None:
    contract, provenance = load_opportunity_residual_contract(CONTRACT)
    plan = opportunity_residual_plan(contract, provenance)
    paths = {row["path"] for row in plan["source_snapshot"]["files"]}
    assert "src/autorole/train/opportunity_information_run.py" in paths
    assert "src/autorole/train/opportunity_residual_gate.py" in paths
    assert "scripts/run_opportunity_residual_gate.py" in paths
    assert plan["ready_to_execute"] is False
    assert plan["output"] == "runs/opportunity/_exploratory/opportunity_residual_selector_gate_v2.json"
    assert plan["upstream"]["archive"]["size_bytes"] == 306636009
    assert plan["upstream"]["archive"]["sha256"].startswith("3df913b5")


def test_frozen_scientific_controls_are_present_and_exact() -> None:
    contract, _ = load_opportunity_residual_contract(CONTRACT)
    assert contract["split"]["inner_fit_group_count"] == 8
    assert contract["selector"]["pair_bias_shape"] == [5, 6]
    assert contract["selector"]["pair_bias_constants_per_outer_fold"] == 30
    assert contract["selector"]["pair_bias_forbidden_sources"] == [
        "outer_held_values", "outer_held_labels", "outer_held_decoder",
        "all_twelve_group_weights", "s3", "s4", "test",
    ]
    assert contract["budget"]["candidates_per_target"] == 4
    assert contract["budget"]["selected_payload_reporters_k"] == 2
    assert contract["budget"]["target_pair_edges_evaluated_per_window"] == 6
    assert contract["schedule_temporal_shift"]["seed"] == 73
    assert contract["schedule_temporal_shift"]["replicates"] == 256
    assert contract["on_failure"] == "reject_static_anchored_additive_residual_v2_family"


def test_absolute_parent_and_actual_symlink_escape_are_rejected(tmp_path: Path) -> None:
    contract, _ = load_opportunity_residual_contract(CONTRACT)
    absolute = dict(contract, output={"result": str(tmp_path / "absolute.json")})
    with pytest.raises(ValueError, match="escapes"):
        _output_path(absolute, ROOT)
    traversal = dict(contract, output={"result": "runs/opportunity/_exploratory/../../escape.json"})
    with pytest.raises(ValueError, match="escapes"):
        _output_path(traversal, ROOT)
    outside = tmp_path / "outside"
    outside.mkdir()
    link = ROOT / "runs/opportunity/_exploratory/residual-link-test"
    link.symlink_to(outside, target_is_directory=True)
    try:
        linked = dict(contract, output={"result": "runs/opportunity/_exploratory/residual-link-test/result.json"})
        with pytest.raises(ValueError, match="symlink|escapes"):
            _output_path(linked, ROOT)
    finally:
        link.unlink()
