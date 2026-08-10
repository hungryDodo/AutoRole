from __future__ import annotations

from pathlib import Path

import pytest

import autorole.train.opportunity_residual_run as runner


def _plan(tmp_path: Path) -> dict:
    return {
        "schema": "autorole.opportunity-residual-selector-plan.v2",
        "ready_to_execute": True,
        "authorized_subjects": [1, 2],
        "output": str(tmp_path / "result.json"),
        "source_snapshot": {"sha256": "a" * 64},
        "s3_reused": False,
        "s4_opened": False,
        "held_out_test_consulted": False,
        "archive_members_opened": False,
    }


def _unbound() -> dict:
    return {
        "schema": "autorole.opportunity-residual-selector-result.unbound.v2",
        "evidence_scope": "in_memory_s1_s2_nested_oof_unbound_v2",
        "unbound_outcome": "FAIL",
        "unbound_scope_action": "reject_static_anchored_additive_residual_v2_family",
        "checks": {"all": False},
        "scientific_flags": {
            "s3_or_s4_opened": False,
            "validation_subject_s3_reused": False,
            "held_out_test_consulted": False,
        },
    }


def test_execute_uses_one_train_design_load_and_publishes_bound_result(monkeypatch, tmp_path):
    plan = _plan(tmp_path)
    calls = []
    plans = iter((plan, plan))
    monkeypatch.setattr(runner, "opportunity_residual_plan", lambda *args: next(plans))
    monkeypatch.setattr(runner, "load_opportunity_gate_data", lambda **kwargs: calls.append(kwargs) or "S1S2")
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    monkeypatch.setattr(runner, "run_opportunity_residual_gate", lambda data: _unbound())
    contract = {"on_failure": "reject_static_anchored_additive_residual_v2_family"}
    result = runner.execute_opportunity_residual_gate(contract, {}, expected_source_snapshot_sha256="a" * 64)
    assert result["decision"] == "reject_static_anchored_additive_residual_v2_family"
    assert calls == [{"phase": "train_design"}]
    assert result["execution_binding"]["s3_reused"] is False
    assert (tmp_path / "result.json").exists()


def test_execute_rejects_existing_result_and_lease(monkeypatch, tmp_path):
    plan = _plan(tmp_path)
    monkeypatch.setattr(runner, "opportunity_residual_plan", lambda *args: plan)
    output = tmp_path / "result.json"
    output.write_text("existing")
    with pytest.raises(ValueError, match="overwrite"):
        runner.execute_opportunity_residual_gate({}, {}, expected_source_snapshot_sha256="a" * 64)
    output.unlink()
    lease = tmp_path / "result.json.lease"
    lease.write_text("busy")
    with pytest.raises(ValueError, match="lease"):
        runner.execute_opportunity_residual_gate({}, {}, expected_source_snapshot_sha256="a" * 64)


def test_execute_rejects_unbound_collision_and_plan_drift(monkeypatch, tmp_path):
    plan = _plan(tmp_path)
    monkeypatch.setattr(runner, "opportunity_residual_plan", lambda *args: plan)
    monkeypatch.setattr(runner, "load_opportunity_gate_data", lambda **kwargs: "S1S2")
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    monkeypatch.setattr(runner, "run_opportunity_residual_gate", lambda data: _unbound() | {"output": "attack"})
    with pytest.raises(ValueError, match="collided"):
        runner.execute_opportunity_residual_gate(
            {"on_failure": "reject_static_anchored_additive_residual_v2_family"},
            {}, expected_source_snapshot_sha256="a" * 64
        )


def test_execute_rejects_non_boolean_checks_and_safety_flags(monkeypatch, tmp_path):
    plan = _plan(tmp_path)
    monkeypatch.setattr(runner, "opportunity_residual_plan", lambda *args: plan)
    monkeypatch.setattr(runner, "load_opportunity_gate_data", lambda **kwargs: "S1S2")
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    for mutation in (
        {"checks": {"all": 1}},
        {"scientific_flags": {"s3_or_s4_opened": True}},
    ):
        attacked = _unbound() | mutation
        if "scientific_flags" in mutation:
            attacked["scientific_flags"] = _unbound()["scientific_flags"] | mutation["scientific_flags"]
        monkeypatch.setattr(runner, "run_opportunity_residual_gate", lambda data, attacked=attacked: attacked)
        with pytest.raises(ValueError, match="inconsistent|boolean"):
            runner.execute_opportunity_residual_gate(
                {"on_failure": "reject_static_anchored_additive_residual_v2_family"},
                {}, expected_source_snapshot_sha256="a" * 64
            )
