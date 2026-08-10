from __future__ import annotations

from pathlib import Path

import pytest

import autorole.train.opportunity_selector_run as runner


def _plan(tmp_path: Path) -> dict:
    return {
        "schema": "autorole.opportunity-local-selector-plan.v1",
        "ready_to_execute": True,
        "authorized_subjects": [1, 2],
        "output": str(tmp_path / "result.json"),
        "s3_reused": False,
        "s4_opened": False,
        "held_out_test_consulted": False,
    }


def _unbound() -> dict:
    return {
        "schema": "autorole.opportunity-selector-result.unbound.v1",
        "evidence_scope": "in_memory_s1_s2_nested_oof_unbound",
        "unbound_outcome": "FAIL",
        "unbound_scope_action": "reject_v1_shared_additive_scalar_bidder_only",
        "scientific_flags": {"s3_or_s4_opened": False},
        "checks": {"all": False},
    }


def test_execute_promotes_only_unbound_s1_s2_result(monkeypatch, tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    monkeypatch.setattr(runner, "opportunity_selector_plan", lambda *args: plan)
    monkeypatch.setattr(runner, "load_opportunity_gate_data", lambda **kwargs: "S1S2")
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    monkeypatch.setattr(runner, "run_opportunity_selector_gate", lambda data: _unbound())

    result = runner.execute_opportunity_selector_gate({}, {})

    assert result["schema"] == "autorole.opportunity-local-selector-result.v1"
    assert result["decision"] == "reject_v1_shared_additive_scalar_bidder_only"
    assert result["execution_binding"]["subjects"] == [1, 2]
    assert result["execution_binding"]["s3_reused"] is False
    assert result["execution_binding"]["s4_opened"] is False
    assert (tmp_path / "result.json").is_file()


def test_execute_rejects_overwrite_or_non_unbound_core(monkeypatch, tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    monkeypatch.setattr(runner, "opportunity_selector_plan", lambda *args: plan)
    output = tmp_path / "result.json"
    output.write_text("occupied", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        runner.execute_opportunity_selector_gate({}, {})

    output.unlink()
    monkeypatch.setattr(runner, "load_opportunity_gate_data", lambda **kwargs: "S1S2")
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    bad = _unbound() | {"schema": "autorole.fake"}
    monkeypatch.setattr(runner, "run_opportunity_selector_gate", lambda data: bad)
    with pytest.raises(ValueError, match="unsupported evidence scope"):
        runner.execute_opportunity_selector_gate({}, {})
    assert not output.exists()
