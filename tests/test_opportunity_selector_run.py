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
        "source_snapshot": {"sha256": "a" * 64},
    }


def _unbound() -> dict:
    return {
        "schema": "autorole.opportunity-selector-result.unbound.v1",
        "evidence_scope": "in_memory_s1_s2_nested_oof_unbound",
        "unbound_outcome": "FAIL",
        "unbound_scope_action": "reject_v1_shared_additive_scalar_bidder_only",
        "scientific_flags": {
            "s3_or_s4_opened": False,
            "validation_subject_s3_reused": False,
            "held_out_test_consulted": False,
        },
        "checks": {"all": False},
    }


def test_execute_promotes_only_unbound_s1_s2_result(monkeypatch, tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    monkeypatch.setattr(runner, "opportunity_selector_plan", lambda *args: plan)
    monkeypatch.setattr(runner, "load_opportunity_gate_data", lambda **kwargs: "S1S2")
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    monkeypatch.setattr(runner, "run_opportunity_selector_gate", lambda data: _unbound())

    result = runner.execute_opportunity_selector_gate(
        {"on_failure": "reject_v1_shared_additive_scalar_bidder_only"},
        {},
        expected_source_snapshot_sha256="a" * 64,
    )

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
        runner.execute_opportunity_selector_gate(
            {}, {}, expected_source_snapshot_sha256="a" * 64
        )

    output.unlink()
    monkeypatch.setattr(runner, "load_opportunity_gate_data", lambda **kwargs: "S1S2")
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    bad = _unbound() | {"schema": "autorole.fake"}
    monkeypatch.setattr(runner, "run_opportunity_selector_gate", lambda data: bad)
    with pytest.raises(ValueError, match="inconsistent unbound evidence"):
        runner.execute_opportunity_selector_gate(
            {"on_failure": "reject_v1_shared_additive_scalar_bidder_only"},
            {},
            expected_source_snapshot_sha256="a" * 64,
        )
    assert not output.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"unbound_outcome": "PASS"}, "inconsistent"),
        ({"unbound_scope_action": "arbitrary"}, "inconsistent"),
        ({"checks": {"all": 1}}, "inconsistent"),
        ({"authorized_subjects": [3]}, "collided"),
        ({"scientific_flags": {"s3_or_s4_opened": True}}, "inconsistent"),
    ],
)
def test_execute_rejects_unbound_decision_or_evidence_attacks(
    monkeypatch, tmp_path: Path, change: dict, message: str
) -> None:
    plan = _plan(tmp_path)
    loader_calls = []
    monkeypatch.setattr(runner, "opportunity_selector_plan", lambda *args: plan)
    monkeypatch.setattr(
        runner,
        "load_opportunity_gate_data",
        lambda **kwargs: loader_calls.append(kwargs) or "S1S2",
    )
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    attacked = _unbound() | change
    if "scientific_flags" in change:
        attacked["scientific_flags"] = _unbound()["scientific_flags"] | change[
            "scientific_flags"
        ]
    monkeypatch.setattr(runner, "run_opportunity_selector_gate", lambda data: attacked)

    with pytest.raises(ValueError, match=message):
        runner.execute_opportunity_selector_gate(
            {"on_failure": "reject_v1_shared_additive_scalar_bidder_only"},
            {},
            expected_source_snapshot_sha256="a" * 64,
        )
    assert loader_calls == [{"phase": "train_design"}]
    assert not (tmp_path / "result.json").exists()


def test_source_mismatch_fails_before_loader(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runner, "opportunity_selector_plan", lambda *args: _plan(tmp_path))
    monkeypatch.setattr(
        runner,
        "load_opportunity_gate_data",
        lambda **kwargs: pytest.fail("source mismatch reached loader"),
    )
    with pytest.raises(ValueError, match="approved dry plan"):
        runner.execute_opportunity_selector_gate(
            {}, {}, expected_source_snapshot_sha256="b" * 64
        )


def test_second_plan_drift_and_existing_lease_publish_nothing(
    monkeypatch, tmp_path: Path
) -> None:
    plan = _plan(tmp_path)
    plans = iter((plan, plan | {"ready_to_execute": False}))
    monkeypatch.setattr(runner, "opportunity_selector_plan", lambda *args: next(plans))
    monkeypatch.setattr(runner, "load_opportunity_gate_data", lambda **kwargs: "S1S2")
    monkeypatch.setattr(runner, "_train_runs", lambda data: ("runs",))
    monkeypatch.setattr(runner, "run_opportunity_selector_gate", lambda data: _unbound())
    with pytest.raises(ValueError, match="changed during execute"):
        runner.execute_opportunity_selector_gate(
            {"on_failure": "reject_v1_shared_additive_scalar_bidder_only"},
            {},
            expected_source_snapshot_sha256="a" * 64,
        )
    assert not (tmp_path / "result.json").exists()

    (tmp_path / "result.json.lease").write_text("busy", encoding="utf-8")
    monkeypatch.setattr(runner, "opportunity_selector_plan", lambda *args: plan)
    with pytest.raises(ValueError, match="lease"):
        runner.execute_opportunity_selector_gate(
            {}, {}, expected_source_snapshot_sha256="a" * 64
        )


def test_atomic_publish_never_replaces_existing_result(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    output.write_text("first-writer", encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        runner._atomic_json_no_replace(output, {"writer": 2})
    assert output.read_text(encoding="utf-8") == "first-writer"
