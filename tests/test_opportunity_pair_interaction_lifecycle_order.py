from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

import pytest

import autorole.train.opportunity_pair_interaction_lifecycle as lifecycle
from test_opportunity_pair_interaction_lifecycle import (
    FAIL_ACTION,
    PASS_ACTION,
    _data,
    _plan,
    _records,
    _unbound,
)


def _approval(tmp_path: Path) -> tuple[str, str]:
    path = "runs/opportunity/_exploratory/approvals/approved-plan.json"
    return path, hashlib.sha256((tmp_path / path).read_bytes()).hexdigest()


def _synthetic_core(monkeypatch, order: list[str]) -> None:
    monkeypatch.setattr(
        lifecycle,
        "validate_execution_inputs",
        lambda *args, **kwargs: order.append("inputs") or {"verified": True},
    )
    monkeypatch.setattr(
        lifecycle,
        "load_opportunity_gate_data",
        lambda *args, **kwargs: order.append("loader") or _data(),
    )
    monkeypatch.setattr(lifecycle, "_train_runs", lambda _: _records())
    monkeypatch.setattr(
        lifecycle,
        "loaded_access_audit",
        lambda *args: order.append("audit") or {"verified": True},
    )
    monkeypatch.setattr(
        lifecycle,
        "run_opportunity_pair_interaction_gate",
        lambda _: order.append("core") or _unbound(),
    )


def test_expected_hashes_precede_inputs_and_are_rechecked_after_core(
    monkeypatch, tmp_path: Path
) -> None:
    plan = _plan(tmp_path)
    approval_path, approval_sha = _approval(tmp_path)
    order: list[str] = []
    monkeypatch.setattr(lifecycle, "ROOT", tmp_path)
    monkeypatch.setattr(lifecycle, "build_dry_plan", lambda *_: order.append("plan") or plan)
    monkeypatch.setattr(
        lifecycle,
        "_validate_expected_bindings",
        lambda *args, **kwargs: order.append("expected") or {"sha256": approval_sha},
    )
    _synthetic_core(monkeypatch, order)
    lifecycle._execute_gate(
        {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}, {},
        expected_plan_sha256=lifecycle.plan_sha256(plan),
        expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
        approval_path=approval_path,
        expected_approval_sha256=approval_sha,
        expected_commit_sha="4" * 40, runner_id=lifecycle.FORMAL_RUNNER_ID,
    )
    first_expected = order.index("expected")
    core = order.index("core")
    second_expected = order.index("expected", first_expected + 1)
    third_expected = order.index("expected", second_expected + 1)
    assert first_expected < second_expected < order.index("inputs")
    assert order.index("inputs") < order.index("loader") < core
    assert core < third_expected < order.index("inputs", core)


def test_post_core_source_drift_fails_before_second_input_validation(
    monkeypatch, tmp_path: Path
) -> None:
    plan = _plan(tmp_path)
    changed = deepcopy(plan)
    changed["source_snapshot"]["files"].append(
        {"path": "extra.py", "size_bytes": 1, "sha256": "9" * 64}
    )
    changed["source_snapshot"]["file_count"] = 2
    changed["source_snapshot"]["sha256"] = lifecycle.canonical_sha256(
        changed["source_snapshot"]["files"]
    )
    approval_path, approval_sha = _approval(tmp_path)
    plans = iter((plan, plan, changed))
    order: list[str] = []
    monkeypatch.setattr(lifecycle, "ROOT", tmp_path)
    monkeypatch.setattr(lifecycle, "build_dry_plan", lambda *_: next(plans))
    monkeypatch.setattr(
        lifecycle, "repository_identity",
        lambda *args: deepcopy(plan["one_shot"]["execution_identity"]),
    )
    _synthetic_core(monkeypatch, order)
    with pytest.raises(ValueError, match="approved plan"):
        lifecycle._execute_gate(
            {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}, {},
            expected_plan_sha256=lifecycle.plan_sha256(plan),
            expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
            approval_path=approval_path,
            expected_approval_sha256=approval_sha,
            expected_commit_sha="4" * 40, runner_id=lifecycle.FORMAL_RUNNER_ID,
        )
    assert order.count("inputs") == 1
    assert order[-1] == "core"
