from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

import autorole.train.one_shot_attempt as attempt_module
import autorole.train.opportunity_pair_interaction_lifecycle as lifecycle
from autorole.train.one_shot_attempt import (
    AttemptBindings,
    AttemptSession,
    begin_attempt,
    inspect_attempt,
)
from autorole.train.opportunity_pair_interaction_publication import (
    AnchoredEvidenceFile,
)
from test_opportunity_pair_interaction_lifecycle import (
    FAIL_ACTION,
    PASS_ACTION,
    _data,
    _plan,
    _records,
    _unbound,
)


ATTEMPT = (
    "runs/opportunity/_exploratory/"
    "opportunity_pair_interaction_gate_v3.attempt.json"
)


def _authorized_plan(tmp_path: Path) -> tuple[dict, str, str]:
    plan = _plan(tmp_path)
    plan["output"] = str(lifecycle.ONE_SHOT_POLICY["result_path"])
    plan["one_shot"] = {
        "policy": deepcopy(lifecycle.ONE_SHOT_POLICY),
        "execution_identity": {
            "commit_sha": "4" * 40,
            "runner_id": lifecycle.FORMAL_RUNNER_ID,
            "working_tree_clean": True,
        },
    }
    approval_path = "runs/opportunity/_exploratory/approvals/approved-plan.json"
    approval = {
        "schema": lifecycle.APPROVAL_SCHEMA,
        "approval_kind": "independent_review",
        "reviewer": "verified-human",
        "approved_plan": lifecycle.approval_payload(plan),
    }
    target = tmp_path / approval_path
    target.write_text(
        json.dumps(approval, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return plan, approval_path, hashlib.sha256(target.read_bytes()).hexdigest()


def _patch_synthetic_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plan: dict,
    *,
    unbound: dict | None = None,
) -> None:
    monkeypatch.setattr(lifecycle, "ROOT", tmp_path)
    monkeypatch.setattr(lifecycle, "build_dry_plan", lambda *_: plan)
    monkeypatch.setattr(
        lifecycle, "repository_identity",
        lambda *args: deepcopy(plan["one_shot"]["execution_identity"]),
    )
    monkeypatch.setattr(lifecycle, "_train_runs", lambda _: _records())
    monkeypatch.setattr(
        lifecycle, "run_opportunity_pair_interaction_gate",
        lambda _: _unbound() if unbound is None else unbound,
    )


def _execute(plan: dict, approval_path: str, approval_sha: str) -> dict:
    return lifecycle._execute_gate(
        {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION},
        {},
        expected_plan_sha256=lifecycle.plan_sha256(plan),
        expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
        approval_path=approval_path,
        expected_approval_sha256=approval_sha,
        expected_commit_sha="4" * 40,
        runner_id=lifecycle.FORMAL_RUNNER_ID,
    )


def test_started_is_reopened_before_any_bound_input_and_success_binds_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan)
    order: list[str] = []

    def inputs(*args, **kwargs):
        order.append("inputs")
        assert inspect_attempt(tmp_path, ATTEMPT).status == "started"
        return {"verified": True}

    def loader(*args, **kwargs):
        order.append("loader")
        assert inspect_attempt(tmp_path, ATTEMPT).status == "started"
        return _data()

    monkeypatch.setattr(lifecycle, "validate_execution_inputs", inputs)
    monkeypatch.setattr(lifecycle, "load_opportunity_gate_data", loader)
    result = _execute(plan, approval_path, approval_sha)

    state = inspect_attempt(tmp_path, ATTEMPT)
    assert order == ["inputs", "loader", "inputs"]
    assert state.status == "terminal_success"
    assert state.result is not None
    assert state.result.path == plan["output"]
    assert result["execution_binding"]["attempt_receipt_sha256"] == state.receipt_sha256
    assert state.result.canonical_result_sha256 == result["result_sha256"]
    output = tmp_path / plan["output"]
    assert state.result.file_sha256 == hashlib.sha256(output.read_bytes()).hexdigest()
    assert not output.with_name(f"{output.name}.lease").exists()


def test_scientific_fail_is_terminal_success_and_second_run_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan, unbound=_unbound(learned_offset=0.11))
    calls: list[str] = []
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs",
        lambda *args, **kwargs: calls.append("inputs") or {"verified": True},
    )
    monkeypatch.setattr(
        lifecycle, "load_opportunity_gate_data",
        lambda *args, **kwargs: calls.append("loader") or _data(),
    )
    result = _execute(plan, approval_path, approval_sha)
    assert result["decision"] == FAIL_ACTION
    assert inspect_attempt(tmp_path, ATTEMPT).status == "terminal_success"
    before = list(calls)
    with pytest.raises(ValueError, match="overwrite|attempt|receipt"):
        _execute(plan, approval_path, approval_sha)
    assert calls == before


def test_input_exception_becomes_controlled_terminal_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan)
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs",
        lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("secret detail")),
    )
    monkeypatch.setattr(
        lifecycle, "load_opportunity_gate_data", lambda **_: pytest.fail("loader")
    )
    with pytest.raises(ValueError, match="secret detail"):
        _execute(plan, approval_path, approval_sha)
    state = inspect_attempt(tmp_path, ATTEMPT)
    assert state.status == "terminal_failure"
    assert state.failure is not None
    assert state.failure.failure_stage == "input_validation"
    assert state.failure.failure_type == "value_error"
    terminal = tmp_path / ATTEMPT.replace(".attempt.json", ".attempt.terminal.json")
    assert "secret detail" not in terminal.read_text(encoding="utf-8")


@pytest.mark.parametrize("existing", ["result", "lease"])
def test_existing_result_or_output_lease_rejects_before_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, existing: str
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan)
    output = tmp_path / plan["output"]
    if existing == "result":
        output.write_text("{}\n", encoding="utf-8")
    else:
        output.with_name(f"{output.name}.lease").write_text("pid=7\n", encoding="ascii")
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs", lambda *_: pytest.fail("inputs")
    )
    with pytest.raises(ValueError, match="overwrite|lease"):
        _execute(plan, approval_path, approval_sha)
    assert not (tmp_path / ATTEMPT).exists()


def test_crash_started_receipt_permanently_blocks_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan)
    bindings = AttemptBindings(
        plan_sha256=lifecycle.plan_sha256(plan),
        source_snapshot_sha256=plan["source_snapshot"]["sha256"],
        approval_sha256=approval_sha,
        commit_sha="4" * 40,
        runner_id=lifecycle.FORMAL_RUNNER_ID,
    )
    crashed = begin_attempt(tmp_path, ATTEMPT, bindings)
    crashed.release_lease()
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs", lambda *_: pytest.fail("inputs")
    )
    with pytest.raises(ValueError, match="overwrite|attempt|receipt"):
        _execute(plan, approval_path, approval_sha)
    assert inspect_attempt(tmp_path, ATTEMPT).status == "started"


def test_source_closure_and_policy_include_one_shot_authority() -> None:
    assert "src/autorole/train/one_shot_attempt.py" in lifecycle.lifecycle_source_paths()
    assert lifecycle.ONE_SHOT_POLICY["attempt_path"] == ATTEMPT
    assert lifecycle.ONE_SHOT_POLICY["output_lease"] == (
        "mutual_exclusion_only_not_one_shot_authority"
    )
    assert lifecycle.ONE_SHOT_POLICY["scientific_outcomes"] == {
        "PASS": "terminal_success",
        "FAIL": "terminal_success",
    }


def test_plan_and_approval_bind_clean_commit_and_runner(tmp_path: Path) -> None:
    plan, _, _ = _authorized_plan(tmp_path)
    lifecycle._validate_plan(plan)
    approved = lifecycle.approval_payload(plan)
    assert approved["one_shot"] == plan["one_shot"]
    dirty = deepcopy(plan)
    dirty["one_shot"]["execution_identity"]["working_tree_clean"] = False
    with pytest.raises(ValueError, match="readiness"):
        lifecycle._validate_plan(dirty)


def test_commit_mismatch_rejects_before_started_or_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan)
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs", lambda *_: pytest.fail("inputs")
    )
    with pytest.raises(ValueError, match="commit|runner"):
        lifecycle._execute_gate(
            {"on_pass": PASS_ACTION, "on_failure": FAIL_ACTION}, {},
            expected_plan_sha256=lifecycle.plan_sha256(plan),
            expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
            approval_path=approval_path,
            expected_approval_sha256=approval_sha,
            expected_commit_sha="5" * 40,
            runner_id=lifecycle.FORMAL_RUNNER_ID,
        )
    assert not (tmp_path / ATTEMPT).exists()


@pytest.mark.parametrize(
    ("injected_stage", "expected_stage"),
    [
        ("data_loader", "data_loader"),
        ("access_audit", "access_audit"),
        ("core_execution", "core_execution"),
        ("result_validation", "result_validation"),
        ("authority_revalidation", "authority_revalidation"),
        ("binding_revalidation", "binding_revalidation"),
        ("result_publication", "result_publication"),
        ("result_reopen", "result_reopen"),
        ("terminal_publication", "terminal_publication"),
    ],
)
def test_stage_exceptions_publish_controlled_terminal_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    injected_stage: str,
    expected_stage: str,
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan)
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs", lambda *args, **kwargs: {"verified": True}
    )
    monkeypatch.setattr(
        lifecycle, "load_opportunity_gate_data", lambda *args, **kwargs: _data()
    )
    def failure(*args, **kwargs):
        raise ValueError("hidden detail")
    if injected_stage == "data_loader":
        monkeypatch.setattr(lifecycle, "load_opportunity_gate_data", failure)
    elif injected_stage == "access_audit":
        monkeypatch.setattr(lifecycle, "loaded_access_audit", failure)
    elif injected_stage == "core_execution":
        monkeypatch.setattr(lifecycle, "run_opportunity_pair_interaction_gate", failure)
    elif injected_stage == "result_validation":
        monkeypatch.setattr(lifecycle, "validate_unbound", failure)
    elif injected_stage in {"authority_revalidation", "binding_revalidation"}:
        values = (
            (plan, ValueError("hidden detail"))
            if injected_stage == "authority_revalidation"
            else (plan, plan, ValueError("hidden detail"))
        )
        plans = iter(values)

        def next_plan(*args):
            value = next(plans)
            if isinstance(value, BaseException):
                raise value
            return value

        monkeypatch.setattr(lifecycle, "build_dry_plan", next_plan)
    elif injected_stage == "result_publication":
        original = AnchoredEvidenceFile.publish_json

        def fail_result_publish(self, payload):
            if self.relative == plan["output"]:
                raise ValueError("hidden detail")
            return original(self, payload)

        monkeypatch.setattr(AnchoredEvidenceFile, "publish_json", fail_result_publish)
    elif injected_stage == "result_reopen":
        original_read = lifecycle.read_json
        monkeypatch.setattr(
            lifecycle, "read_json",
            lambda root, relative: failure()
            if Path(relative).as_posix() == plan["output"]
            else original_read(root, relative),
        )
    else:
        monkeypatch.setattr(AttemptSession, "finish_success", failure)
    with pytest.raises(ValueError, match="hidden detail"):
        _execute(plan, approval_path, approval_sha)
    state = inspect_attempt(tmp_path, ATTEMPT)
    assert state.status == "terminal_failure"
    assert state.failure is not None
    assert state.failure.failure_stage == expected_stage
    assert state.failure.failure_type == "value_error"


def test_transient_success_terminal_publication_failure_becomes_terminal_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan)
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs", lambda *args, **kwargs: {"verified": True}
    )
    monkeypatch.setattr(
        lifecycle, "load_opportunity_gate_data", lambda *args, **kwargs: _data()
    )
    original = AnchoredEvidenceFile.publish_json
    failures = 0

    def fail_first_terminal(self, payload):
        nonlocal failures
        if self.relative.endswith(".attempt.terminal.json") and failures == 0:
            failures += 1
            raise ValueError("transient terminal failure")
        return original(self, payload)

    monkeypatch.setattr(AnchoredEvidenceFile, "publish_json", fail_first_terminal)
    with pytest.raises(ValueError, match="transient terminal failure"):
        _execute(plan, approval_path, approval_sha)
    state = inspect_attempt(tmp_path, ATTEMPT)
    assert failures == 1
    assert state.status == "terminal_failure"
    assert state.failure is not None
    assert state.failure.failure_stage == "terminal_publication"
    assert state.failure.failure_type == "value_error"
    assert (tmp_path / plan["output"]).is_file()
    assert not (tmp_path / f"{ATTEMPT}.lease").exists()


def test_terminal_success_is_authoritative_after_transient_first_reopen_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    plan, approval_path, approval_sha = _authorized_plan(tmp_path)
    _patch_synthetic_run(monkeypatch, tmp_path, plan)
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs", lambda *args, **kwargs: {"verified": True}
    )
    monkeypatch.setattr(
        lifecycle, "load_opportunity_gate_data", lambda *args, **kwargs: _data()
    )
    original = attempt_module.inspect_attempt
    failures = 0

    def fail_first_terminal_reopen(root, relative, **kwargs):
        nonlocal failures
        terminal = root / str(relative).replace(
            ".attempt.json", ".attempt.terminal.json"
        )
        if terminal.exists() and failures == 0:
            failures += 1
            raise ValueError("transient terminal reopen failure")
        return original(root, relative, **kwargs)

    monkeypatch.setattr(attempt_module, "inspect_attempt", fail_first_terminal_reopen)
    result = _execute(plan, approval_path, approval_sha)
    state = inspect_attempt(tmp_path, ATTEMPT)
    assert failures == 1
    assert state.status == "terminal_success"
    assert state.result is not None
    assert result["result_sha256"] == state.result.canonical_result_sha256
    assert not (tmp_path / f"{ATTEMPT}.lease").exists()
    output = tmp_path / plan["output"]
    assert not output.with_name(f"{output.name}.lease").exists()
