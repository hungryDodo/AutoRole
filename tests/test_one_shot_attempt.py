from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from autorole.train.one_shot_attempt import (
    AttemptBindings,
    FailureBinding,
    ResultBinding,
    begin_attempt,
    inspect_attempt,
)
from autorole.train.opportunity_pair_interaction_publication import (
    AnchoredEvidenceFile,
    canonical_sha256,
)


RELATIVE = "runs/opportunity/_exploratory/g2.attempt.json"
RESULT_RELATIVE = "runs/opportunity/_exploratory/g2-result.json"


def _bindings(*, runner_id: str = "runner-a") -> AttemptBindings:
    return AttemptBindings(
        plan_sha256="1" * 64,
        source_snapshot_sha256="2" * 64,
        approval_sha256="3" * 64,
        commit_sha="4" * 40,
        runner_id=runner_id,
    )


def _root(tmp_path: Path) -> Path:
    (tmp_path / "runs/opportunity/_exploratory").mkdir(parents=True)
    return tmp_path


def _result(root: Path) -> ResultBinding:
    body = {"schema": "test-result.v1", "decision": "PASS"}
    body["result_sha256"] = canonical_sha256(body)
    with AnchoredEvidenceFile(root, RESULT_RELATIVE) as evidence:
        evidence.publish_json(body)
    raw = (root / RESULT_RELATIVE).read_bytes()
    return ResultBinding(
        path=RESULT_RELATIVE,
        file_sha256=hashlib.sha256(raw).hexdigest(),
        canonical_result_sha256=str(body["result_sha256"]),
    )


def _failure() -> FailureBinding:
    return FailureBinding(failure_stage="core_validation", failure_type="value_error")


def test_started_receipt_precedes_work_and_success_is_monotonic(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())

    started = inspect_attempt(root, RELATIVE, expected_bindings=_bindings())
    assert started.status == "started"
    assert started.receipt_sha256 == attempt.receipt_sha256
    assert started.terminal_sha256 is None

    result = _result(root)
    completed = attempt.finish_success(result)
    reopened = inspect_attempt(root, RELATIVE, expected_bindings=_bindings())
    assert completed.status == reopened.status == "terminal_success"
    assert reopened.receipt_sha256 == started.receipt_sha256
    assert reopened.terminal_sha256 is not None

    with pytest.raises(ValueError, match="terminal"):
        attempt.finish_failure(_failure())


def test_crash_equivalent_close_leaves_started_and_retry_fails_closed(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    first = begin_attempt(root, RELATIVE, _bindings())
    first.release_lease()

    assert inspect_attempt(root, RELATIVE).status == "started"
    with pytest.raises(ValueError, match="receipt|overwrite"):
        begin_attempt(root, RELATIVE, _bindings(runner_id="runner-b"))


def test_exception_records_terminal_failure_and_releases_temporary_lease(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        with begin_attempt(root, RELATIVE, _bindings()):
            raise RuntimeError("boom")

    reopened = inspect_attempt(root, RELATIVE)
    assert reopened.status == "terminal_failure"
    assert reopened.failure == FailureBinding("attempt_scope", "exception")
    terminal = root / RELATIVE.replace(".attempt.json", ".attempt.terminal.json")
    assert "boom" not in terminal.read_text(encoding="utf-8")
    assert not (root / f"{RELATIVE}.lease").exists()
    with pytest.raises(ValueError, match="receipt|overwrite"):
        begin_attempt(root, RELATIVE, _bindings())


def test_normal_scope_exit_without_explicit_terminal_fails_closed(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    with begin_attempt(root, RELATIVE, _bindings()):
        pass
    assert inspect_attempt(root, RELATIVE).status == "terminal_failure"


def test_second_runner_cannot_enter_while_first_owns_lease(tmp_path: Path) -> None:
    root = _root(tmp_path)
    first = begin_attempt(root, RELATIVE, _bindings())
    with pytest.raises(ValueError, match="lease|receipt|overwrite"):
        begin_attempt(root, RELATIVE, _bindings(runner_id="runner-b"))
    first.finish_failure(_failure())


def test_orphan_lease_or_terminal_blocks_a_new_attempt(tmp_path: Path) -> None:
    root = _root(tmp_path)
    lease = root / f"{RELATIVE}.lease"
    lease.write_text("pid=999999\n", encoding="ascii")
    with pytest.raises(ValueError, match="lease"):
        begin_attempt(root, RELATIVE, _bindings())
    assert not (root / RELATIVE).exists()

    lease.unlink()
    terminal = root / RELATIVE.replace(".json", ".terminal.json")
    terminal.write_text('{"forged":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="overwrite"):
        begin_attempt(root, RELATIVE, _bindings())
    assert terminal.read_text(encoding="utf-8") == '{"forged":true}\n'


def test_existing_receipt_and_terminal_are_never_overwritten(tmp_path: Path) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    attempt.finish_success(_result(root))
    receipt = root / RELATIVE
    terminal = root / RELATIVE.replace(".attempt.json", ".attempt.terminal.json")
    before = (receipt.read_bytes(), terminal.read_bytes())

    with pytest.raises(ValueError, match="receipt|overwrite"):
        begin_attempt(root, RELATIVE, _bindings())
    assert (receipt.read_bytes(), terminal.read_bytes()) == before


@pytest.mark.parametrize(
    "relative",
    [
        "../g2-attempt.json",
        "/tmp/g2-attempt.json",
        "runs/opportunity/_exploratory/../g2-attempt.json",
        "runs/opportunity/g2-attempt.json",
    ],
)
def test_path_escape_is_rejected(tmp_path: Path, relative: str) -> None:
    root = _root(tmp_path)
    with pytest.raises(ValueError, match="path|exploratory"):
        begin_attempt(root, relative, _bindings())


def test_symlink_receipt_or_terminal_is_rejected(tmp_path: Path) -> None:
    root = _root(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text('{"attacker":true}\n', encoding="utf-8")
    receipt = root / RELATIVE
    receipt.symlink_to(outside)
    with pytest.raises(ValueError, match="unsafe|overwrite|receipt"):
        begin_attempt(root, RELATIVE, _bindings())
    receipt.unlink()

    terminal = root / RELATIVE.replace(".json", ".terminal.json")
    terminal.symlink_to(outside)
    with pytest.raises(ValueError, match="unsafe|overwrite|terminal"):
        begin_attempt(root, RELATIVE, _bindings())
    assert outside.read_text(encoding="utf-8") == '{"attacker":true}\n'


def test_binding_mismatch_and_tampering_fail_reopen(tmp_path: Path) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    with pytest.raises(ValueError, match="binding"):
        inspect_attempt(root, RELATIVE, expected_bindings=_bindings(runner_id="other"))

    attempt.release_lease()
    receipt = root / RELATIVE
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["bindings"]["approval_sha256"] = "a" * 64
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt|binding|hash"):
        inspect_attempt(root, RELATIVE)


def test_terminal_rejects_replaced_started_receipt(tmp_path: Path) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    result = _result(root)
    receipt = root / RELATIVE
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["bindings"]["runner_id"] = "attacker"
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt|binding|hash"):
        attempt.finish_success(result)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("plan_sha256", "short"),
        ("source_snapshot_sha256", "Z" * 64),
        ("approval_sha256", ""),
        ("commit_sha", "5" * 39),
        ("runner_id", ""),
        ("runner_id", "bad\nrunner"),
    ],
)
def test_invalid_bindings_fail_before_receipt(
    tmp_path: Path, field: str, value: str
) -> None:
    root = _root(tmp_path)
    values = _bindings().__dict__ | {field: value}
    with pytest.raises(ValueError, match="binding"):
        begin_attempt(root, RELATIVE, AttemptBindings(**values))
    assert not (root / RELATIVE).exists()


def test_terminal_content_and_consumer_hashes_are_bound(tmp_path: Path) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    terminal_state = attempt.finish_failure(_failure())
    terminal = root / RELATIVE.replace(".json", ".terminal.json")
    payload = json.loads(terminal.read_text(encoding="utf-8"))

    assert payload["attempt_receipt_sha256"] == terminal_state.receipt_sha256
    assert payload["binding_sha256"] == terminal_state.binding_sha256
    assert payload["failure"] == {
        "failure_stage": "core_validation",
        "failure_type": "value_error",
    }
    assert terminal_state.terminal_sha256 is not None
    assert inspect_attempt(root, RELATIVE).terminal_sha256 == terminal_state.terminal_sha256


def test_malformed_terminal_status_fails_closed(tmp_path: Path) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    attempt.finish_success(_result(root))
    terminal = root / RELATIVE.replace(".attempt.json", ".attempt.terminal.json")
    payload = json.loads(terminal.read_text(encoding="utf-8"))
    payload["status"] = []
    terminal.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="terminal"):
        inspect_attempt(root, RELATIVE)


@pytest.mark.parametrize(
    "relative",
    [
        "runs/opportunity/_exploratory/a.json",
        "runs/opportunity/_exploratory/a.terminal.json",
        "runs/opportunity/_exploratory/a.attempt.terminal.json",
    ],
)
def test_only_canonical_attempt_basename_is_accepted(
    tmp_path: Path, relative: str
) -> None:
    root = _root(tmp_path)
    with pytest.raises(ValueError, match="attempt path"):
        begin_attempt(root, relative, _bindings())
    assert not (root / relative).exists()


def test_success_requires_and_reopens_exact_published_result(tmp_path: Path) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    result = _result(root)
    wrong = ResultBinding(
        path=result.path,
        file_sha256="a" * 64,
        canonical_result_sha256=result.canonical_result_sha256,
    )
    with pytest.raises(ValueError, match="result"):
        attempt.finish_success(wrong)
    assert inspect_attempt(root, RELATIVE).status == "started"


def test_success_rejects_result_path_escape(tmp_path: Path) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    outside = tmp_path / "outside-result.json"
    body = {"schema": "test-result.v1"}
    body["result_sha256"] = canonical_sha256(body)
    outside.write_text(json.dumps(body), encoding="utf-8")
    escaped = ResultBinding(
        path="../outside-result.json",
        file_sha256=hashlib.sha256(outside.read_bytes()).hexdigest(),
        canonical_result_sha256=str(body["result_sha256"]),
    )
    with pytest.raises(ValueError, match="path|exploratory"):
        attempt.finish_success(escaped)
    assert inspect_attempt(root, RELATIVE).status == "started"


def test_success_consumer_rejects_result_changed_after_terminal(tmp_path: Path) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    result = _result(root)
    attempt.finish_success(result)
    result_path = root / RESULT_RELATIVE
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["decision"] = "FAIL"
    result_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="result"):
        inspect_attempt(root, RELATIVE)


@pytest.mark.parametrize(
    "failure",
    [
        FailureBinding(failure_stage="", failure_type="value_error"),
        FailureBinding(failure_stage="core validation", failure_type="value_error"),
        FailureBinding(failure_stage="core_validation", failure_type="ValueError"),
        FailureBinding(failure_stage="core_validation", failure_type="bad\ntext"),
    ],
)
def test_failure_terminal_rejects_uncontrolled_text(
    tmp_path: Path, failure: FailureBinding
) -> None:
    root = _root(tmp_path)
    attempt = begin_attempt(root, RELATIVE, _bindings())
    with pytest.raises(ValueError, match="failure"):
        attempt.finish_failure(failure)
    assert inspect_attempt(root, RELATIVE).status == "started"
