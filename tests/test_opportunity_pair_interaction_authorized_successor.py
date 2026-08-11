from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from autorole.train.opportunity_pair_interaction_authority import (
    AUTHORIZED_CONTRACT_DIFF_PATHS,
    FORMAL_RUNNER_ID,
    contract_leaf_differences,
)
from autorole.train.one_shot_attempt import (
    AttemptBindings,
    ResultBinding,
    begin_attempt,
)
import autorole.train.opportunity_pair_interaction_approval as approval
import autorole.train.opportunity_pair_interaction_capture as capture
import autorole.train.opportunity_pair_interaction_contract as contract_module
import autorole.train.opportunity_pair_interaction_lifecycle as lifecycle
from autorole.train.opportunity_pair_interaction_environment import (
    numeric_runtime_evidence,
)
from autorole.train.opportunity_pair_interaction_publication import (
    AnchoredEvidenceFile,
    canonical_sha256,
)


def test_authorized_successor_has_only_preapproved_structural_differences() -> None:
    design, _ = contract_module.load_contract(contract_module.DEFAULT_CONTRACT)
    authorized, provenance = contract_module.load_contract(
        contract_module.AUTHORIZED_CONTRACT
    )
    assert contract_leaf_differences(design, authorized) == set(
        AUTHORIZED_CONTRACT_DIFF_PATHS
    )
    assert authorized["source"] == design["source"]
    for section in (
        "split", "window", "selector", "baselines", "historical_context",
        "gate", "budget", "on_pass", "on_failure", "claims",
    ):
        assert authorized[section] == design[section]
    assert authorized["binding"] == {
        "state": "frozen", "execute_authorized": True,
    }
    assert provenance["path"] == str(contract_module.AUTHORIZED_CONTRACT)


def test_authorized_contract_copy_and_extra_science_difference_fail_closed(
    tmp_path: Path,
) -> None:
    copied = tmp_path / contract_module.AUTHORIZED_CONTRACT.name
    copied.write_bytes(contract_module.AUTHORIZED_CONTRACT.read_bytes())
    with pytest.raises(ValueError, match="approved contract path"):
        contract_module.load_contract(copied)

    design, _ = contract_module.load_contract(contract_module.DEFAULT_CONTRACT)
    authorized, _ = contract_module.load_contract(contract_module.AUTHORIZED_CONTRACT)
    attacked = deepcopy(authorized)
    attacked["selector"]["embedding_dim"] = 3
    assert contract_leaf_differences(design, attacked) - set(
        AUTHORIZED_CONTRACT_DIFF_PATHS
    ) == {("selector", "embedding_dim")}
    with pytest.raises(ValueError, match="authorized successor"):
        contract_module._validate_contract(attacked, profile="authorized")


def _authorized_plan(tmp_path: Path) -> dict:
    source_files = [
        {"path": "uv.lock", "size_bytes": 1, "sha256": "b" * 64},
        {
            "path": contract_module.AUTHORIZED_CONTRACT.relative_to(
                contract_module.ROOT
            ).as_posix(),
            "size_bytes": 1,
            "sha256": contract_module.AUTHORIZED_CONTRACT_FILE_SHA256,
        },
        {
            "path": "scripts/create_opportunity_pair_interaction_approval.py",
            "size_bytes": 1,
            "sha256": "c" * 64,
        },
        {
            "path": "scripts/capture_opportunity_pair_interaction_gate.py",
            "size_bytes": 1,
            "sha256": "d" * 64,
        },
    ]
    plan = {
        "schema": lifecycle.PLAN_SCHEMA,
        "contract": {
            "path": str(contract_module.AUTHORIZED_CONTRACT),
            "sha256": contract_module.AUTHORIZED_CONTRACT_FILE_SHA256,
            "contract_sha256": contract_module.AUTHORIZED_CONTRACT_CANONICAL_SHA256,
        },
        "declared_inputs": lifecycle.declared_input_bindings(),
        "source_snapshot": {
            "schema": "autorole.source-snapshot-v1",
            "sha256": lifecycle.canonical_sha256(source_files),
            "file_count": len(source_files),
            "files": source_files,
        },
        "dependency_lock": {"sha256": "b" * 64},
        "numeric_runtime": numeric_runtime_evidence(),
        "access_policy": lifecycle.ACCESS_POLICY,
        "output": lifecycle.ONE_SHOT_POLICY["result_path"],
        "publication": deepcopy(lifecycle.PUBLICATION_POLICY),
        "one_shot": {
            "policy": deepcopy(lifecycle.ONE_SHOT_POLICY),
            "execution_identity": {
                "commit_sha": "4" * 40,
                "runner_id": FORMAL_RUNNER_ID,
                "working_tree_clean": True,
            },
        },
        "binding_state": "frozen",
        "execution_approval": deepcopy(lifecycle.REQUIRED_APPROVAL),
        "execute_authorized": True,
        "ready_to_execute": True,
    }
    return plan


def test_approval_candidate_binds_exact_authority_and_write_is_create_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    plan = _authorized_plan(tmp_path)
    monkeypatch.setattr(approval, "ROOT", tmp_path)
    monkeypatch.setattr(approval, "build_dry_plan", lambda *_: deepcopy(plan))
    monkeypatch.setattr(approval, "validate_plan", lambda _: None)
    candidate = approval.build_approval_candidate(
        {}, {},
        reviewer="independent-human",
        expected_plan_sha256=lifecycle.plan_sha256(plan),
        expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
        expected_commit_sha="4" * 40,
        expected_runner_id=FORMAL_RUNNER_ID,
    )
    assert candidate["document"] == {
        "schema": lifecycle.APPROVAL_SCHEMA,
        "approval_kind": "independent_review",
        "reviewer": "independent-human",
        "approved_plan": lifecycle.approval_payload(plan),
    }
    expected_sha = hashlib.sha256(
        (json.dumps(candidate["document"], sort_keys=True, separators=(",", ":")) + "\n").encode()
    ).hexdigest()
    assert candidate["approval_sha256"] == expected_sha

    relative = "runs/opportunity/_exploratory/approvals/v3-approved.json"
    (tmp_path / relative).parent.mkdir(parents=True)
    approval.write_approval_create_once(relative, candidate["document"])
    assert approval.check_approval(
        relative, plan=plan, expected_sha256=expected_sha
    )["sha256"] == expected_sha
    with pytest.raises(ValueError, match="overwrite"):
        approval.write_approval_create_once(relative, candidate["document"])
    with pytest.raises(ValueError, match="escapes"):
        approval.write_approval_create_once("../approval.json", candidate["document"])


def test_approval_rejects_wrong_runner_and_unready_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    plan = _authorized_plan(tmp_path)
    monkeypatch.setattr(approval, "build_dry_plan", lambda *_: deepcopy(plan))
    monkeypatch.setattr(approval, "validate_plan", lambda _: None)
    common = {
        "reviewer": "independent-human",
        "expected_plan_sha256": lifecycle.plan_sha256(plan),
        "expected_source_snapshot_sha256": plan["source_snapshot"]["sha256"],
        "expected_commit_sha": "4" * 40,
    }
    with pytest.raises(ValueError, match="formal runner"):
        approval.build_approval_candidate(
            {}, {}, expected_runner_id="another-runner", **common
        )
    plan["ready_to_execute"] = False
    monkeypatch.setattr(approval, "build_dry_plan", lambda *_: deepcopy(plan))
    with pytest.raises(ValueError, match="not ready"):
        approval.build_approval_candidate(
            {}, {}, expected_runner_id=FORMAL_RUNNER_ID, **common
        )


def test_capture_dry_contract_is_data_free_and_binds_unique_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    plan = _authorized_plan(tmp_path)
    monkeypatch.setattr(capture, "build_dry_plan", lambda *_: deepcopy(plan))
    monkeypatch.setattr(capture, "validate_plan", lambda _: None)
    monkeypatch.setattr(
        lifecycle, "validate_execution_inputs",
        lambda *_args, **_kwargs: pytest.fail("sealed inputs opened"),
    )
    monkeypatch.setattr(
        lifecycle, "load_opportunity_gate_data",
        lambda *_args, **_kwargs: pytest.fail("sealed data loaded"),
    )
    dry = capture.build_capture_intent(
        {}, {},
        expected_plan_sha256=lifecycle.plan_sha256(plan),
        expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
        approval_path="runs/opportunity/_exploratory/approvals/v3-approved.json",
        expected_approval_sha256="e" * 64,
        expected_commit_sha="4" * 40,
    )
    assert dry["runner_id"] == FORMAL_RUNNER_ID
    assert dry["data_accessed"] is False
    assert dry["command"][0:4] == [
        "uv", "run", "--frozen", "python",
    ]
    assert dry["command"].count("--execute") == 1
    assert "scripts/capture_opportunity_pair_interaction_gate.py" in dry["command"]
    assert "scripts/run_opportunity_pair_interaction_gate.py" not in dry["command"]


def test_authorized_plan_source_snapshot_names_actual_config_and_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authorized, provenance = contract_module.load_contract(
        contract_module.AUTHORIZED_CONTRACT
    )
    monkeypatch.setattr(
        contract_module,
        "repository_identity",
        lambda _root, runner_id=None: {
            "commit_sha": "4" * 40,
            "runner_id": runner_id,
            "working_tree_clean": True,
        },
    )
    plan = contract_module.build_dry_plan(
        authorized, provenance, FORMAL_RUNNER_ID
    )
    paths = {row["path"] for row in plan["source_snapshot"]["files"]}
    assert contract_module.AUTHORIZED_CONTRACT.relative_to(
        contract_module.ROOT
    ).as_posix() in paths
    assert contract_module.DEFAULT_CONTRACT.relative_to(
        contract_module.ROOT
    ).as_posix() in paths
    assert "scripts/run_opportunity_pair_interaction_gate.py" in paths
    assert "scripts/create_opportunity_pair_interaction_approval.py" in paths
    assert "scripts/capture_opportunity_pair_interaction_gate.py" in paths
    assert plan["ready_to_execute"] is True


def test_design_cli_direct_execute_is_fail_closed_and_write_free(tmp_path: Path) -> None:
    requested = "runs/opportunity/_exploratory/should-not-exist.json"
    completed = subprocess.run(
        [
            "uv", "run", "--frozen", "python",
            "scripts/run_opportunity_pair_interaction_gate.py",
            "--execute", "--expected-plan-sha", "a" * 64,
            "--write-dry-plan", requested,
        ],
        cwd=contract_module.ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "formal execution requires" in completed.stderr
    assert not (contract_module.ROOT / requested).exists()


def test_public_lifecycle_execution_api_cannot_bypass_capture_runner() -> None:
    with pytest.raises(ValueError, match="unique capture runner"):
        lifecycle.execute_gate({}, {}, expected_plan_sha256="a" * 64)


def test_capture_does_not_relabel_corrupt_evidence_as_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    relative = "runs/opportunity/_exploratory/corrupt.json"
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_text("not-json\n", encoding="utf-8")
    monkeypatch.setattr(capture, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="invalid"):
        capture._evidence_or_none(relative)


def test_formal_capture_create_once_binds_stream_result_and_receipt_hashes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    plan = _authorized_plan(tmp_path)
    (tmp_path / "runs/opportunity/_exploratory").mkdir(parents=True)
    monkeypatch.setattr(capture, "ROOT", tmp_path)
    monkeypatch.setattr(capture, "build_dry_plan", lambda *_: deepcopy(plan))
    monkeypatch.setattr(capture, "validate_plan", lambda _: None)
    monkeypatch.setattr(
        capture, "validate_expected_bindings", lambda *args, **kwargs: {}
    )
    plan_sha = lifecycle.plan_sha256(plan)
    source_sha = plan["source_snapshot"]["sha256"]
    approval_sha = "e" * 64

    def fake_execute(*args, **kwargs):
        bindings = AttemptBindings(
            plan_sha256=plan_sha,
            source_snapshot_sha256=source_sha,
            approval_sha256=approval_sha,
            commit_sha="4" * 40,
            runner_id=FORMAL_RUNNER_ID,
        )
        attempt = begin_attempt(tmp_path, lifecycle.ATTEMPT_PATH, bindings)
        result = {"schema": "synthetic-result", "decision": "FAIL"}
        result["result_sha256"] = canonical_sha256(result)
        with AnchoredEvidenceFile(tmp_path, str(plan["output"])) as output:
            output.publish_json(result)
        raw = (tmp_path / str(plan["output"])).read_bytes()
        attempt.finish_success(
            ResultBinding(
                path=str(plan["output"]),
                file_sha256=hashlib.sha256(raw).hexdigest(),
                canonical_result_sha256=result["result_sha256"],
            )
        )
        return result

    monkeypatch.setattr(capture, "execute_gate", fake_execute)
    kwargs = {
        "expected_plan_sha256": plan_sha,
        "expected_source_snapshot_sha256": source_sha,
        "approval_path": "runs/opportunity/_exploratory/approvals/v3-approved.json",
        "expected_approval_sha256": approval_sha,
        "expected_commit_sha": "4" * 40,
    }
    code, stdout, stderr, terminal = capture.execute_formal_capture({}, {}, **kwargs)
    assert code == 0 and stderr == b"" and b"synthetic-result" in stdout
    assert terminal["stdout"] == {
        "size_bytes": len(stdout), "sha256": hashlib.sha256(stdout).hexdigest(),
    }
    assert terminal["stderr"]["sha256"] == hashlib.sha256(b"").hexdigest()
    assert terminal["result"]["sha256"] == hashlib.sha256(
        (tmp_path / str(plan["output"])).read_bytes()
    ).hexdigest()
    assert terminal["attempt"]["receipt_sha256"] == terminal["attempt"]["sha256"]
    assert terminal["attempt_terminal"]["terminal_sha256"] == (
        terminal["attempt_terminal"]["sha256"]
    )
    assert terminal["intent"]["sha256"] == hashlib.sha256(
        (tmp_path / capture.CAPTURE_INTENT_PATH).read_bytes()
    ).hexdigest()
    assert terminal["evidence"]["sha256"] == hashlib.sha256(
        (tmp_path / capture.CAPTURE_TERMINAL_PATH).read_bytes()
    ).hexdigest()
    with pytest.raises(ValueError, match="overwrite"):
        capture.execute_formal_capture({}, {}, **kwargs)


def test_formal_capture_rejects_bogus_success_without_terminal_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    plan = _authorized_plan(tmp_path)
    (tmp_path / "runs/opportunity/_exploratory").mkdir(parents=True)
    monkeypatch.setattr(capture, "ROOT", tmp_path)
    monkeypatch.setattr(capture, "build_dry_plan", lambda *_: deepcopy(plan))
    monkeypatch.setattr(capture, "validate_plan", lambda _: None)
    monkeypatch.setattr(
        capture, "validate_expected_bindings", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        capture, "execute_gate", lambda *args, **kwargs: {"schema": "bogus-success"}
    )
    code, _, stderr, terminal = capture.execute_formal_capture(
        {}, {},
        expected_plan_sha256=lifecycle.plan_sha256(plan),
        expected_source_snapshot_sha256=plan["source_snapshot"]["sha256"],
        approval_path="runs/opportunity/_exploratory/approvals/v3-approved.json",
        expected_approval_sha256="e" * 64,
        expected_commit_sha="4" * 40,
    )
    assert code != 0
    assert stderr == b"error: ValueError\n"
    assert terminal["status"] == "failed"
    assert terminal["attempt"] is None
    assert terminal["attempt_terminal"] is None
    assert terminal["result"] is None
