"""Fail-closed one-shot lifecycle wrapper for the frozen OPPORTUNITY v3 core."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from autorole.data.opportunity import (
    ARCHIVE_PREFIX,
    COLUMN_SCHEMA_SHA256,
    LABEL_LEGEND_SHA256,
    load_opportunity_gate_data,
    official_data_members,
    opportunity_archive_evidence,
)
from autorole.data.opportunity_validation import validate_opportunity_gate_data
from autorole.train.opportunity_information_prepare import RUN_NAMES
from autorole.train.opportunity_information_prepare import OpportunityTrainRun
from autorole.train.opportunity_pair_interaction_contract import (
    ACCESS_POLICY,
    ATTEMPT_PATH,
    DEFAULT_CONTRACT,
    ONE_SHOT_POLICY,
    PENDING_APPROVAL,
    PLAN_SCHEMA,
    PUBLICATION_POLICY,
    REQUIRED_APPROVAL,
    ROOT,
    TRAIN_ARTIFACT,
    TRAIN_MANIFEST,
    build_dry_plan,
    declared_input_bindings,
    lifecycle_source_paths,
    load_contract,
    repository_identity,
)
from autorole.train.opportunity_pair_interaction_environment import (
    FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP,
    validate_numeric_runtime_evidence,
)
from autorole.train.opportunity_pair_interaction_gate import (
    run_opportunity_pair_interaction_gate,
)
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
    read_json,
)
from autorole.train.opportunity_pair_interaction_validation import (
    COUNT_KEYS,
    EXPECTED_BUDGET,
    EXPECTED_COUNT_CONSTANTS,
    EXPECTED_FLAGS,
    METRIC_KEYS,
    evaluate_gate_checks,
    validate_unbound,
)


APPROVAL_SCHEMA = "autorole.opportunity-pair-interaction-approved-dry-plan.v1"
RESULT_SCHEMA = "autorole.opportunity-pair-interaction-result.v3"

_PLAN_KEYS = {
    "schema", "contract", "declared_inputs", "source_snapshot",
    "dependency_lock", "numeric_runtime", "access_policy", "output",
    "binding_state", "execution_approval", "execute_authorized",
    "ready_to_execute",
    "publication",
    "one_shot",
}


def _sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def plan_sha256(plan: Mapping) -> str:
    return canonical_sha256(plan)


def approval_payload(plan: Mapping) -> dict[str, object]:
    """Remove the approval pointer to avoid a self-referential artifact hash."""

    return {key: plan[key] for key in sorted(_PLAN_KEYS - {"execution_approval"})}


def _validate_plan(plan: Mapping) -> None:
    if set(plan) != _PLAN_KEYS or plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("pair-interaction lifecycle plan keys changed")
    if plan.get("access_policy") != ACCESS_POLICY:
        raise ValueError("pair-interaction lifecycle access policy changed")
    if plan.get("declared_inputs") != declared_input_bindings():
        raise ValueError("pair-interaction lifecycle input declarations changed")
    if plan.get("publication") != PUBLICATION_POLICY:
        raise ValueError("pair-interaction lifecycle publication policy changed")
    for section, key in (
        ("contract", "sha256"),
        ("contract", "contract_sha256"),
        ("source_snapshot", "sha256"),
        ("dependency_lock", "sha256"),
        ("numeric_runtime", "sha256"),
    ):
        value = plan.get(section)
        if not isinstance(value, Mapping) or not _sha256(value.get(key)):
            raise ValueError(f"pair-interaction lifecycle {section} binding is invalid")
    snapshot = plan["source_snapshot"]
    files = snapshot.get("files")
    if (
        snapshot.get("schema") != "autorole.source-snapshot-v1"
        or not isinstance(files, list)
        or snapshot.get("file_count") != len(files)
        or snapshot.get("sha256") != canonical_sha256(files)
        or not any(
            isinstance(row, Mapping)
            and row.get("path") == "uv.lock"
            and row.get("sha256") == plan["dependency_lock"].get("sha256")
            for row in files
        )
    ):
        raise ValueError("pair-interaction source closure is invalid")
    validate_numeric_runtime_evidence(plan["numeric_runtime"])
    one_shot = plan.get("one_shot")
    if not isinstance(one_shot, Mapping) or set(one_shot) != {
        "policy", "execution_identity",
    }:
        raise ValueError("pair-interaction one-shot plan binding is invalid")
    if one_shot.get("policy") != ONE_SHOT_POLICY:
        raise ValueError("pair-interaction one-shot policy changed")
    identity = one_shot.get("execution_identity")
    if not isinstance(identity, Mapping) or set(identity) != {
        "commit_sha", "runner_id", "working_tree_clean",
    }:
        raise ValueError("pair-interaction execution identity is invalid")
    commit_sha = identity.get("commit_sha")
    runner_id = identity.get("runner_id")
    identity_valid = (
        isinstance(commit_sha, str)
        and len(commit_sha) in (40, 64)
        and all(character in "0123456789abcdef" for character in commit_sha)
        and isinstance(runner_id, str)
        and bool(runner_id)
        and runner_id == runner_id.strip()
        and len(runner_id) <= 256
        and all(character.isprintable() for character in runner_id)
        and identity.get("working_tree_clean") is True
    )
    authorized = plan.get("execute_authorized")
    ready = plan.get("ready_to_execute")
    if type(authorized) is not bool or type(ready) is not bool:
        raise ValueError("pair-interaction lifecycle authority must be boolean")
    if ready is not (
        authorized and plan.get("binding_state") == "frozen" and identity_valid
    ):
        raise ValueError("pair-interaction lifecycle readiness is inconsistent")
    approval = plan.get("execution_approval")
    if not authorized and approval != PENDING_APPROVAL:
        raise ValueError("unauthorized pair-interaction plan cannot carry approval")
    if authorized and approval != REQUIRED_APPROVAL:
        raise ValueError("pair-interaction lifecycle lacks independent approval")


def _validate_approval(
    plan: Mapping, approval_path: str, expected_sha256: str
) -> dict[str, object]:
    if not _sha256(expected_sha256):
        raise ValueError("pair-interaction approval SHA is invalid")
    document, evidence = read_json(ROOT, approval_path)
    if evidence["sha256"] != expected_sha256:
        raise ValueError("pair-interaction approval artifact changed")
    if (
        set(document) != {"schema", "approval_kind", "reviewer", "approved_plan"}
        or document.get("schema") != APPROVAL_SCHEMA
        or document.get("approval_kind") != "independent_review"
        or not isinstance(document.get("reviewer"), str)
        or not document["reviewer"].strip()
        or document.get("approved_plan") != approval_payload(plan)
    ):
        raise ValueError("pair-interaction approval content is invalid")
    return evidence


def _validate_expected_bindings(
    plan: Mapping,
    *,
    expected_plan_sha256: str,
    expected_source_snapshot_sha256: str | None,
    approval_path: str | None,
    expected_approval_sha256: str | None,
    expected_commit_sha: str | None,
    runner_id: str | None,
) -> dict[str, object]:
    """Check all independent hashes before any bound input or core access."""

    if not _sha256(expected_plan_sha256):
        raise ValueError("pair-interaction expected plan SHA is invalid")
    if not _sha256(expected_source_snapshot_sha256):
        raise ValueError("pair-interaction expected source snapshot SHA is invalid")
    if not _sha256(expected_approval_sha256):
        raise ValueError("pair-interaction expected approval SHA is invalid")
    if plan_sha256(plan) != expected_plan_sha256:
        raise ValueError("pair-interaction plan differs from approved plan")
    source = plan.get("source_snapshot")
    if (
        not isinstance(source, Mapping)
        or source.get("sha256") != expected_source_snapshot_sha256
    ):
        raise ValueError("pair-interaction source differs from approved snapshot")
    if approval_path is None:
        raise ValueError("pair-interaction execution requires independent approval")
    approval = _validate_approval(plan, approval_path, expected_approval_sha256)
    one_shot = plan["one_shot"]
    identity = one_shot["execution_identity"]
    if (
        not isinstance(expected_commit_sha, str)
        or identity.get("commit_sha") != expected_commit_sha
        or not isinstance(runner_id, str)
        or identity.get("runner_id") != runner_id
        or identity.get("working_tree_clean") is not True
        or repository_identity(ROOT, runner_id) != identity
    ):
        raise ValueError("pair-interaction clean commit or runner identity changed")
    return approval


def _bound_report(binding: Mapping) -> dict[str, object]:
    payload, evidence = read_json(ROOT, str(binding["path"]))
    if (
        evidence["sha256"] != binding["file_sha256"]
        or payload.get("result_sha256") != binding["result_sha256"]
        or payload.get("decision") != binding["decision"]
        or payload.get("held_out_test_consulted") is not False
    ):
        raise ValueError("pair-interaction upstream report binding changed")
    return {**evidence, "result_sha256": binding["result_sha256"]}


def validate_execution_inputs(plan: Mapping, *, data_root: str | Path | None = None) -> dict:
    """Revalidate frozen upstream files; call only after execute authorization."""

    declared = plan["declared_inputs"]
    reports = {
        name: _bound_report(declared[name])
        for name in ("task_information", "additive_v1_negative", "residual_v2_negative")
    }
    with AnchoredEvidenceFile(ROOT, TRAIN_ARTIFACT) as artifact_file:
        _, artifact = artifact_file.read_regular()
    if artifact["sha256"] != declared["train_artifact"]["sha256"]:
        raise ValueError("pair-interaction train artifact changed")
    manifest, manifest_file = read_json(ROOT, TRAIN_MANIFEST)
    train_summary = manifest.get("train_summary")
    if (
        manifest_file["sha256"] != declared["train_manifest"]["file_sha256"]
        or manifest.get("manifest_sha256") != declared["train_manifest"]["manifest_sha256"]
        or not isinstance(train_summary, Mapping)
        or train_summary.get("trace_sha256") != declared["train_manifest"]["trace_sha256"]
        or train_summary.get("source_sha256_by_group")
        != declared["train_manifest"]["source_sha256_by_group"]
        or manifest.get("validation_or_test_opened") is not False
        or manifest.get("held_out_test_consulted") is not False
    ):
        raise ValueError("pair-interaction train manifest changed")
    archive = opportunity_archive_evidence(data_root)
    if (
        archive["sha256"] != declared["archive"]["sha256"]
        or archive["size_bytes"] != declared["archive"]["size_bytes"]
    ):
        raise ValueError("pair-interaction archive binding changed")
    return {
        "reports": reports,
        "train_artifact": artifact,
        "train_manifest": manifest_file,
        "archive": archive,
    }


def _train_runs(data: object) -> tuple[OpportunityTrainRun, ...]:
    """Convert only validated train-design ranges into the unbound-core record type."""

    validate_opportunity_gate_data(data, "train_design")
    normalized = data.normalized_copy()
    if normalized.normalization is None:
        raise ValueError("pair-interaction train-only normalization is unavailable")
    ranges = data.metadata.get("group_ranges")
    hashes = data.metadata.get("source", {}).get("data_member_sha256")
    if not isinstance(ranges, list) or not isinstance(hashes, Mapping):
        raise ValueError("pair-interaction train ranges or hashes are unavailable")
    records = []
    for row in ranges:
        if not isinstance(row, Mapping) or int(row.get("subject", -1)) not in (1, 2):
            raise ValueError("pair-interaction train range escaped S1/S2")
        start, stop = int(row["start"]), int(row["stop"])
        file_name = str(row["file_name"])
        records.append(
            OpportunityTrainRun(
                subject=int(row["subject"]),
                run_name=str(row["run"]),
                values=normalized.x[start:stop],
                mask=normalized.mask[start:stop],
                labels=np.asarray(normalized.labels["ML_Both_Arms"][start:stop]),
                source_sha256=str(hashes[file_name]),
            )
        )
    return tuple(records)


def _validated_train_records(data: object) -> tuple:
    records = tuple(_train_runs(data))
    expected = {(subject, name) for subject in (1, 2) for name in RUN_NAMES}
    actual = [(getattr(row, "subject", None), getattr(row, "run_name", None)) for row in records]
    if len(actual) != 12 or set(actual) != expected:
        raise ValueError("pair-interaction lifecycle requires exactly S1/S2 x six runs")
    if any(not _sha256(getattr(row, "source_sha256", None)) for row in records):
        raise ValueError("pair-interaction train member binding is invalid")
    return records


def loaded_access_audit(data: object, records: Sequence[object]) -> dict[str, object]:
    metadata = getattr(data, "metadata", None)
    if (
        not isinstance(metadata, Mapping)
        or metadata.get("gate_phase") != "train_design"
        or metadata.get("allowed_subjects") != [1, 2]
        or metadata.get("held_out_test_consulted") is not False
    ):
        raise ValueError("pair-interaction loader did not attest train-design scope")
    source = metadata.get("source")
    data_members = official_data_members((1, 2))
    metadata_members = [
        f"{ARCHIVE_PREFIX}/column_names.txt",
        f"{ARCHIVE_PREFIX}/label_legend.txt",
    ]
    expected_data_hashes = {
        f"{group}.dat": digest
        for group, digest in FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP.items()
    }
    expected_opened_hashes = {
        metadata_members[0]: COLUMN_SCHEMA_SHA256,
        metadata_members[1]: LABEL_LEGEND_SHA256,
        **{
            member: expected_data_hashes[Path(member).name]
            for member in data_members
        },
    }
    record_hashes = {
        f"S{row.subject}-{row.run_name}": row.source_sha256 for row in records
    }
    if record_hashes != FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP:
        raise ValueError("pair-interaction records differ from frozen train manifest")
    if (
        not isinstance(source, Mapping)
        or source.get("data_members") != data_members
        or source.get("data_member_sha256") != expected_data_hashes
    ):
        raise ValueError("pair-interaction loader differs from frozen train manifest")
    if (
        source.get("metadata_members") != metadata_members
        or source.get("metadata_member_sha256")
        != {"column_names.txt": COLUMN_SCHEMA_SHA256, "label_legend.txt": LABEL_LEGEND_SHA256}
    ):
        raise ValueError("pair-interaction metadata member evidence changed")
    if (
        source.get("opened_members") != metadata_members + data_members
        or source.get("opened_member_sha256") != expected_opened_hashes
    ):
        raise ValueError("pair-interaction opened member audit changed")
    return {
        "loader_calls": [{"phase": "train_design"}],
        "opened_members": metadata_members + data_members,
        "opened_member_sha256": expected_opened_hashes,
        "subjects_opened": [1, 2],
        "run_names_opened": list(RUN_NAMES),
        "s3_reused": False,
        "s4_opened": False,
        "held_out_test_consulted": False,
    }


def write_json_create_once(relative: str | Path, payload: Mapping[str, object]) -> None:
    with AnchoredEvidenceFile(ROOT, relative) as evidence:
        evidence.publish_json(payload)


def _require_unused_output(plan: Mapping) -> None:
    output_path = str(plan["output"])
    if (
        plan["one_shot"]["policy"]["attempt_path"] != ATTEMPT_PATH
        or plan["one_shot"]["policy"]["result_path"] != output_path
    ):
        raise ValueError("pair-interaction one-shot path binding changed")
    with AnchoredEvidenceFile(ROOT, output_path) as output:
        output.require_absent()
        output.require_absent(f"{output.name}.lease")


def _failure_type(error: BaseException) -> str:
    if isinstance(error, FileNotFoundError):
        return "file_not_found"
    if isinstance(error, PermissionError):
        return "permission_error"
    if isinstance(error, KeyError):
        return "key_error"
    if isinstance(error, TypeError):
        return "type_error"
    if isinstance(error, ValueError):
        return "value_error"
    if isinstance(error, FloatingPointError):
        return "floating_point_error"
    if isinstance(error, MemoryError):
        return "memory_error"
    if isinstance(error, KeyboardInterrupt):
        return "interrupted"
    if isinstance(error, SystemExit):
        return "system_exit"
    if isinstance(error, OSError):
        return "os_error"
    return "unexpected_exception"


def execute_gate(
    contract: Mapping,
    provenance: Mapping,
    *,
    expected_plan_sha256: str,
    expected_source_snapshot_sha256: str | None = None,
    approval_path: str | None = None,
    expected_approval_sha256: str | None = None,
    expected_commit_sha: str | None = None,
    runner_id: str | None = None,
    data_root: str | Path | None = None,
) -> dict:
    """Execute one approved S1/S2 gate; the current frozen contract always refuses."""

    plan = build_dry_plan(contract, provenance, runner_id)
    _validate_plan(plan)
    if plan["execute_authorized"] is not True or plan["ready_to_execute"] is not True:
        raise ValueError("pair-interaction lifecycle is not authorized for execution")
    approval = _validate_expected_bindings(
        plan,
        expected_plan_sha256=expected_plan_sha256,
        expected_source_snapshot_sha256=expected_source_snapshot_sha256,
        approval_path=approval_path,
        expected_approval_sha256=expected_approval_sha256,
        expected_commit_sha=expected_commit_sha,
        runner_id=runner_id,
    )
    _require_unused_output(plan)
    attempt_bindings = AttemptBindings(
        plan_sha256=expected_plan_sha256,
        source_snapshot_sha256=str(expected_source_snapshot_sha256),
        approval_sha256=str(expected_approval_sha256),
        commit_sha=str(expected_commit_sha),
        runner_id=str(runner_id),
    )
    attempt = begin_attempt(ROOT, ATTEMPT_PATH, attempt_bindings)
    started = inspect_attempt(ROOT, ATTEMPT_PATH, expected_bindings=attempt_bindings)
    if started.status != "started" or started.receipt_sha256 != attempt.receipt_sha256:
        attempt.release_lease()
        raise ValueError("pair-interaction started receipt did not reopen")
    stage = "authority_revalidation"
    output: AnchoredEvidenceFile | None = None
    lease: tuple[str, tuple[int, int]] | None = None
    try:
        pre_input_plan = build_dry_plan(contract, provenance, runner_id)
        _validate_plan(pre_input_plan)
        pre_input_approval = _validate_expected_bindings(
            pre_input_plan,
            expected_plan_sha256=expected_plan_sha256,
            expected_source_snapshot_sha256=expected_source_snapshot_sha256,
            approval_path=approval_path,
            expected_approval_sha256=expected_approval_sha256,
            expected_commit_sha=expected_commit_sha,
            runner_id=runner_id,
        )
        if pre_input_plan != plan or pre_input_approval != approval:
            raise ValueError("pair-interaction authority changed before input access")
        stage = "output_lease"
        output = AnchoredEvidenceFile(ROOT, str(plan["output"]))
        output.require_absent()
        lease = output.acquire_lease()
        stage = "input_validation"
        inputs = validate_execution_inputs(plan, data_root=data_root)
        stage = "data_loader"
        data = load_opportunity_gate_data(data_root, phase="train_design")
        records = _validated_train_records(data)
        stage = "access_audit"
        audit = loaded_access_audit(data, records)
        stage = "core_execution"
        unbound = run_opportunity_pair_interaction_gate(records)
        stage = "result_validation"
        result_body, decision = validate_unbound(unbound, contract)
        stage = "binding_revalidation"
        repeated_plan = build_dry_plan(contract, provenance, runner_id)
        _validate_plan(repeated_plan)
        repeated_approval = _validate_expected_bindings(
            repeated_plan,
            expected_plan_sha256=expected_plan_sha256,
            expected_source_snapshot_sha256=expected_source_snapshot_sha256,
            approval_path=approval_path,
            expected_approval_sha256=expected_approval_sha256,
            expected_commit_sha=expected_commit_sha,
            runner_id=runner_id,
        )
        repeated_inputs = validate_execution_inputs(repeated_plan, data_root=data_root)
        if (
            repeated_plan != plan
            or repeated_approval != approval
            or repeated_inputs != inputs
        ):
            raise ValueError("pair-interaction bindings changed during execution")
        result = {
            **plan,
            **result_body,
            "schema": RESULT_SCHEMA,
            "access_audit": audit,
            "execution_binding": {
                "plan_sha256": expected_plan_sha256,
                "approval": approval,
                "inputs": inputs,
                "attempt_path": ATTEMPT_PATH,
                "attempt_receipt_sha256": started.receipt_sha256,
            },
            "decision": decision,
        }
        result["result_sha256"] = canonical_sha256(result)
        stage = "result_publication"
        output.publish_json(result)
        stage = "result_reopen"
        published, evidence = read_json(ROOT, str(plan["output"]))
        if published != result:
            raise ValueError("pair-interaction published result changed on reopen")
        result_binding = ResultBinding(
            path=str(plan["output"]),
            file_sha256=str(evidence["sha256"]),
            canonical_result_sha256=str(result["result_sha256"]),
        )
        stage = "terminal_publication"
        attempt.finish_success(result_binding)
        return published
    except BaseException as error:
        current = inspect_attempt(ROOT, ATTEMPT_PATH, expected_bindings=attempt_bindings)
        if current.status == "started":
            attempt.finish_failure(FailureBinding(stage, _failure_type(error)))
        elif current.status == "terminal_success":
            if current.result is None or current.result.path != str(plan["output"]):
                raise ValueError(
                    "pair-interaction terminal success result binding changed"
                ) from error
            recovered, evidence = read_json(ROOT, current.result.path)
            recovered_body = dict(recovered)
            claimed = recovered_body.pop("result_sha256", None)
            if (
                evidence.get("sha256") != current.result.file_sha256
                or claimed != current.result.canonical_result_sha256
                or canonical_sha256(recovered_body) != claimed
            ):
                raise ValueError(
                    "pair-interaction recovered terminal result changed"
                ) from error
            return recovered
        raise
    finally:
        attempt.release_lease()
        if output is not None:
            if lease is not None:
                output.release_lease(*lease)
            output.close()


__all__ = [
    "ACCESS_POLICY", "APPROVAL_SCHEMA", "ATTEMPT_PATH", "COUNT_KEYS", "DEFAULT_CONTRACT",
    "EXPECTED_BUDGET", "EXPECTED_COUNT_CONSTANTS", "EXPECTED_FLAGS",
    "FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP", "METRIC_KEYS", "PENDING_APPROVAL",
    "ONE_SHOT_POLICY", "PUBLICATION_POLICY", "REQUIRED_APPROVAL",
    "PLAN_SCHEMA", "ROOT", "approval_payload", "build_dry_plan",
    "declared_input_bindings", "evaluate_gate_checks", "execute_gate",
    "lifecycle_source_paths", "load_contract", "loaded_access_audit", "official_data_members",
    "plan_sha256", "validate_execution_inputs", "validate_unbound",
    "write_json_create_once",
]
