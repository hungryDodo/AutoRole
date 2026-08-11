"""Write-free, data-free planning contract for OPPORTUNITY v3."""

from __future__ import annotations

import ast
from copy import deepcopy
from pathlib import Path
import subprocess
from typing import Mapping

import yaml

from autorole.train.opportunity_pair_interaction_environment import (
    FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP,
    numeric_runtime_evidence,
)
from autorole.train.opportunity_pair_interaction_authority import (
    AUTHORIZED_FIELD_VALUES,
    FORMAL_RUNNER_ID,
    validate_authorized_successor,
)
from autorole.train.opportunity_pair_interaction_decision import (
    FAILURE_SCOPE,
    NON_GATING_DIAGNOSTICS,
    PASS_SCOPE,
    REFERENCE_ARM,
)
from autorole.train.opportunity_pair_interaction_publication import canonical_sha256
from autorole.train.one_shot_attempt import THREAT_MODEL as ATTEMPT_THREAT_MODEL
from autorole.utils.provenance import file_evidence, source_snapshot


SCHEMA = "autorole.opportunity-pair-interaction-gate.v3"
PLAN_SCHEMA = "autorole.opportunity-pair-interaction-plan.v3"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT = ROOT / "configs/experiments/opportunity_pair_interaction_gate_v3.yaml"
AUTHORIZED_CONTRACT = (
    ROOT / "configs/experiments/opportunity_pair_interaction_gate_v3_authorized.yaml"
)
CONTRACT_FILE_SHA256 = "6c4eae979b02273c0d0d9855c9bfbfc143b2a0dfc25bfba14a5be0cf07b03775"
CONTRACT_CANONICAL_SHA256 = "3aaed539dd10a5c4a656edbcce4994232a46f8255beaa97b1c213b42d4840267"
AUTHORIZED_CONTRACT_FILE_SHA256 = (
    "9da932cf3fd6c775fa829e1e56364d89974e842dd83a4b1a732847f492f19e5a"
)
AUTHORIZED_CONTRACT_CANONICAL_SHA256 = (
    "ba4c2ffba684b22db43d310986d76fd529120dbd3fbc9fde5375c5d8adc89273"
)

TASK_REPORT = "runs/opportunity/_exploratory/opportunity_information_gate_v1.json"
TASK_REPORT_SHA256 = "67d6a4dc6acf20f261d48ca5452ba29f7426e9da4b599dbebbc09aee043a5f13"
TASK_RESULT_SHA256 = "d380ad3206ee773f7e497d8be50b8e033bbc059940cf7002590555636f85a880"
V1_REPORT = "runs/opportunity/_exploratory/opportunity_local_selector_gate_v1.json"
V1_REPORT_SHA256 = "c468a28f64cd0bc1d7b013632a5b0934cc4f8c5f7c37827ffc583f13b9bdc127"
V1_RESULT_SHA256 = "cd50d82daf1e374f1c8b091a170b59c8aa43ee2764e86bb3ecde9fd2d49275e3"
V2_REPORT = "runs/opportunity/_exploratory/opportunity_residual_selector_gate_v2.json"
V2_REPORT_SHA256 = "94ae25a5df0ffc6dd019cb0a86146b1e126f80625da9b18f91a128217ef8eceb"
V2_RESULT_SHA256 = "58acd4041dd1b6da5e47c0dcc4f68627899d8e51fe6ccd8238f40fc67f1af8d3"
TRAIN_ARTIFACT = "runs/opportunity/_exploratory/opportunity_information_gate_v1_train.npz"
TRAIN_ARTIFACT_SHA256 = "0c5ab6efd94517caa0ac6b47a48088096a97f929bc231c6df191a9760ee07770"
TRAIN_MANIFEST = "runs/opportunity/_exploratory/opportunity_information_gate_v1_train.json"
TRAIN_MANIFEST_FILE_SHA256 = "9b756f2317733b7d2a7df64ca80aff1dfba0c1d3f0e7f69d7ee8467077281fda"
TRAIN_MANIFEST_SHA256 = "5bf9d849c418eedc1360b239118e2015360271ac89088577af4596f9f457494b"
TRAIN_TRACE_SHA256 = "c65c188bef54e8598671aa06fdb3dee2d6ac8debc8e0636494944dd3b89de3f8"

ACCESS_POLICY = {
    "loader_phase": "train_design",
    "subjects": [1, 2],
    "s3_reuse": False,
    "s4_opened": False,
    "held_out_test_consulted": False,
}
PENDING_APPROVAL = {"state": "pending_independent_review", "artifact": None}
REQUIRED_APPROVAL = {"state": "required_external_artifact", "artifact": None}
PUBLICATION_POLICY = {
    "threat_model": "single_writer_linkat_linearization_v1",
    "linearization_point": "no_replace_linkat_on_verified_canonical_parent_fd",
    "pre_linearization_guarantee": (
        "reject_temp_name_and_parent_or_intermediate_substitution"
    ),
    "post_linearization_same_uid_namespace_mutation": (
        "external_availability_mutation_not_return_time_guarantee"
    ),
    "consumer_validation": "reopen_canonical_path_and_verify_expected_sha256",
    "formal_operations_requirement": "no_concurrent_same_uid_namespace_mutator",
}
OUTPUT_PATH = "runs/opportunity/_exploratory/opportunity_pair_interaction_gate_v3.json"
ATTEMPT_PATH = (
    "runs/opportunity/_exploratory/"
    "opportunity_pair_interaction_gate_v3.attempt.json"
)
ONE_SHOT_POLICY = {
    "schema": "autorole.opportunity-pair-interaction-one-shot-policy.v1",
    "attempt_path": ATTEMPT_PATH,
    "terminal_path": ATTEMPT_PATH.replace(
        ".attempt.json", ".attempt.terminal.json"
    ),
    "result_path": OUTPUT_PATH,
    "started_before": [
        "validate_execution_inputs",
        "opportunity_archive_evidence",
        "load_opportunity_gate_data",
    ],
    "retry_after_started": "forbidden",
    "crash_recovery": "permanent_started_blocks_retry",
    "scientific_outcomes": {"PASS": "terminal_success", "FAIL": "terminal_success"},
    "exceptions": "controlled_stage_and_type_terminal_failure",
    "output_lease": "mutual_exclusion_only_not_one_shot_authority",
    "threat_model": ATTEMPT_THREAT_MODEL,
    "pre_input_revalidation": "plan_source_approval_commit_and_runner_after_started",
    "formal_operations_requirement": (
        "no_concurrent_same_uid_namespace_repository_or_approval_mutator"
    ),
    "formal_runner_id": FORMAL_RUNNER_ID,
    "formal_entrypoint": "scripts/capture_opportunity_pair_interaction_gate.py",
    "capture_intent_path": (
        "runs/opportunity/_exploratory/"
        "opportunity_pair_interaction_gate_v3.capture.intent.json"
    ),
    "capture_terminal_path": (
        "runs/opportunity/_exploratory/"
        "opportunity_pair_interaction_gate_v3.capture.terminal.json"
    ),
}

_STATIC_SOURCE_PATHS = (
    "pyproject.toml",
    "scripts/capture_opportunity_pair_interaction_gate.py",
    "scripts/create_opportunity_pair_interaction_approval.py",
    "scripts/run_opportunity_pair_interaction_gate.py",
    "uv.lock",
)
_SOURCE_ENTRY_MODULES = (
    "autorole.train.opportunity_pair_interaction_approval",
    "autorole.train.opportunity_pair_interaction_capture",
    "autorole.train.opportunity_pair_interaction_contract",
    "autorole.train.opportunity_pair_interaction_lifecycle",
    "autorole.train.opportunity_pair_interaction_gate",
)


def _mapping(value: object, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"pair-interaction contract section {name} is missing")
    return value


def _contract_profile(path: Path) -> str:
    resolved = path.resolve()
    if resolved == DEFAULT_CONTRACT.resolve():
        return "design"
    if resolved == AUTHORIZED_CONTRACT.resolve():
        return "authorized"
    raise ValueError("pair-interaction contract is not an approved contract path")


def _validate_contract(contract: Mapping, profile: str = "design") -> None:
    if profile not in {"design", "authorized"}:
        raise ValueError("pair-interaction contract profile is invalid")
    if (
        contract.get("schema") != SCHEMA
        or contract.get("version") != 3
        or contract.get("exploratory") is not True
        or contract.get("paper_eligible") is not False
    ):
        raise ValueError("unsupported pair-interaction v3 contract")
    source = _mapping(contract.get("source"), "source")
    if (
        source.get("fit_and_crossfit_subjects") != [1, 2]
        or source.get("validation_subject_s3_reuse") != "forbidden"
        or source.get("reserved_final_test_subjects") != [4]
        or source.get("held_out_test_consulted") is not False
    ):
        raise ValueError("pair-interaction subject boundary changed")
    training = _mapping(contract.get("training"), "training")
    training_state = (
        "deterministic_fit_protocol_frozen_no_s1_s2_execution_authority"
        if profile == "design"
        else AUTHORIZED_FIELD_VALUES[("training", "state")]
    )
    if training.get("state") != training_state or training.get(
        "seed_or_dimension_sweep"
    ) != "forbidden":
        raise ValueError("pair-interaction training authority changed")
    binding = _mapping(contract.get("binding"), "binding")
    expected_binding = (
        {
            "state": "design_only_pending_source_and_lifecycle_hashes",
            "execute_authorized": False,
        }
        if profile == "design"
        else {"state": "frozen", "execute_authorized": True}
    )
    if binding != expected_binding:
        if profile == "design":
            raise ValueError("pair-interaction execution must remain unauthorized")
        raise ValueError("pair-interaction execution binding changed")
    if (
        contract.get("on_pass") != PASS_SCOPE
        or contract.get("on_failure") != FAILURE_SCOPE
    ):
        raise ValueError("pair-interaction decision actions changed")
    gate = _mapping(contract.get("gate"), "gate")
    if gate != {
        "reference_arm": REFERENCE_ARM,
        "primary_threshold_conjunction": {
            "learned_relative_gain_min": 0.03,
            "minimum_run_wins": 9,
            "total_runs": 12,
            "minimum_fold_wins": 5,
            "total_folds": 6,
            "oracle_headroom_recovery_min": 0.20,
            "temporal_shift_retained_positive_gain_max": 0.30,
        },
        "non_gating_diagnostics": list(NON_GATING_DIAGNOSTICS),
        "historical_v1_v2_ablation_metrics_recomputed": False,
        "require_all_checks": True,
        "failure_scope": FAILURE_SCOPE,
    }:
        raise ValueError("pair-interaction G2 decision contract changed")
    historical = _mapping(contract.get("historical_context"), "historical_context")
    if historical != {
        "additive_v1": {
            "status": "historical_hash_context_only",
            "report_sha256": V1_REPORT_SHA256,
            "result_sha256": V1_RESULT_SHA256,
            "arm_recomputed_by_v3_core": False,
        },
        "residual_v2": {
            "status": "historical_hash_context_only",
            "report_sha256": V2_REPORT_SHA256,
            "result_sha256": V2_RESULT_SHA256,
            "arm_recomputed_by_v3_core": False,
        },
    }:
        raise ValueError("pair-interaction historical context changed")
    output = _mapping(contract.get("output"), "output")
    expected_output = {
        "result": OUTPUT_PATH,
        **{f"publication_{key}": value for key, value in PUBLICATION_POLICY.items()},
    }
    if output != expected_output:
        raise ValueError("pair-interaction publication threat model changed")
    if profile == "authorized":
        design = yaml.safe_load(DEFAULT_CONTRACT.read_bytes()) or {}
        design_evidence = file_evidence(
            DEFAULT_CONTRACT, purpose="opportunity_pair_interaction_v3_design_contract"
        )
        if (
            not isinstance(design, Mapping)
            or design_evidence["sha256"] != CONTRACT_FILE_SHA256
            or canonical_sha256(design) != CONTRACT_CANONICAL_SHA256
        ):
            raise ValueError("pair-interaction frozen design contract changed")
        validate_authorized_successor(design, contract)
    expected_canonical = (
        CONTRACT_CANONICAL_SHA256
        if profile == "design"
        else AUTHORIZED_CONTRACT_CANONICAL_SHA256
    )
    if canonical_sha256(contract) != expected_canonical:
        raise ValueError("pair-interaction v3 contract differs from frozen design")


def load_contract(path: str | Path = DEFAULT_CONTRACT) -> tuple[dict, dict]:
    source = Path(path).resolve()
    profile = _contract_profile(source)
    contract = yaml.safe_load(source.read_bytes()) or {}
    if not isinstance(contract, Mapping):
        raise ValueError("pair-interaction v3 contract must be a mapping")
    _validate_contract(contract, profile)
    evidence = file_evidence(source, purpose="opportunity_pair_interaction_v3_contract")
    expected_file = (
        CONTRACT_FILE_SHA256
        if profile == "design"
        else AUTHORIZED_CONTRACT_FILE_SHA256
    )
    if evidence["sha256"] != expected_file:
        raise ValueError("pair-interaction v3 contract file changed")
    return dict(contract), {
        **evidence,
        "contract_sha256": canonical_sha256(contract),
    }


def declared_input_bindings() -> dict[str, object]:
    """Return frozen declarations without touching result files or the archive."""

    return {
        "archive": {
            "sha256": "3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0",
            "size_bytes": 306_636_009,
        },
        "task_information": {
            "path": TASK_REPORT,
            "file_sha256": TASK_REPORT_SHA256,
            "result_sha256": TASK_RESULT_SHA256,
            "decision": "allow_one_local_observation_selector_feasibility_gate",
        },
        "additive_v1_negative": {
            "path": V1_REPORT,
            "file_sha256": V1_REPORT_SHA256,
            "result_sha256": V1_RESULT_SHA256,
            "decision": "reject_v1_shared_additive_scalar_bidder_only",
        },
        "residual_v2_negative": {
            "path": V2_REPORT,
            "file_sha256": V2_REPORT_SHA256,
            "result_sha256": V2_RESULT_SHA256,
            "decision": "reject_static_anchored_additive_residual_v2_family",
        },
        "train_artifact": {"path": TRAIN_ARTIFACT, "sha256": TRAIN_ARTIFACT_SHA256},
        "train_manifest": {
            "path": TRAIN_MANIFEST,
            "file_sha256": TRAIN_MANIFEST_FILE_SHA256,
            "manifest_sha256": TRAIN_MANIFEST_SHA256,
            "trace_sha256": TRAIN_TRACE_SHA256,
            "source_sha256_by_group": dict(FROZEN_TRAIN_SOURCE_SHA256_BY_GROUP),
        },
    }


def _module_index(repository: Path) -> dict[str, Path]:
    modules = {}
    for path in (repository / "src").rglob("*.py"):
        parts = path.relative_to(repository / "src").with_suffix("").parts
        modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    return modules


def _resolve_import(current: str, level: int, name: str) -> str:
    if level == 0:
        return name
    parts = current.split(".")[:-1]
    return ".".join(parts[: len(parts) - level + 1] + ([name] if name else []))


def lifecycle_source_paths(repository: Path = ROOT) -> tuple[str, ...]:
    """Compute the complete static AutoRole import closure of the lifecycle."""

    modules = _module_index(repository)
    pending = list(_SOURCE_ENTRY_MODULES)
    visited: set[str] = set()
    while pending:
        module = pending.pop()
        if module in visited or module not in modules:
            continue
        visited.add(module)
        parts = module.split(".")
        pending.extend(
            name
            for end in range(1, len(parts))
            if (name := ".".join(parts[:end])) in modules
        )
        tree = ast.parse(modules[module].read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names if alias.name.startswith("autorole."))
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_import(module, node.level, node.module or "")
                if base.startswith("autorole."):
                    pending.append(base)
                pending.extend(
                    f"{base}.{alias.name}"
                    for alias in node.names
                    if f"{base}.{alias.name}" in modules
                )
    return tuple(sorted(modules[name].relative_to(repository).as_posix() for name in visited))


def repository_identity(
    repository: Path = ROOT, runner_id: str | None = None
) -> dict[str, object]:
    """Bind a named runner to the exact Git HEAD and tracked/untracked cleanliness."""

    def git(*arguments: str) -> str:
        completed = subprocess.run(
            ["git", *arguments], cwd=repository, check=False,
            capture_output=True, text=True,
        )
        if completed.returncode != 0:
            raise ValueError("pair-interaction repository identity is unavailable")
        return completed.stdout.strip()

    commit_sha = git("rev-parse", "--verify", "HEAD")
    if (
        len(commit_sha) not in (40, 64)
        or any(character not in "0123456789abcdef" for character in commit_sha)
    ):
        raise ValueError("pair-interaction repository commit identity is invalid")
    status = git("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "commit_sha": commit_sha,
        "runner_id": runner_id,
        "working_tree_clean": not bool(status),
    }


def _output_path(contract: Mapping) -> str:
    raw = str(_mapping(contract.get("output"), "output").get("result", ""))
    path = Path(raw)
    prefix = ("runs", "opportunity", "_exploratory")
    if path.is_absolute() or ".." in path.parts or tuple(path.parts[:3]) != prefix:
        raise ValueError("pair-interaction output escapes exploratory directory")
    return path.as_posix()


def build_dry_plan(
    contract: Mapping, provenance: Mapping, runner_id: str | None = None
) -> dict[str, object]:
    """Build a deterministic G1 plan without opening any dataset/result input."""

    current_path = Path(str(provenance.get("path", ""))).resolve()
    profile = _contract_profile(current_path)
    current = yaml.safe_load(current_path.read_bytes()) or {}
    evidence = file_evidence(current_path, purpose="opportunity_pair_interaction_v3_contract")
    if (
        current != contract
        or evidence["sha256"] != provenance.get("sha256")
        or canonical_sha256(contract) != provenance.get("contract_sha256")
    ):
        raise ValueError("pair-interaction contract changed after validation")
    _validate_contract(contract, profile)
    identity_before = repository_identity(ROOT, runner_id)
    contract_relative = current_path.relative_to(ROOT).as_posix()
    design_dependency = (
        (DEFAULT_CONTRACT.relative_to(ROOT).as_posix(),)
        if profile == "authorized"
        else ()
    )
    sources = source_snapshot(
        ROOT,
        (
            contract_relative,
            *design_dependency,
            *_STATIC_SOURCE_PATHS,
            *lifecycle_source_paths(),
        ),
    )
    lock = file_evidence(ROOT / "uv.lock", purpose="locked_python_dependencies")
    binding = _mapping(contract.get("binding"), "binding")
    authorized = binding.get("execute_authorized") is True
    identity = repository_identity(ROOT, runner_id)
    if identity != identity_before:
        raise ValueError("pair-interaction repository changed during plan construction")
    identity_ready = (
        identity["working_tree_clean"] is True
        and identity["runner_id"] == FORMAL_RUNNER_ID
    )
    return {
        "schema": PLAN_SCHEMA,
        "contract": {**evidence, "contract_sha256": canonical_sha256(contract)},
        "declared_inputs": declared_input_bindings(),
        "source_snapshot": sources,
        "dependency_lock": lock,
        "numeric_runtime": numeric_runtime_evidence(),
        "access_policy": dict(ACCESS_POLICY),
        "output": _output_path(contract),
        "publication": dict(PUBLICATION_POLICY),
        "one_shot": {
            "policy": deepcopy(ONE_SHOT_POLICY),
            "execution_identity": identity,
        },
        "binding_state": binding["state"],
        "execution_approval": dict(REQUIRED_APPROVAL if authorized else PENDING_APPROVAL),
        "execute_authorized": authorized,
        "ready_to_execute": (
            authorized and binding["state"] == "frozen" and identity_ready
        ),
    }


__all__ = [
    "ACCESS_POLICY",
    "AUTHORIZED_CONTRACT",
    "AUTHORIZED_CONTRACT_CANONICAL_SHA256",
    "AUTHORIZED_CONTRACT_FILE_SHA256",
    "CONTRACT_CANONICAL_SHA256",
    "CONTRACT_FILE_SHA256",
    "DEFAULT_CONTRACT",
    "ATTEMPT_PATH",
    "ONE_SHOT_POLICY",
    "OUTPUT_PATH",
    "PENDING_APPROVAL",
    "PUBLICATION_POLICY",
    "REQUIRED_APPROVAL",
    "PLAN_SCHEMA",
    "ROOT",
    "build_dry_plan",
    "declared_input_bindings",
    "lifecycle_source_paths",
    "load_contract",
    "repository_identity",
]
