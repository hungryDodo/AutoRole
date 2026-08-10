"""Write-free, source-bound planning for residual selector v2."""

from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
from typing import Mapping

import yaml

from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.utils.provenance import file_evidence, source_snapshot


SCHEMA = "autorole.opportunity-residual-selector-gate.v2"
PURPOSE = "opportunity_residual_selector_gate_contract"
ROOT = Path(__file__).resolve().parents[3]
V1_RESULT_SHA256 = "cd50d82daf1e374f1c8b091a170b59c8aa43ee2764e86bb3ecde9fd2d49275e3"
UPSTREAM_RESULT_SHA256 = "d380ad3206ee773f7e497d8be50b8e033bbc059940cf7002590555636f85a880"
UPSTREAM_REPORT = "runs/opportunity/_exploratory/opportunity_information_gate_v1.json"
UPSTREAM_REPORT_SHA256 = "67d6a4dc6acf20f261d48ca5452ba29f7426e9da4b599dbebbc09aee043a5f13"
V1_REPORT = "runs/opportunity/_exploratory/opportunity_local_selector_gate_v1.json"
V1_REPORT_SHA256 = "c468a28f64cd0bc1d7b013632a5b0934cc4f8c5f7c37827ffc583f13b9bdc127"
ARCHIVE_SHA256 = "3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0"
ARCHIVE_SIZE = 306636009
TRAIN_ARTIFACT = "runs/opportunity/_exploratory/opportunity_information_gate_v1_train.npz"
TRAIN_ARTIFACT_SHA256 = "0c5ab6efd94517caa0ac6b47a48088096a97f929bc231c6df191a9760ee07770"
TRAIN_MANIFEST = "runs/opportunity/_exploratory/opportunity_information_gate_v1_train.json"
TRAIN_MANIFEST_SHA256 = "9b756f2317733b7d2a7df64ca80aff1dfba0c1d3f0e7f69d7ee8467077281fda"
TRAIN_MANIFEST_INTERNAL_SHA256 = "5bf9d849c418eedc1360b239118e2015360271ac89088577af4596f9f457494b"
TRAIN_TRACE_SHA256 = "c65c188bef54e8598671aa06fdb3dee2d6ac8debc8e0636494944dd3b89de3f8"
YAML_CANONICAL_SHA256 = "55285a2cf380ba6c5fd44227172bc1d8037b81258b0f62f602f035d885f4d7fe"
YAML_FILE_SHA256 = "78c9aadbb09a0becd044584a1c2ed45bff0192b63691b63ac647e3f9884419a4"
ARCHIVE_PATH = "/home/dodo/projects/datasets/opportunity/_downloads/opportunity_activity_recognition.zip"
OUTPUT = "runs/opportunity/_exploratory/opportunity_residual_selector_gate_v2.json"
CLASS_CODES = [0, 404505, 404508, 404511, 404516, 404517, 404519, 404520, 405506, 406505, 406508, 406511, 406516, 406517, 406519, 406520, 407521, 408512]
SOURCE_PATHS = (
    "src/autorole/data/opportunity.py",
    "src/autorole/data/opportunity_validation.py",
    "src/autorole/data/types.py",
    "src/autorole/train/opportunity_information_model.py",
    "src/autorole/train/opportunity_information_prepare.py",
    "src/autorole/train/opportunity_information_run.py",
    "src/autorole/train/opportunity_selector_model.py",
    "src/autorole/train/opportunity_selector_gate.py",
    "src/autorole/train/opportunity_residual_model.py",
    "src/autorole/train/opportunity_residual_gate.py",
    "src/autorole/train/opportunity_residual_contract.py",
    "src/autorole/train/opportunity_residual_run.py",
    "src/autorole/train/opportunity_selector_contract.py",
    "src/autorole/hardware/capacity_estimates.py",
    "src/autorole/utils/provenance.py",
    "scripts/run_opportunity_residual_gate.py",
    "uv.lock",
)


def _mapping(value: object, name: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise ValueError(f"residual contract section {name} is missing")
    return value


def _file(path: Path, sha: str | None, purpose: str) -> dict:
    evidence = file_evidence(path, purpose=purpose)
    if sha is not None and evidence["sha256"] != sha:
        raise ValueError(f"residual {purpose} changed")
    return evidence


def _validate_contract(contract: Mapping) -> None:
    if contract.get("schema") != SCHEMA or contract.get("version") != 2:
        raise ValueError("unsupported residual selector contract schema")
    if contract.get("exploratory") is not True or contract.get("paper_eligible") is not False:
        raise ValueError("residual selector must remain exploratory")
    binding = _mapping(contract.get("binding"), "binding")
    if binding != {"state": "frozen", "frozen_parent_commit": "8a2f0eef19728914b1174c94b41fad2adf175c63", "execute_subjects": [1, 2], "s3_reuse": False, "s4_opened": False}:
        raise ValueError("residual selector frozen binding changed")
    split = _mapping(contract.get("split"), "split")
    if split.get("fit_and_crossfit_subjects") != [1, 2] or split.get("validation_subject_s3_reuse") != "forbidden":
        raise ValueError("residual selector subject boundary changed")
    if split.get("reserved_final_test_subjects") != [4] or split.get("held_out_test_consulted") is not False:
        raise ValueError("residual selector test boundary changed")
    auth = _mapping(contract.get("authorization"), "authorization")
    expected_auth = {
        "upstream_task_report": UPSTREAM_REPORT,
        "upstream_task_report_sha256": UPSTREAM_REPORT_SHA256,
        "upstream_task_result_sha256": UPSTREAM_RESULT_SHA256,
        "v1_report": V1_REPORT,
        "v1_report_sha256": V1_REPORT_SHA256,
        "v1_result_sha256": V1_RESULT_SHA256,
        "v1_decision": "reject_v1_shared_additive_scalar_bidder_only",
        "post_v1_route_selection": True,
    }
    if any(auth.get(key) != value for key, value in expected_auth.items()):
        raise ValueError("residual selector must be downstream of the v1 negative")
    selector = _mapping(contract.get("selector"), "selector")
    expected_selector = {
        "family": "static_anchored_shared_additive_scalar_residual_ridge",
        "score_formula": "pair_bias_target_pair_plus_reporter_residual_bid_sum",
        "pair_score_evaluation": "enumerate_all_six_pairs_then_argmax",
        "pair_bias_formula": "negative_outer_fit_ten_group_nested_oof_weighted_group_macro_pair_loss",
        "pair_bias_shape": [5, 6],
        "pair_bias_constants_per_outer_fold": 30,
        "residual_training_target": "original_local_minus_pair_utility_minus_exact_pair_bias",
        "zero_residual_contract": "exact_outer_train_static_schedule",
        "ridge_lambda": 0.001,
        "top_k": 2,
    }
    if any(selector.get(key) != value for key, value in expected_selector.items()):
        raise ValueError("residual pair-bias shape changed")
    budget = _mapping(contract.get("budget"), "budget")
    expected_budget = {
        "accounting_unit": "per_target_counterfactual_window",
        "candidates_per_target": 4,
        "selected_payload_reporters_k": 2,
        "task_dependent_bid_scalars_per_window": 4,
        "selected_pair_control_fields_per_window": 1,
        "target_pair_bias_constants": 30,
        "target_pair_edges_evaluated_per_window": 6,
        "decoder_forwards_per_window": 1,
        "communication_equal_to_v1": True,
        "target_selection_compute_equal_to_v1": False,
        "compute_airtime_or_energy_equality_claim": False,
    }
    if any(budget.get(key) != value for key, value in expected_budget.items()):
        raise ValueError("residual communication budget is not v1-equivalent")
    gate = _mapping(contract.get("gate"), "gate")
    expected_gate = {
        "min_learned_relative_gain": 0.03,
        "min_oracle_headroom_recovery_fraction": 0.25,
        "min_held_run_name_fold_wins": 4,
        "expected_held_run_name_folds": 6,
        "min_subject_run_wins": 8,
        "expected_subject_runs": 12,
        "min_subject_run_target_wins": 36,
        "expected_subject_run_target_groups": 60,
        "min_adjacent_pair_change_fraction": 0.20,
        "min_gain_over_identity_only": 0.01,
        "min_gain_over_clock_only": 0.01,
        "min_gain_over_schedule_shift_p95": 0.01,
        "max_schedule_shift_retained_positive_gain": 0.50,
        "require_all_metrics_finite": True,
        "require_all_checks": True,
    }
    if any(gate.get(key) != value for key, value in expected_gate.items()):
        raise ValueError("residual gate thresholds changed")
    claims = _mapping(contract.get("claims"), "claims")
    if claims.get("held_out_test_consulted") is not False or claims.get("confirmatory_validation") is not False:
        raise ValueError("residual claim boundary changed")
    if contract.get("on_pass") != "allow_only_source_bound_lifecycle_freeze_for_residual_v2_host_mechanism_review" or contract.get("on_failure") != "reject_static_anchored_additive_residual_v2_family":
        raise ValueError("residual failure scope changed")
    shift = _mapping(contract.get("schedule_temporal_shift"), "schedule_temporal_shift")
    if shift.get("seed") != 73 or shift.get("replicates") != 256 or shift.get("shifts_nonzero") is not True or shift.get("percentile_method") != "numpy_linear":
        raise ValueError("residual temporal-shift null changed")
    forbidden = selector.get("forbidden_execution_inputs")
    if forbidden != ["target_current_64", "other_reporter_state", "task_label", "six_pair_predictions", "six_pair_losses", "oracle_pair"]:
        raise ValueError("residual actor forbidden-input boundary changed")
    if selector.get("pair_bias_forbidden_sources") != ["outer_held_values", "outer_held_labels", "outer_held_decoder", "all_twelve_group_weights", "s3", "s4", "test"]:
        raise ValueError("residual pair-bias source boundary changed")
    if _mapping(contract.get("output"), "output").get("result") != OUTPUT:
        raise ValueError("residual output path changed")
    source = _mapping(contract.get("source"), "source")
    if source.get("dataset") != "uci_opportunity_upper_body_imu" or source.get("archive_sha256") != ARCHIVE_SHA256 or source.get("archive_size_bytes") != ARCHIVE_SIZE or source.get("node_ids") != ["BACK", "RUA", "RLA", "LUA", "LLA"] or source.get("label_name") != "ML_Both_Arms" or source.get("class_codes") != CLASS_CODES:
        raise ValueError("residual archive binding changed")
    if _mapping(source.get("normalization"), "source.normalization").get("fit_split") != "train_only_s1_s2":
        raise ValueError("residual normalization boundary changed")


def load_opportunity_residual_contract(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).resolve()
    contract = yaml.safe_load(source.read_bytes()) or {}
    if not isinstance(contract, Mapping):
        raise ValueError("residual selector contract must be a mapping")
    _validate_contract(contract)
    evidence = file_evidence(source, purpose=PURPOSE)
    if evidence["sha256"] != YAML_FILE_SHA256 or canonical_sha256(contract) != YAML_CANONICAL_SHA256:
        raise ValueError("residual YAML is not the externally frozen design")
    return dict(contract), {**evidence, "contract_sha256": canonical_sha256(contract)}


def _upstream(repository: Path, contract: Mapping) -> dict:
    auth = _mapping(contract["authorization"], "authorization")
    task_path = repository / UPSTREAM_REPORT
    task = _file(task_path, UPSTREAM_REPORT_SHA256, "upstream task report")
    report = json.loads(task_path.read_text(encoding="utf-8"))
    if report.get("result_sha256") != UPSTREAM_RESULT_SHA256 or report.get("decision") != auth["upstream_task_decision"] or report.get("held_out_test_consulted") is not False:
        raise ValueError("upstream task evidence is inconsistent")
    v1_path = repository / V1_REPORT
    v1_file = _file(v1_path, V1_REPORT_SHA256, "v1 negative report")
    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    if (
        v1.get("result_sha256") != V1_RESULT_SHA256
        or v1.get("decision") != auth["v1_decision"]
        or v1.get("authorized_subjects") != [1, 2]
        or v1.get("s3_reused") is not False
        or v1.get("s4_opened") is not False
        or v1.get("held_out_test_consulted") is not False
    ):
        raise ValueError("v1 negative evidence is inconsistent")
    train = _mapping(report.get("train_binding"), "upstream train binding")
    artifact = _file(repository / TRAIN_ARTIFACT, TRAIN_ARTIFACT_SHA256, "train artifact")
    manifest_path = repository / TRAIN_MANIFEST
    manifest = _file(manifest_path, TRAIN_MANIFEST_SHA256, "train manifest")
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest_data.get("manifest_sha256") != TRAIN_MANIFEST_INTERNAL_SHA256 or manifest_data.get("train_summary", {}).get("trace_sha256") != TRAIN_TRACE_SHA256 or train.get("artifact", {}).get("sha256") != TRAIN_ARTIFACT_SHA256 or train.get("manifest_sha256") != TRAIN_MANIFEST_INTERNAL_SHA256 or train.get("trace_sha256") != TRAIN_TRACE_SHA256 or manifest_data.get("held_out_test_consulted") is not False or manifest_data.get("validation_or_test_opened") is not False:
        raise ValueError("train manifest internal binding is inconsistent")
    archive = _file(Path(ARCHIVE_PATH), ARCHIVE_SHA256, "official archive")
    if archive["size_bytes"] != ARCHIVE_SIZE:
        raise ValueError("official archive size changed")
    return {"upstream_task": task, "v1_negative": v1_file, "upstream_result_sha256": UPSTREAM_RESULT_SHA256, "v1_result_sha256": V1_RESULT_SHA256, "archive": archive, "train_artifact": artifact, "train_manifest": manifest, "train_manifest_sha256": train["manifest_sha256"], "train_trace_sha256": train["trace_sha256"]}


def _output_path(contract: Mapping, repository: Path) -> str:
    output = Path(str(_mapping(contract.get("output"), "output").get("result", "")))
    allowed = (repository / "runs/opportunity/_exploratory").resolve()
    resolved = (repository / output).resolve()
    if output.is_absolute() or not resolved.is_relative_to(allowed):
        raise ValueError("residual output escapes exploratory directory")
    for parent in (resolved, *resolved.parents):
        if parent == allowed.parent:
            break
        if parent.is_symlink():
            raise ValueError("residual output traverses a symlink")
    return str(output)


def opportunity_residual_plan(contract: Mapping, provenance: Mapping) -> dict:
    repository = ROOT
    contract_path = Path(str(provenance.get("path", ""))).resolve()
    current = yaml.safe_load(contract_path.read_bytes()) or {}
    current_evidence = file_evidence(contract_path, purpose=PURPOSE)
    if current != contract or current_evidence["sha256"] != provenance.get("sha256") or canonical_sha256(contract) != provenance.get("contract_sha256"):
        raise ValueError("residual contract changed after validation")
    _validate_contract(contract)
    if current_evidence["sha256"] != YAML_FILE_SHA256 or canonical_sha256(contract) != YAML_CANONICAL_SHA256:
        raise ValueError("residual contract was re-signed or replaced")
    return {
        "schema": "autorole.opportunity-residual-selector-plan.v2",
        "contract": {**current_evidence, "contract_sha256": canonical_sha256(contract)},
        "upstream": _upstream(repository, contract),
        "source_snapshot": source_snapshot(repository, SOURCE_PATHS),
        "numeric_runtime": {"numpy_version": version("numpy")},
        "authorized_subjects": [1, 2], "s3_reused": False, "s4_opened": False,
        "held_out_test_consulted": False, "archive_members_opened": False,
        "output": _output_path(contract, repository),
        "binding_state": "frozen",
        "ready_to_execute": True,
    }


__all__ = ["load_opportunity_residual_contract", "opportunity_residual_plan"]
