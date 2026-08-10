"""Source-bound, write-free planning for the OPPORTUNITY selector gate."""

from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
from typing import Mapping

import yaml

from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.opportunity_selector_gate import FAILURE_SCOPE
from autorole.utils.provenance import file_evidence, source_snapshot


SCHEMA = "autorole.opportunity-local-selector-gate.v1"
PURPOSE = "opportunity_local_selector_gate_contract"
CONTRACT_SHA256 = "4a736a21400fa3245fc3c05ef203e563a5e4106ef59a1230f0b8f81d11a32775"
UPSTREAM_REPORT_SHA256 = "67d6a4dc6acf20f261d48ca5452ba29f7426e9da4b599dbebbc09aee043a5f13"
UPSTREAM_RESULT_SHA256 = "d380ad3206ee773f7e497d8be50b8e033bbc059940cf7002590555636f85a880"
TRAIN_ARTIFACT_SHA256 = "0c5ab6efd94517caa0ac6b47a48088096a97f929bc231c6df191a9760ee07770"
TRAIN_MANIFEST_FILE_SHA256 = "9b756f2317733b7d2a7df64ca80aff1dfba0c1d3f0e7f69d7ee8467077281fda"
TRAIN_MANIFEST_SHA256 = "5bf9d849c418eedc1360b239118e2015360271ac89088577af4596f9f457494b"
TRAIN_TRACE_SHA256 = "c65c188bef54e8598671aa06fdb3dee2d6ac8debc8e0636494944dd3b89de3f8"
SOURCE_PATHS = (
    "scripts/run_opportunity_selector_gate.py",
    "src/autorole/data/opportunity.py",
    "src/autorole/data/opportunity_validation.py",
    "src/autorole/data/types.py",
    "src/autorole/train/opportunity_information_model.py",
    "src/autorole/train/opportunity_information_prepare.py",
    "src/autorole/train/opportunity_information_run.py",
    "src/autorole/train/opportunity_selector_model.py",
    "src/autorole/train/opportunity_selector_gate.py",
    "src/autorole/train/opportunity_selector_contract.py",
    "src/autorole/train/opportunity_selector_run.py",
    "uv.lock",
)


def _repository() -> Path:
    return Path(__file__).resolve().parents[3]


def _hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_contract(contract: Mapping) -> None:
    if (
        contract.get("schema") != SCHEMA
        or contract.get("version") != 1
        or contract.get("exploratory") is not True
        or contract.get("paper_eligible") is not False
        or canonical_sha256(contract) != CONTRACT_SHA256
    ):
        raise ValueError("OPPORTUNITY selector contract differs from frozen design v1")
    if contract.get("authorization", {}).get("upstream_report_sha256") != UPSTREAM_REPORT_SHA256:
        raise ValueError("OPPORTUNITY selector upstream report binding changed")
    if contract.get("authorization", {}).get("upstream_result_sha256") != UPSTREAM_RESULT_SHA256:
        raise ValueError("OPPORTUNITY selector upstream result binding changed")
    if contract.get("split", {}).get("fit_and_crossfit_subjects") != [1, 2]:
        raise ValueError("OPPORTUNITY selector subjects changed")
    if (
        contract.get("split", {}).get("validation_subject_s3_reuse") != "forbidden"
        or contract.get("split", {}).get("reserved_final_test_subjects") != [4]
        or contract.get("split", {}).get("held_out_test_consulted") is not False
    ):
        raise ValueError("OPPORTUNITY selector holdout boundary changed")
    if (
        contract.get("on_pass")
        != "allow_freeze_full_s1_s2_selector_and_q7_bid_parity_before_one_shot_s4"
        or contract.get("on_failure") != FAILURE_SCOPE
    ):
        raise ValueError("OPPORTUNITY selector decision actions changed")
    binding = contract.get("binding")
    if binding != {
        "state": "frozen",
        "frozen_parent_commit": "87f5d6429aa692014377fc1bf61531d4cc2b82f9",
        "execute_subjects": [1, 2],
        "s3_reuse": False,
        "s4_opened": False,
    }:
        raise ValueError("OPPORTUNITY selector frozen binding changed")


def load_opportunity_selector_contract(path: str | Path) -> tuple[dict, dict]:
    source = Path(path).resolve()
    contract = yaml.safe_load(source.read_bytes()) or {}
    if not isinstance(contract, Mapping):
        raise ValueError("OPPORTUNITY selector contract must be a mapping")
    _validate_contract(contract)
    evidence = {
        **file_evidence(source, purpose=PURPOSE),
        "contract_sha256": canonical_sha256(contract),
    }
    return dict(contract), evidence


def _bound_file(path: Path, sha256: str, purpose: str) -> dict:
    evidence = file_evidence(path, purpose=purpose)
    if evidence["sha256"] != sha256:
        raise ValueError(f"OPPORTUNITY selector {purpose} changed")
    return evidence


def _upstream(repository: Path, contract: Mapping) -> dict:
    report_path = repository / str(contract["authorization"]["upstream_report"])
    report_evidence = _bound_file(
        report_path, UPSTREAM_REPORT_SHA256, "upstream_information_result"
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report.get("result_sha256") != UPSTREAM_RESULT_SHA256
        or report.get("decision") != contract["authorization"]["upstream_decision"]
        or report.get("held_out_test_consulted") is not False
    ):
        raise ValueError("OPPORTUNITY selector upstream decision changed")
    train = report.get("train_binding", {})
    if (
        train.get("artifact", {}).get("sha256") != TRAIN_ARTIFACT_SHA256
        or train.get("manifest_sha256") != TRAIN_MANIFEST_SHA256
        or train.get("trace_sha256") != TRAIN_TRACE_SHA256
    ):
        raise ValueError("OPPORTUNITY selector upstream train binding changed")
    artifact = _bound_file(
        repository / "runs/opportunity/_exploratory/opportunity_information_gate_v1_train.npz",
        TRAIN_ARTIFACT_SHA256,
        "upstream_train_artifact",
    )
    manifest = _bound_file(
        repository / "runs/opportunity/_exploratory/opportunity_information_gate_v1_train.json",
        TRAIN_MANIFEST_FILE_SHA256,
        "upstream_train_manifest",
    )
    return {
        "report": report_evidence,
        "result_sha256": UPSTREAM_RESULT_SHA256,
        "train_artifact": artifact,
        "train_manifest": manifest,
        "train_manifest_sha256": TRAIN_MANIFEST_SHA256,
        "train_trace_sha256": TRAIN_TRACE_SHA256,
    }


def _output_path(contract: Mapping, repository: Path) -> str:
    output = Path(str(contract.get("output", {}).get("result", "")))
    allowed = (repository / "runs/opportunity/_exploratory").resolve()
    resolved = (repository / output).resolve()
    if output.is_absolute() or not resolved.is_relative_to(allowed):
        raise ValueError("OPPORTUNITY selector output escapes exploratory directory")
    return str(output)


def opportunity_selector_plan(contract: Mapping, provenance: Mapping) -> dict:
    repository = _repository()
    contract_path = Path(str(provenance.get("path", "")))
    current = yaml.safe_load(contract_path.read_bytes()) or {}
    current_evidence = file_evidence(contract_path, purpose=PURPOSE)
    if (
        current != contract
        or current_evidence["sha256"] != provenance.get("sha256")
        or canonical_sha256(contract) != provenance.get("contract_sha256")
    ):
        raise ValueError("OPPORTUNITY selector contract changed after validation")
    _validate_contract(contract)
    return {
        "schema": "autorole.opportunity-local-selector-plan.v1",
        "contract": {
            **current_evidence,
            "contract_sha256": canonical_sha256(contract),
        },
        "upstream": _upstream(repository, contract),
        "source_snapshot": source_snapshot(repository, SOURCE_PATHS),
        "numeric_runtime": {"numpy_version": version("numpy")},
        "authorized_subjects": [1, 2],
        "s3_reused": False,
        "s4_opened": False,
        "held_out_test_consulted": False,
        "output": _output_path(contract, repository),
        "binding_state": contract["binding"]["state"],
        "ready_to_execute": True,
    }


__all__ = [
    "CONTRACT_SHA256",
    "SOURCE_PATHS",
    "load_opportunity_selector_contract",
    "opportunity_selector_plan",
]
