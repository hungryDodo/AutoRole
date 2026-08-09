"""Strict measured-energy evidence for deployable candidate reports."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

from autorole.train.deployable_contracts import RESOURCE_KERNELS
from autorole.utils.provenance import verify_file_evidence


def _sha256(value: object, label: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return text


def _finite_metric(metrics: Mapping[str, object], name: str, *, positive: bool) -> float:
    value = float(metrics.get(name, float("nan")))
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"energy metric {name} must be finite and {qualifier}")
    return value


def _validate_measurement(row: Mapping[str, object], *, paper_eligible: bool) -> dict:
    artifact_sha = _sha256(
        row.get("resource_artifact_identity_sha256"),
        "resource artifact identity",
    )
    firmware_sha = _sha256(row.get("firmware_image_sha256"), "firmware image")
    kernel = row.get("kernel")
    if kernel not in RESOURCE_KERNELS:
        raise ValueError("energy measurement has an unsupported kernel")
    board = row.get("board")
    if (
        not isinstance(board, Mapping)
        or not str(board.get("target", "")).strip()
        or not str(board.get("hardware_uid", "")).strip()
        or not isinstance(board.get("node_id"), int)
    ):
        raise ValueError("energy measurement is missing exact board identity")
    ppk2 = row.get("ppk2")
    if not isinstance(ppk2, Mapping) or not str(ppk2.get("serial", "")).strip():
        raise ValueError("energy measurement is missing PPK2 identity")
    calibrated = ppk2.get("calibrated") is True
    if paper_eligible and not calibrated:
        raise ValueError("paper-eligible energy requires a calibrated PPK2 contract")
    conversion_validation = ppk2.get("conversion_validation")
    if paper_eligible and not isinstance(conversion_validation, Mapping):
        raise ValueError(
            "paper-eligible energy requires PPK2 conversion-validation evidence"
        )
    validated_conversion = None
    if conversion_validation is not None:
        if not isinstance(conversion_validation, Mapping):
            raise ValueError("PPK2 conversion validation must be a mapping")
        method = conversion_validation.get("method")
        if method not in {"known_load", "official_app_crosscheck"}:
            raise ValueError("unsupported PPK2 conversion-validation method")
        evidence = conversion_validation.get("evidence")
        if not isinstance(evidence, Mapping):
            raise ValueError("PPK2 conversion validation is missing file evidence")
        verify_file_evidence(dict(evidence))
        validated_conversion = {
            **dict(conversion_validation),
            "method": method,
            "evidence": dict(evidence),
        }
    contract = row.get("measurement_contract")
    if (
        not isinstance(contract, Mapping)
        or not str(contract.get("id", "")).strip()
        or not str(contract.get("marker_contract", "")).strip()
    ):
        raise ValueError("energy measurement is missing its marker contract")
    cycles = contract.get("independent_power_cycles")
    minimum_cycles = 3 if paper_eligible else 1
    if (
        not isinstance(cycles, int)
        or isinstance(cycles, bool)
        or cycles < minimum_cycles
    ):
        raise ValueError(
            f"energy measurement needs at least {minimum_cycles} independent power cycles"
        )
    voltage_mv = contract.get("voltage_mv")
    if (
        isinstance(voltage_mv, bool)
        or not isinstance(voltage_mv, int)
        or not 1700 <= voltage_mv <= 3600
    ):
        raise ValueError("energy measurement voltage_mv must be within nRF52840 VDD")
    raw_hashes = row.get("raw_sha256")
    if not isinstance(raw_hashes, list) or len(raw_hashes) < cycles:
        raise ValueError("energy measurement lacks one raw SHA per power cycle")
    for raw_sha in raw_hashes:
        _sha256(raw_sha, "energy raw trace")
    metrics = row.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("energy measurement is missing metrics")
    validated_metrics = {
        "mean_decision_energy_uj": _finite_metric(
            metrics, "mean_decision_energy_uj", positive=True
        ),
        "std_decision_energy_uj": _finite_metric(
            metrics, "std_decision_energy_uj", positive=False
        ),
        "p95_decision_energy_uj": _finite_metric(
            metrics, "p95_decision_energy_uj", positive=True
        ),
        "mean_latency_us": _finite_metric(metrics, "mean_latency_us", positive=True),
    }
    return {
        **dict(row),
        "resource_artifact_identity_sha256": artifact_sha,
        "firmware_image_sha256": firmware_sha,
        "kernel": kernel,
        "board": dict(board),
        "ppk2": {**dict(ppk2), "conversion_validation": validated_conversion},
        "measurement_contract": dict(contract),
        "metrics": validated_metrics,
        "raw_sha256": list(raw_hashes),
        "paper_eligible": paper_eligible,
    }


def load_deployable_energy_report(
    path: str | Path, *, allow_provisional: bool = False
) -> tuple[dict[str, dict], dict]:
    source = Path(path).resolve()
    payload_bytes = source.read_bytes()
    report = json.loads(payload_bytes)
    if (
        report.get("schema") != "autorole.deployable-energy-series"
        or report.get("schema_version") != 1
    ):
        raise ValueError("unsupported deployable-energy report schema")
    paper_eligible = report.get("paper_eligible") is True
    if not paper_eligible and not allow_provisional:
        raise ValueError("deployable-energy report is provisional")
    rows = report.get("measurements")
    if not isinstance(rows, list) or not rows:
        raise ValueError("deployable-energy report has no measurements")
    indexed: dict[str, dict] = {}
    for raw_row in rows:
        if not isinstance(raw_row, Mapping):
            raise ValueError("deployable-energy measurement must be a mapping")
        row = _validate_measurement(raw_row, paper_eligible=paper_eligible)
        key = row["resource_artifact_identity_sha256"]
        if key in indexed:
            raise ValueError("duplicate energy measurement for one resource artifact")
        indexed[key] = row
    provenance = {
        "path": str(source),
        "sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "paper_eligible": paper_eligible,
        "measurement_count": len(indexed),
    }
    return indexed, provenance


def validate_deployable_energy_join(
    resource: Mapping[str, object],
    measurement: Mapping[str, object],
    report_provenance: Mapping[str, object] | None,
) -> dict:
    if not report_provenance or not report_provenance.get("path"):
        raise ValueError("energy join requires report path and SHA provenance")
    _sha256(report_provenance.get("sha256"), "energy report")
    if measurement.get("paper_eligible") is not report_provenance.get(
        "paper_eligible"
    ):
        raise ValueError("energy measurement eligibility disagrees with its report")
    artifact_sha = resource.get("artifact_identity_sha256")
    if measurement.get("resource_artifact_identity_sha256") != artifact_sha:
        raise ValueError("energy and resource artifact identity SHA disagree")
    firmware = resource.get("artifact_files", {}).get("firmware_image", {})
    if measurement.get("firmware_image_sha256") != firmware.get("sha256"):
        raise ValueError("energy and resource firmware image SHA disagree")
    kernel = resource.get("deployment_contract", {}).get("kernel")
    if measurement.get("kernel") != kernel:
        raise ValueError("energy and resource kernel disagree")
    return _validate_measurement(
        measurement,
        paper_eligible=report_provenance.get("paper_eligible") is True,
    )


__all__ = [
    "load_deployable_energy_report",
    "validate_deployable_energy_join",
]
