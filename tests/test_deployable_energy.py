from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from autorole.train.deployable_energy import (
    load_deployable_energy_report,
    validate_deployable_energy_join,
)
from autorole.utils.provenance import file_evidence


ARTIFACT_SHA = "a" * 64
FIRMWARE_SHA = "b" * 64


def _resource() -> dict:
    return {
        "artifact_identity_sha256": ARTIFACT_SHA,
        "artifact_files": {"firmware_image": {"sha256": FIRMWARE_SHA}},
        "deployment_contract": {"kernel": "scalar_q7"},
    }


def _energy_fixture(
    tmp_path: Path,
    *,
    paper_eligible: bool = True,
    include_validation: bool = True,
) -> Path:
    validation = tmp_path / "ppk2_known_load_validation.json"
    validation.write_text('{"status":"passed"}\n', encoding="utf-8")
    ppk2 = {"serial": "TEST-PPK2", "calibrated": paper_eligible}
    if include_validation:
        ppk2["conversion_validation"] = {
            "method": "known_load",
            "evidence": file_evidence(
                validation,
                purpose="ppk2_known_load_conversion_validation",
                reproducible=False,
            ),
        }
    report = {
        "schema": "autorole.deployable-energy-series",
        "schema_version": 1,
        "paper_eligible": paper_eligible,
        "measurements": [
            {
                "resource_artifact_identity_sha256": ARTIFACT_SHA,
                "firmware_image_sha256": FIRMWARE_SHA,
                "kernel": "scalar_q7",
                "board": {
                    "target": "nrf52840dk/nrf52840",
                    "node_id": 0,
                    "hardware_uid": "test-node-0",
                },
                "ppk2": ppk2,
                "measurement_contract": {
                    "id": "continuous-role-decision-v1",
                    "marker_contract": "continuous_role_trace_v1",
                    "independent_power_cycles": 3,
                    "voltage_mv": 3000,
                },
                "metrics": {
                    "mean_decision_energy_uj": 5.0,
                    "std_decision_energy_uj": 0.2,
                    "p95_decision_energy_uj": 5.4,
                    "mean_latency_us": 120.0,
                },
                "raw_sha256": ["1" * 64, "2" * 64, "3" * 64],
            }
        ],
    }
    path = tmp_path / "energy.json"
    path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    return path


def test_calibrated_energy_report_joins_only_exact_firmware_artifact(
    tmp_path: Path,
) -> None:
    path = _energy_fixture(tmp_path)
    measurements, provenance = load_deployable_energy_report(path)
    measurement = measurements[ARTIFACT_SHA]

    joined = validate_deployable_energy_join(_resource(), measurement, provenance)

    assert joined["metrics"]["mean_decision_energy_uj"] == 5.0
    changed = deepcopy(measurement)
    changed["firmware_image_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="firmware image SHA"):
        validate_deployable_energy_join(_resource(), changed, provenance)


def test_provisional_report_allows_capture_without_conversion_validation(
    tmp_path: Path,
) -> None:
    path = _energy_fixture(
        tmp_path,
        paper_eligible=False,
        include_validation=False,
    )

    with pytest.raises(ValueError, match="provisional"):
        load_deployable_energy_report(path)
    loaded, provenance = load_deployable_energy_report(
        path, allow_provisional=True
    )

    assert loaded[ARTIFACT_SHA]["paper_eligible"] is False
    assert loaded[ARTIFACT_SHA]["ppk2"]["conversion_validation"] is None

    changed = deepcopy(loaded[ARTIFACT_SHA])
    changed["paper_eligible"] = True
    with pytest.raises(ValueError, match="eligibility disagrees"):
        validate_deployable_energy_join(_resource(), changed, provenance)


def test_paper_report_requires_conversion_validation(tmp_path: Path) -> None:
    path = _energy_fixture(tmp_path, include_validation=False)

    with pytest.raises(ValueError, match="conversion-validation evidence"):
        load_deployable_energy_report(path)


def test_energy_report_rejects_changed_conversion_validation(tmp_path: Path) -> None:
    path = _energy_fixture(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    evidence = payload["measurements"][0]["ppk2"]["conversion_validation"]["evidence"]
    Path(evidence["path"]).write_text("changed\n", encoding="utf-8")

    with pytest.raises(ValueError, match="size changed|SHA-256 changed"):
        load_deployable_energy_report(path)


def test_energy_join_cannot_bypass_full_measurement_validation() -> None:
    minimal = {
        "resource_artifact_identity_sha256": ARTIFACT_SHA,
        "firmware_image_sha256": FIRMWARE_SHA,
        "kernel": "scalar_q7",
        "paper_eligible": True,
        "metrics": {"mean_decision_energy_uj": 1.0},
    }
    provenance = {
        "path": "/tmp/not-used.json",
        "sha256": "e" * 64,
        "paper_eligible": True,
    }

    with pytest.raises(ValueError, match="board identity"):
        validate_deployable_energy_join(_resource(), minimal, provenance)
