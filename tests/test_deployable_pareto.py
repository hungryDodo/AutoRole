from __future__ import annotations

from copy import deepcopy

import pytest

from autorole.train.deployable_profile import (
    pareto_names,
    parse_candidate,
    summarize_candidate,
)


def test_candidate_parse_and_summary_keep_test_out_of_selection() -> None:
    candidate = parse_candidate("deep:h=12,se=8,me=4,m=3,d=4")
    assert candidate.shape["state_depth"] == 4
    runs = [
        {
            "seed": 1,
            "autorole_val_auprc": 0.8,
            "qat_val_auprc": 0.75,
            "qat_val_calibrated_f1": 0.7,
            "qat_test_auprc": 0.1,
            "qat_test_calibrated_f1": 0.2,
        },
        {
            "seed": 2,
            "autorole_val_auprc": 0.9,
            "qat_val_auprc": 0.85,
            "qat_val_calibrated_f1": 0.8,
            "qat_test_auprc": 0.99,
            "qat_test_calibrated_f1": 0.95,
        },
    ]
    summary = summarize_candidate(candidate, runs)
    assert summary["mean_qat_val_auprc"] == 0.8
    assert summary["mean_qat_val_auprc_delta"] == pytest.approx(-0.05)


def test_bare_energy_scalars_cannot_enter_measured_pareto() -> None:
    base = {
        "mean_qat_val_auprc": 0.8,
        "flash_bytes": 10,
        "static_ram_bytes": 10,
        "estimated_macs_per_decision": 10,
        "estimated_inference_scratch_bytes": 10,
    }
    evidence = {
        "paper_eligible": True,
        "board": {
            "target": "nrf52840dk/nrf52840",
            "node_id": 3,
            "hardware_uid": "001050299869",
        },
        "ppk2": {
            "serial": "TEST-PPK2",
            "calibrated": True,
            "conversion_validation": {"method": "known_load"},
        },
        "measurement_contract": {
            "id": "operator-v1",
            "marker_contract": "operator_batch_v1",
            "independent_power_cycles": 3,
            "voltage_mv": 3000,
        },
    }
    rows = [
        {
            "candidate": "lower_energy",
            **base,
            "mean_measured_decision_energy_uj": 4.0,
            "measured_energy": deepcopy(evidence),
        },
        {
            "candidate": "higher_energy",
            **base,
            "mean_qat_val_auprc": 0.81,
            "mean_measured_decision_energy_uj": 8.0,
            "measured_energy": deepcopy(evidence),
        },
    ]

    with pytest.raises(ValueError, match="complete resource report provenance"):
        pareto_names(rows)
    with pytest.raises(ValueError, match="complete resource report provenance"):
        pareto_names(rows, include_measured_energy=True)
