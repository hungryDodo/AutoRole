from __future__ import annotations

from copy import deepcopy

import pytest

from autorole.train.reconstruction_ctde_reporting import summarize_reconstruction_ctde


def _evaluation(rmse: float, energy: float, schedule: str = "s" * 64) -> dict:
    return {
        "split": "val",
        "held_out_test_consulted": False,
        "rmse": rmse,
        "normalized_realized_energy": energy,
        "schedule_sha256": schedule,
    }


def _payload(seed: int, coefficient: float) -> dict:
    initial = _evaluation(0.80, 0.50)
    final = _evaluation(0.82 if seed != 13 else 0.78, 0.52)
    return {
        "contract_sha256": "c" * 64,
        "processed_fingerprint": "d" * 64,
        "seed": seed,
        "resource_coefficient": coefficient,
        "held_out_test_consulted": False,
        "result": {
            "held_out_test_consulted": False,
            "evaluations": {
                "initial_policy": initial,
                "final_policy": final,
                "all_on": _evaluation(1.0, 1.0),
                "fixed_half": _evaluation(0.9, 0.5),
                "forced_local_only": _evaluation(1.1, 0.9),
            },
        },
    }


def _reports():
    return [
        (f"seed{seed}-{coefficient}.json", str(seed) * 64, _payload(seed, coefficient))
        for seed in (7, 13, 23)
        for coefficient in (0.0, 0.15)
    ]


def test_reconstruction_ctde_summary_separates_deployment_and_learning_gates() -> None:
    summary = summarize_reconstruction_ctde(
        _reports(),
        contract_sha256="c" * 64,
        expected_seeds=(7, 13, 23),
        expected_coefficients=(0.0, 0.15),
        rmse_noninferiority_margin=0.05,
        minimum_seed_wins=2,
    )

    assert summary["decision"]["deployment_gate_passes"] is True
    assert summary["decision"]["ppo_learning_mechanism_passes"] is False
    assert summary["decision"]["disposition"] == "retain_warm_start_gate_baseline_redesign_ppo_credit"
    assert all(row["deployment_gate_wins"] == 3 for row in summary["coefficients"])
    assert all(row["initial_dominates_final_count"] == 2 for row in summary["coefficients"])


def test_reconstruction_ctde_summary_rejects_schedule_or_test_mismatch() -> None:
    reports = _reports()
    broken = deepcopy(reports[0][2])
    broken["result"]["evaluations"]["all_on"]["schedule_sha256"] = "x" * 64
    reports[0] = (reports[0][0], reports[0][1], broken)
    with pytest.raises(ValueError, match="schedule-paired"):
        summarize_reconstruction_ctde(
            reports,
            contract_sha256="c" * 64,
            expected_seeds=(7, 13, 23),
            expected_coefficients=(0.0, 0.15),
            rmse_noninferiority_margin=0.05,
            minimum_seed_wins=2,
        )

    reports = _reports()
    reports[0][2]["held_out_test_consulted"] = True
    with pytest.raises(ValueError, match="consulted test"):
        summarize_reconstruction_ctde(
            reports,
            contract_sha256="c" * 64,
            expected_seeds=(7, 13, 23),
            expected_coefficients=(0.0, 0.15),
            rmse_noninferiority_margin=0.05,
            minimum_seed_wins=2,
        )
