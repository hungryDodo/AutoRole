"""Selection, paired validation, and root-cause summaries for the Örebro matrix."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping

import numpy as np

from autorole.data.orebro_spatial_likelihood_config import (
    CALIBRATIONS,
    EVIDENCE_STATES,
    FEATURES,
    SPATIAL_MODELS,
    VALIDATION_IDS,
)


def _gain(reference: float, candidate: float) -> float:
    if reference > 0.0:
        return float((reference - candidate) / reference)
    return 0.0 if candidate == 0.0 else -1.0


def _unique_by_identity(rows: Iterable[Mapping[str, Any]], expected: int) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        identity = str(row["identity"])
        if identity in result:
            raise ValueError("Örebro spatial-likelihood matrix has a duplicate identity")
        result[identity] = row
    if len(result) != expected:
        raise ValueError("Örebro spatial-likelihood matrix is incomplete")
    return result


def _matching_controls(
    candidate: Mapping[str, Any], controls: Mapping[str, Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    spec = candidate["spec"]
    result = [
        row for row in controls.values()
        if row["spec"]["window_seconds"] == spec["window_seconds"]
        and row["spec"]["reporter_budget"] == spec["reporter_budget"]
    ]
    if len(result) != 12:
        raise ValueError("Örebro candidate lacks its complete matched control roster")
    return result


def _whole_reference(
    candidate: Mapping[str, Any], controls: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Any]:
    return min(
        _matching_controls(candidate, controls),
        key=lambda row: (row["source_cell_balanced_mean_grid_error"], row["identity"]),
    )


def _selection_key(
    candidate: Mapping[str, Any], controls: Mapping[str, Mapping[str, Any]],
) -> tuple[float, float, int, str]:
    reference = _whole_reference(candidate, controls)
    gain = _gain(
        float(reference["source_cell_balanced_mean_grid_error"]),
        float(candidate["source_cell_balanced_mean_grid_error"]),
    )
    return (
        -gain,
        float(candidate["source_cell_balanced_mean_grid_error"]),
        int(candidate["work"]["compute_proxy_ops"]),
        str(candidate["identity"]),
    )


def _paired_cases(
    candidate: Mapping[str, Any], reference: Mapping[str, Any],
) -> list[dict[str, Any]]:
    candidate_cases = {int(row["experiment_id"]): row for row in candidate["experiments"]}
    reference_cases = {int(row["experiment_id"]): row for row in reference["experiments"]}
    if set(candidate_cases) != set(VALIDATION_IDS) or set(reference_cases) != set(VALIDATION_IDS):
        raise ValueError("Örebro validation case roster changed")
    result = []
    for identifier in VALIDATION_IDS:
        local_candidate = candidate_cases[identifier]
        local_reference = reference_cases[identifier]
        candidate_work = local_candidate["work"]
        reference_work = local_reference["work"]
        result.append({
            "experiment_id": identifier,
            "candidate_mean_grid_error": local_candidate["mean_grid_error"],
            "reference_mean_grid_error": local_reference["mean_grid_error"],
            "task_gain": _gain(
                float(local_reference["mean_grid_error"]),
                float(local_candidate["mean_grid_error"]),
            ),
            "candidate_modal_prediction_cell": local_candidate["modal_prediction_cell"],
            "reference_modal_prediction_cell": local_reference["modal_prediction_cell"],
            "target_cell": local_candidate["target_cell"],
            "source_strength": local_candidate["source_strength"],
            "artificial_airflow": local_candidate["artificial_airflow"],
            "equal_sensing_samples": (
                candidate_work["sensing_samples"] == reference_work["sensing_samples"]
            ),
            "equal_report_payload_bytes": (
                candidate_work["report_payload_bytes"]
                == reference_work["report_payload_bytes"]
            ),
            "compute_proxy_ratio": (
                candidate_work["compute_proxy_ops"]
                / max(int(reference_work["compute_proxy_ops"]), 1)
            ),
        })
    return result


def _axis_summary(
    cross_fit: Iterable[Mapping[str, Any]],
    validation: Mapping[str, Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    axes = {
        "feature": FEATURES,
        "calibration": CALIBRATIONS,
        "spatial_model": SPATIAL_MODELS,
        "evidence_state": EVIDENCE_STATES,
        "window_seconds": (30, 300),
        "reporter_budget": (4, 5),
    }
    result: dict[str, list[dict[str, Any]]] = {}
    cross_rows = tuple(cross_fit)
    for key, values in axes.items():
        summaries = []
        for value in values:
            selected = [row for row in cross_rows if row["spec"][key] == value]
            validation_rows = [validation[str(row["identity"])] for row in selected]
            summaries.append({
                key: value,
                "spec_count": len(selected),
                "mean_cross_fit_error": float(np.mean([
                    row["source_cell_balanced_mean_grid_error"] for row in selected
                ])),
                "best_cross_fit_error": float(min(
                    row["source_cell_balanced_mean_grid_error"] for row in selected
                )),
                "mean_consumed_validation_error": float(np.mean([
                    row["source_cell_balanced_mean_grid_error"] for row in validation_rows
                ])),
                "best_consumed_validation_error": float(min(
                    row["source_cell_balanced_mean_grid_error"] for row in validation_rows
                )),
            })
        result[key] = summaries
    return result


def _casewise_hindsight_envelope(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    by_case: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for row in rows:
        for case in row["experiments"]:
            by_case[int(case["experiment_id"])].append(
                (float(case["mean_grid_error"]), str(row["identity"]))
            )
    cases = []
    for identifier in VALIDATION_IDS:
        loss, identity = min(by_case[identifier])
        cases.append({"experiment_id": identifier, "loss": loss, "identity": identity})
    return {
        "diagnostic_only": True,
        "mean_grid_error": float(np.mean([row["loss"] for row in cases])),
        "experiments": cases,
    }


def evaluate_orebro_spatial_likelihood(
    candidate_cross_fit_rows: list[dict[str, Any]],
    control_cross_fit_rows: list[dict[str, Any]],
    validation_candidate_rows: list[dict[str, Any]],
    validation_control_rows: list[dict[str, Any]],
    gate: Mapping[str, Any],
) -> dict[str, Any]:
    candidates = _unique_by_identity(candidate_cross_fit_rows, 216)
    controls = _unique_by_identity(control_cross_fit_rows, 48)
    validation_candidates = _unique_by_identity(validation_candidate_rows, 216)
    validation_controls = _unique_by_identity(validation_control_rows, 48)
    if set(candidates) != set(validation_candidates) or set(controls) != set(validation_controls):
        raise ValueError("Örebro cross-fit and validation mechanism rosters differ")

    selected_train = min(candidates.values(), key=lambda row: _selection_key(row, controls))
    selected_reference_train = _whole_reference(selected_train, controls)
    selected_validation = validation_candidates[str(selected_train["identity"])]
    selected_reference_validation = validation_controls[str(selected_reference_train["identity"])]
    cases = _paired_cases(selected_validation, selected_reference_validation)
    cross_fit_gain = _gain(
        float(selected_reference_train["source_cell_balanced_mean_grid_error"]),
        float(selected_train["source_cell_balanced_mean_grid_error"]),
    )
    validation_gain = _gain(
        float(selected_reference_validation["source_cell_balanced_mean_grid_error"]),
        float(selected_validation["source_cell_balanced_mean_grid_error"]),
    )
    compute_ratio = (
        selected_validation["work"]["compute_proxy_ops"]
        / max(int(selected_reference_validation["work"]["compute_proxy_ops"]), 1)
    )
    checks = {
        "cross_fit_gain": cross_fit_gain >= float(gate["minimum_cross_fit_gain"]),
        "consumed_validation_mean_gain": (
            validation_gain >= float(gate["minimum_consumed_validation_mean_gain"])
        ),
        "positive_validation_experiments": sum(row["task_gain"] > 0.0 for row in cases)
        >= int(gate["minimum_positive_validation_experiments"]),
        "equal_continuous_sensing": all(row["equal_sensing_samples"] for row in cases),
        "equal_report_payload_bytes": all(
            row["equal_report_payload_bytes"] for row in cases
        ),
        "compute_proxy": compute_ratio <= float(gate["maximum_compute_proxy_ratio"]),
    }
    best_post_outcome_candidate = min(
        validation_candidates.values(),
        key=lambda row: (row["source_cell_balanced_mean_grid_error"], row["identity"]),
    )
    best_post_outcome_control = min(
        validation_controls.values(),
        key=lambda row: (row["source_cell_balanced_mean_grid_error"], row["identity"]),
    )
    diagnostic_reference_train = _whole_reference(
        candidates[str(best_post_outcome_candidate["identity"])], controls
    )
    diagnostic_reference_validation = validation_controls[
        str(diagnostic_reference_train["identity"])
    ]
    diagnostic_gain = _gain(
        float(diagnostic_reference_validation["source_cell_balanced_mean_grid_error"]),
        float(best_post_outcome_candidate["source_cell_balanced_mean_grid_error"]),
    )
    if all(checks.values()):
        decision = "PROMOTE_SPATIAL_LIKELIHOOD_TO_UNOPENED_TEST"
    elif diagnostic_gain > 0.0:
        decision = (
            "CLOSE_TRAIN_SELECTABLE_LOCALIZATION_RETAIN_POST_OUTCOME_DIAGNOSTIC_"
            "PIVOT_CHANGE_DETECTION"
        )
    else:
        decision = "CLOSE_SOURCE_CELL_LOCALIZATION_PIVOT_NATIVE_CHANGE_DETECTION"
    return {
        "decision": decision,
        "gate": {
            "decision": "PASS" if all(checks.values()) else "STOP",
            "checks": checks,
            "cross_fit_gain": cross_fit_gain,
            "consumed_validation_mean_gain": validation_gain,
            "positive_validation_experiment_count": sum(
                row["task_gain"] > 0.0 for row in cases
            ),
            "compute_proxy_ratio": float(compute_ratio),
        },
        "selected_candidate_identity": selected_train["identity"],
        "selected_reference_identity": selected_reference_train["identity"],
        "selected_candidate_cross_fit": selected_train,
        "selected_reference_cross_fit": selected_reference_train,
        "selected_candidate_validation": selected_validation,
        "selected_reference_validation": selected_reference_validation,
        "selected_validation_comparisons": cases,
        "root_cause": {
            "parallel_axis_summary": _axis_summary(
                candidates.values(), validation_candidates
            ),
            "best_consumed_validation_candidate_diagnostic": {
                "identity": best_post_outcome_candidate["identity"],
                "mean_grid_error": best_post_outcome_candidate[
                    "source_cell_balanced_mean_grid_error"
                ],
                "matched_train_selected_reference_identity": (
                    diagnostic_reference_validation["identity"]
                ),
                "matched_reference_mean_grid_error": diagnostic_reference_validation[
                    "source_cell_balanced_mean_grid_error"
                ],
                "gain_vs_matched_reference": diagnostic_gain,
                "not_selectable_after_outcome": True,
            },
            "best_consumed_validation_control_diagnostic": {
                "identity": best_post_outcome_control["identity"],
                "mean_grid_error": best_post_outcome_control[
                    "source_cell_balanced_mean_grid_error"
                ],
                "not_gate_reference": True,
            },
            "casewise_hindsight_envelope": _casewise_hindsight_envelope(
                [*validation_candidates.values(), *validation_controls.values()]
            ),
            "selected_train_to_validation_error_ratio": float(
                selected_validation["source_cell_balanced_mean_grid_error"]
                / max(float(selected_train["source_cell_balanced_mean_grid_error"]), 1.0e-12)
            ),
            "interpretation_boundary": (
                "separates calibration, spatial model, evidence accumulation, feature, budget, "
                "and source-condition transfer; it does not identify an active-sensing policy"
            ),
        },
    }


__all__ = ["evaluate_orebro_spatial_likelihood"]
