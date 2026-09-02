"""Calibration-to-session transfer diagnostic for the frozen Daphnet adapter family."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
from autorole.train.daphnet_patient_calibrated_opportunity import (
    EVALUATION_SUBJECTS,
    EVENT_SUBJECTS,
    NO_EVENT_SUBJECTS,
    recording_split,
)
from autorole.train.daphnet_patient_calibrated_reference_audit import _whole_arm_rows
from autorole.train.daphnet_patient_calibrated_selective_adapter import (
    PatientCalibrationRecipe,
    _recipe_payload,
    _risk_stack,
    _sequence_array,
    _sequences_for_blocks,
    apply_patient_recipe,
    calibration_statistics,
    compatible_fallback_actions,
    patient_recipe_grid,
    validate_patient_adapter_config,
)
from autorole.train.daphnet_prefix_conditioned_teacher import (
    RiskSequence,
    _epoch_actions,
    _subject_sequences,
)
from autorole.train.daphnet_responsibility_persistence import (
    SITE_ACTIONS,
    _predictions_and_weights,
)
from autorole.train.daphnet_selective_prefix_ensemble import _train_direct_ensemble
from autorole.train.daphnet_temporal_allocation import (
    NODE_NAMES,
    _control_schedules,
    build_blocks,
    extract_features,
)
from autorole.train.daphnet_within_block_prefix import (
    build_prefix_oracle_epoch_actions,
    epoch_schedule_metrics,
)


EXPECTED_FROZEN = {
    "config_path": "configs/tasks/daphnet_patient_calibrated_selective_adapter.yaml",
    "config_sha256": "25f1ad231a5be1ae3e707300296a2c0e73451213adfb8cdcbaf3ddc904875c0a",
    "result_path": "outputs/p1r_daphnet/daphnet_patient_calibrated_selective_adapter_v1.json",
    "result_sha256": "2279bd97bda09d1d5c067aafb795620115c9839b5ff0403c9d9a8d32dd806cfb",
    "candidate_count": 32,
    "require_exact_selected_recipe_and_schedule_reproduction": True,
}
EXPECTED_DIAGNOSTIC = {
    "report_every_frozen_recipe": True,
    "calibration_metric": "full_schedule_loss",
    "evaluation_metric": "full_schedule_loss",
    "rank_measure": "spearman_with_average_ties",
    "illegal_global_recipe_oracle": True,
    "illegal_subjectwise_recipe_oracle": True,
    "no_new_recipe_model_action_or_data": True,
}


def validate_transfer_diagnostic_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-patient-calibration-transfer-diagnostic.v1":
        raise ValueError("Daphnet patient-transfer schema mismatch")
    data = config.get("data")
    frozen = config.get("frozen_adapter")
    diagnostic = config.get("diagnostic")
    decision = config.get("decision")
    if not all(isinstance(section, Mapping) for section in (
        data, frozen, diagnostic, decision,
    )):
        raise ValueError("Daphnet patient-transfer sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet patient-transfer opened roster changed")
    if tuple(data.get("evaluation_subjects", ())) != EVALUATION_SUBJECTS:
        raise ValueError("Daphnet patient-transfer evaluation roster changed")
    if data.get("excluded_subjects") != {4: "no_later_recording"}:
        raise ValueError("Daphnet patient-transfer exclusion changed")
    if tuple(data.get("expected_event_bearing_evaluation_subjects", ())) != EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-transfer event roster changed")
    if tuple(data.get("expected_no_event_evaluation_subjects", ())) != NO_EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-transfer no-event roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet patient-transfer reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (
        64, 16, 4,
    ):
        raise ValueError("Daphnet patient-transfer timing changed")
    if dict(frozen) != EXPECTED_FROZEN:
        raise ValueError("Daphnet patient-transfer frozen adapter changed")
    if dict(diagnostic) != EXPECTED_DIAGNOSTIC:
        raise ValueError("Daphnet patient-transfer diagnostic changed")
    if (
        float(decision.get("minimum_subjectwise_family_relative_gain", 0.0)) != 0.05
        or decision.get("minimum_subjectwise_family_wins") != 4
        or not decision.get("affine_successor_only_if_both_pass")
    ):
        raise ValueError("Daphnet patient-transfer decision changed")
    return config


def average_tie_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("Daphnet patient-transfer rank values are invalid")
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + 1 + stop)
        start = stop
    return ranks


def spearman_average_ties(left: np.ndarray, right: np.ndarray) -> float:
    if np.asarray(left).shape != np.asarray(right).shape:
        raise ValueError("Daphnet patient-transfer rank vectors are misaligned")
    left_rank = average_tie_ranks(np.asarray(left))
    right_rank = average_tie_ranks(np.asarray(right))
    left_centered = left_rank - left_rank.mean()
    right_centered = right_rank - right_rank.mean()
    denominator = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    return float(np.dot(left_centered, right_centered) / denominator) if denominator else 0.0


def _recipe_sort_key(
    loss: float, switches: int, recipe: PatientCalibrationRecipe,
) -> tuple[float, int, int, float, float]:
    return (
        loss, switches, -recipe.minimum_agreeing_seeds,
        -recipe.normalized_margin, recipe.dynamic_shrinkage,
    )


def _retained_by_subject(retained: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    if retained.get("schema") != (
        "autorole.daphnet-patient-calibrated-selective-adapter-retained.v1"
    ) or retained.get("decision") != "REJECT_PATIENT_CALIBRATED_SELECTIVE_ADAPTER":
        raise ValueError("Daphnet patient-transfer retained adapter identity changed")
    rows = retained.get("result", {}).get("by_subject", [])
    result = {int(row["held_subject"]): row for row in rows}
    if tuple(sorted(result)) != EVALUATION_SUBJECTS:
        raise ValueError("Daphnet patient-transfer retained subject roster changed")
    return result


def run_patient_calibration_transfer_diagnostic(
    data: DaphnetData,
    epochs: DaphnetEpochs,
    config: Mapping[str, Any],
    adapter_config: Mapping[str, Any],
    retained_adapter: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_transfer_diagnostic_config(config)
    adapter_config = validate_patient_adapter_config(adapter_config)
    recipes = patient_recipe_grid(adapter_config)
    if len(recipes) != int(config["frozen_adapter"]["candidate_count"]):
        raise ValueError("Daphnet patient-transfer recipe roster changed")
    retained_rows = _retained_by_subject(retained_adapter)
    mode_features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge = float(adapter_config["decoder"]["ridge"])
    model_config = adapter_config["direct_model"]
    subject_rows = []
    recipe_eval_losses: list[list[float]] = []
    recipe_eval_switches: list[list[int]] = []
    reference_losses = []
    for held in EVALUATION_SUBJECTS:
        outer = tuple(subject for subject in range(1, 7) if subject != held)
        train = np.flatnonzero(np.isin(epochs.subjects, outer))
        predictions, weights = _predictions_and_weights(mode_features, train, ridge)
        calibration_recording, evaluation_recordings, calibration_blocks, evaluation_blocks = (
            recording_split(held, epochs, blocks))
        calibration_complete = _control_schedules(blocks, calibration_blocks)
        fixed_names = [f"fixed_{name}" for name in NODE_NAMES]
        prefix_name = min(fixed_names, key=lambda name: (
            epoch_schedule_metrics(
                np.repeat(calibration_complete[name], 4), calibration_blocks, blocks,
                predictions, mode_features.labels, weights)["loss"], name))
        prefix_action = SITE_ACTIONS[fixed_names.index(prefix_name)]
        calibration_rows, calibration_schedules = _whole_arm_rows(
            calibration_blocks, blocks, predictions, mode_features.labels, weights, prefix_action)
        reference_name = min(
            calibration_rows, key=lambda name: (calibration_rows[name]["loss"], name))
        calibration_fallback = compatible_fallback_actions(
            calibration_schedules[reference_name], prefix_action)
        evaluation_rows, evaluation_schedules = _whole_arm_rows(
            evaluation_blocks, blocks, predictions, mode_features.labels, weights, prefix_action)
        evaluation_fallback = compatible_fallback_actions(
            evaluation_schedules[reference_name], prefix_action)
        reference = evaluation_rows[reference_name]

        training_sequences: list[RiskSequence] = []
        for teacher in outer:
            decoder_subjects = tuple(subject for subject in outer if subject != teacher)
            training_sequences.extend(_subject_sequences(
                teacher, decoder_subjects, prefix_action,
                mode_features, epochs, blocks, ridge)[0])
        bundles, _ = _train_direct_ensemble(training_sequences, model_config)
        calibration_sequences = _sequences_for_blocks(
            calibration_blocks, prefix_action, mode_features, blocks, predictions, weights)
        evaluation_sequences = _sequences_for_blocks(
            evaluation_blocks, prefix_action, mode_features, blocks, predictions, weights)
        calibration_targets = _sequence_array(calibration_sequences, "targets")
        evaluation_targets = _sequence_array(evaluation_sequences, "targets")
        calibration_stack = _risk_stack(bundles, calibration_sequences)
        evaluation_stack = _risk_stack(bundles, evaluation_sequences)
        target_center, prediction_center, margin_scale = calibration_statistics(
            calibration_stack, calibration_targets)
        _, oracle_actions = build_prefix_oracle_epoch_actions(
            evaluation_targets, prefix_action)

        rows = []
        for recipe_index, recipe in enumerate(recipes):
            calibration_actions, calibration_switched, _, _ = apply_patient_recipe(
                calibration_stack, target_center, prediction_center,
                calibration_fallback, margin_scale, recipe)
            evaluation_actions, evaluation_switched, _, _ = apply_patient_recipe(
                evaluation_stack, target_center, prediction_center,
                evaluation_fallback, margin_scale, recipe)
            calibration_epoch = _epoch_actions(prefix_action, calibration_actions)
            evaluation_epoch = _epoch_actions(prefix_action, evaluation_actions)
            calibration_metrics = epoch_schedule_metrics(
                calibration_epoch, calibration_blocks, blocks,
                predictions, mode_features.labels, weights)
            evaluation_metrics = epoch_schedule_metrics(
                evaluation_epoch, evaluation_blocks, blocks,
                predictions, mode_features.labels, weights)
            rows.append({
                "recipe_index": recipe_index,
                "recipe": _recipe_payload(recipe),
                "calibration_loss": calibration_metrics["loss"],
                "calibration_switches": int(np.count_nonzero(calibration_switched)),
                "evaluation_loss": evaluation_metrics["loss"],
                "evaluation_relative_gain": (
                    float(reference["loss"]) - float(evaluation_metrics["loss"]))
                    / float(reference["loss"]),
                "evaluation_switches": int(np.count_nonzero(evaluation_switched)),
                "evaluation_switch_precision": float(np.mean(
                    evaluation_actions[evaluation_switched]
                    == oracle_actions[evaluation_switched])) if np.any(evaluation_switched) else 0.0,
                "exact_site_epoch_work": (
                    evaluation_metrics["high_rate_site_epochs"]
                    == reference["high_rate_site_epochs"]
                    == len(evaluation_blocks) * 4),
                "evaluation_schedule_sha256": hashlib.sha256(
                    evaluation_epoch.tobytes()).hexdigest(),
            })
        calibration_losses = np.asarray([row["calibration_loss"] for row in rows])
        evaluation_losses = np.asarray([row["evaluation_loss"] for row in rows])
        selected_index = min(range(len(recipes)), key=lambda index: _recipe_sort_key(
            float(calibration_losses[index]), int(rows[index]["calibration_switches"]),
            recipes[index]))
        illegal_best_index = min(range(len(recipes)), key=lambda index: _recipe_sort_key(
            float(evaluation_losses[index]), int(rows[index]["evaluation_switches"]),
            recipes[index]))
        retained = retained_rows[held]
        if (
            rows[selected_index]["recipe"] != retained["selected_recipe"]
            or rows[selected_index]["evaluation_schedule_sha256"]
            != retained["schedule_sha256"]["adapter"]
            or not np.isclose(
                rows[selected_index]["evaluation_loss"],
                retained["patient_calibrated_adapter"]["loss"], rtol=0.0, atol=1e-15)
        ):
            raise RuntimeError(f"Daphnet subject {held} selected adapter did not reproduce")
        evaluation_ranks = average_tie_ranks(evaluation_losses)
        event_rows = blocks.epoch_indices[evaluation_blocks].reshape(-1)
        event_epochs = int(np.count_nonzero(mode_features.labels[event_rows] > 0.5))
        if (event_epochs > 0) != (held in EVENT_SUBJECTS):
            raise ValueError(f"Daphnet subject {held} evaluation event roster changed")
        subject_rows.append({
            "held_subject": held,
            "calibration_recording": calibration_recording,
            "evaluation_recordings": list(evaluation_recordings),
            "evaluation_event_epochs": event_epochs,
            "event_bearing_evaluation": event_epochs > 0,
            "prefix_site": NODE_NAMES[SITE_ACTIONS.index(prefix_action)],
            "reference_arm": reference_name,
            "reference_loss": reference["loss"],
            "selected_recipe_index": selected_index,
            "selected_evaluation_loss": rows[selected_index]["evaluation_loss"],
            "selected_evaluation_rank": evaluation_ranks[selected_index],
            "illegal_evaluation_best_recipe_index": illegal_best_index,
            "illegal_evaluation_best_loss": rows[illegal_best_index]["evaluation_loss"],
            "illegal_evaluation_best_relative_gain": rows[illegal_best_index][
                "evaluation_relative_gain"],
            "selected_to_illegal_best_loss_gap": (
                float(rows[selected_index]["evaluation_loss"])
                - float(rows[illegal_best_index]["evaluation_loss"])),
            "calibration_evaluation_spearman": spearman_average_ties(
                calibration_losses, evaluation_losses),
            "recipes": rows,
        })
        recipe_eval_losses.append(evaluation_losses.tolist())
        recipe_eval_switches.append([int(row["evaluation_switches"]) for row in rows])
        reference_losses.append(float(reference["loss"]))

    loss_matrix = np.asarray(recipe_eval_losses, dtype=np.float64)
    global_losses = loss_matrix.mean(axis=0)
    global_switches = np.asarray(recipe_eval_switches, dtype=np.int64).sum(axis=0)
    global_index = min(range(len(recipes)), key=lambda index: _recipe_sort_key(
        float(global_losses[index]), int(global_switches[index]), recipes[index]))
    reference_loss = float(np.mean(reference_losses))
    global_loss = float(global_losses[global_index])
    global_gain = (reference_loss - global_loss) / reference_loss
    global_wins = int(np.count_nonzero(loss_matrix[:, global_index] < reference_losses))
    subjectwise_losses = np.min(loss_matrix, axis=1)
    subjectwise_loss = float(np.mean(subjectwise_losses))
    subjectwise_gain = (reference_loss - subjectwise_loss) / reference_loss
    subjectwise_wins = int(np.count_nonzero(subjectwise_losses < reference_losses))
    checks = {
        "minimum_subjectwise_family_relative_gain": subjectwise_gain >= float(
            config["decision"]["minimum_subjectwise_family_relative_gain"]),
        "minimum_subjectwise_family_wins": subjectwise_wins >= int(
            config["decision"]["minimum_subjectwise_family_wins"]),
        "selected_adapter_exactly_reproduced": True,
        "all_recipe_work_exact": all(
            row["exact_site_epoch_work"] for subject in subject_rows for row in subject["recipes"]),
    }
    return {
        "schema": "autorole.daphnet-patient-calibration-transfer-diagnostic-result.v1",
        "decision": (
            "OPEN_ONE_RELIABILITY_WEIGHTED_AFFINE_SUCCESSOR"
            if all(checks.values()) else "REJECT_FROZEN_CONDITIONAL_RISK_FAMILY"),
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "strong_reference_loss": reference_loss,
                "selected_adapter_loss": float(np.mean([
                    row["selected_evaluation_loss"] for row in subject_rows])),
                "illegal_global_recipe_index": global_index,
                "illegal_global_recipe": _recipe_payload(recipes[global_index]),
                "illegal_global_recipe_loss": global_loss,
                "illegal_global_recipe_relative_gain": global_gain,
                "illegal_global_recipe_subject_wins": global_wins,
                "illegal_subjectwise_recipe_loss": subjectwise_loss,
                "illegal_subjectwise_recipe_relative_gain": subjectwise_gain,
                "illegal_subjectwise_recipe_subject_wins": subjectwise_wins,
                "mean_calibration_evaluation_spearman": float(np.mean([
                    row["calibration_evaluation_spearman"] for row in subject_rows])),
                "mean_selected_evaluation_rank": float(np.mean([
                    row["selected_evaluation_rank"] for row in subject_rows])),
                "candidate_count": len(recipes),
            },
            "checks": checks,
        },
        "scientific_boundary": {
            "evaluation_labels_and_counterfactual_losses_used_by_diagnostic": True,
            "diagnostic_is_not_action_selector_or_distillation_target": True,
            "admission_eligible": False,
            "no_new_recipe_model_action_or_data": True,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "evaluated_subjects": list(EVALUATION_SUBJECTS),
            "reserved_subjects_opened": [],
            "network_q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "average_tie_ranks",
    "run_patient_calibration_transfer_diagnostic",
    "spearman_average_ties",
    "validate_transfer_diagnostic_config",
]
