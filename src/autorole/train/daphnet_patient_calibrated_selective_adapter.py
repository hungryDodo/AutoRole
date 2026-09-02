"""Disjoint-recording patient calibration for Daphnet paid-prefix responsibility."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations, product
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
from autorole.train.daphnet_prefix_conditioned_teacher import (
    RiskSequence,
    _epoch_actions,
    _subject_sequences,
    build_paid_prefix_features,
    build_remainder_risk_targets,
    predict_risk_sequences,
    split_risk_sequences,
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


@dataclass(frozen=True, order=True)
class PatientCalibrationRecipe:
    dynamic_shrinkage: float
    minimum_agreeing_seeds: int
    normalized_margin: float


EXPECTED_MODEL = {
    "hidden": 52,
    "train_epochs": 160,
    "learning_rate": 0.003,
    "weight_decay": 0.0001,
    "regret_weight": 2.0,
    "seeds": [31627, 31643, 31649],
    "no_model_hyperparameter_sweep": True,
}
EXPECTED_CALIBRATION = {
    "fit_recording": "earliest_subject_recording_only",
    "evaluate_recordings": "all_strictly_later_subject_recordings",
    "target_center": "per_site_mean_calibration_remainder_counterfactual_loss",
    "prediction_center": "per_seed_site_mean_calibration_prediction",
    "dynamic_shrinkage": [0.0, 0.25, 0.5, 1.0],
    "minimum_agreeing_seeds": [2, 3],
    "normalized_margin": [0.0, 0.1, 0.25, 0.5],
    "margin_scale": "median_positive_calibration_site_risk_span",
    "select_by": "calibration_full_schedule_loss",
    "tie_break": "fewer_switches_then_more_votes_larger_margin_smaller_shrinkage",
    "candidate_count": 32,
}
EXPECTED_REFERENCE = {
    "primary": "calibration_best_whole_arm_across_complete_and_fixed_remainder",
    "compatible_fallback": "complete_fixed_prefix_or_fixed_remainder_only",
    "old_complete_reference": "calibration_best_complete_fixed_round_robin_periodic",
    "diagnostic_oracle": "current_evaluation_remainder_labels_and_counterfactual_losses",
    "exact_high_rate_site_epochs_per_block": 4,
}


def validate_patient_adapter_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-patient-calibrated-selective-adapter.v1":
        raise ValueError("Daphnet patient-adapter schema mismatch")
    data = config.get("data")
    model = config.get("direct_model")
    calibration = config.get("patient_calibration")
    reference = config.get("reference")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (
        data, model, calibration, reference, gate,
    )):
        raise ValueError("Daphnet patient-adapter sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet patient-adapter opened roster changed")
    if tuple(data.get("evaluation_subjects", ())) != EVALUATION_SUBJECTS:
        raise ValueError("Daphnet patient-adapter evaluation roster changed")
    if data.get("excluded_subjects") != {4: "no_later_recording"}:
        raise ValueError("Daphnet patient-adapter exclusion changed")
    if tuple(data.get("expected_event_bearing_evaluation_subjects", ())) != EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-adapter event roster changed")
    if tuple(data.get("expected_no_event_evaluation_subjects", ())) != NO_EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-adapter no-event roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet patient-adapter reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (
        64, 16, 4,
    ):
        raise ValueError("Daphnet patient-adapter timing changed")
    if dict(model) != EXPECTED_MODEL:
        raise ValueError("Daphnet patient-adapter model budget changed")
    if dict(calibration) != EXPECTED_CALIBRATION:
        raise ValueError("Daphnet patient-adapter calibration grid changed")
    if dict(reference) != EXPECTED_REFERENCE:
        raise ValueError("Daphnet patient-adapter reference changed")
    if (
        float(gate.get("minimum_relative_gain", 0.0)) != 0.05
        or gate.get("minimum_subject_wins") != 4
        or gate.get("minimum_event_subject_wins") != 3
        or not gate.get("require_no_event_noninferiority")
        or not gate.get("require_exact_site_epoch_work")
        or not gate.get("require_disjoint_recordings")
        or not gate.get("require_compatible_whole_reference")
    ):
        raise ValueError("Daphnet patient-adapter gate changed")
    return config


def patient_recipe_grid(config: Mapping[str, Any]) -> tuple[PatientCalibrationRecipe, ...]:
    grid = config["patient_calibration"]
    recipes = tuple(PatientCalibrationRecipe(float(shrinkage), int(votes), float(margin))
                    for shrinkage, votes, margin in product(
                        grid["dynamic_shrinkage"],
                        grid["minimum_agreeing_seeds"],
                        grid["normalized_margin"],
                    ))
    if len(recipes) != int(grid["candidate_count"]):
        raise ValueError("Daphnet patient-adapter candidate count changed")
    return recipes


def calibration_statistics(
    seed_risks: np.ndarray, targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    if (
        seed_risks.ndim != 3
        or seed_risks.shape[1:] != targets.shape
        or targets.ndim != 2
        or targets.shape[1] != len(SITE_ACTIONS)
        or not np.all(np.isfinite(seed_risks))
        or not np.all(np.isfinite(targets))
    ):
        raise ValueError("Daphnet patient-adapter calibration arrays are invalid")
    target_center = targets.mean(axis=0, dtype=np.float64)
    prediction_center = seed_risks.mean(axis=1, dtype=np.float64)
    spans = targets.max(axis=1) - targets.min(axis=1)
    positive = spans[spans > 1e-12]
    margin_scale = float(np.median(positive)) if len(positive) else 1.0
    return target_center, prediction_center, margin_scale


def apply_patient_recipe(
    seed_risks: np.ndarray,
    target_center: np.ndarray,
    prediction_center: np.ndarray,
    fallback_actions: np.ndarray,
    margin_scale: float,
    recipe: PatientCalibrationRecipe,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if (
        seed_risks.ndim != 3
        or seed_risks.shape[0] != prediction_center.shape[0]
        or seed_risks.shape[2] != len(SITE_ACTIONS)
        or target_center.shape != (len(SITE_ACTIONS),)
        or prediction_center.shape != (seed_risks.shape[0], len(SITE_ACTIONS))
        or fallback_actions.shape != (seed_risks.shape[1],)
        or any(int(action) not in SITE_ACTIONS for action in fallback_actions)
        or not np.isfinite(margin_scale)
        or margin_scale <= 0.0
        or not 0.0 <= recipe.dynamic_shrinkage <= 1.0
        or recipe.minimum_agreeing_seeds not in (2, 3)
        or recipe.normalized_margin < 0.0
    ):
        raise ValueError("Daphnet patient-adapter recipe request is invalid")
    calibrated = target_center[None, None, :] + recipe.dynamic_shrinkage * (
        seed_risks - prediction_center[:, None, :])
    ensemble = calibrated.mean(axis=0)
    seed_indices = np.argmin(calibrated, axis=2)
    seed_choices = np.asarray(
        [[SITE_ACTIONS[int(index)] for index in row] for row in seed_indices], dtype=np.int8)
    best_indices = np.argmin(ensemble, axis=1)
    best_actions = np.asarray(
        [SITE_ACTIONS[int(index)] for index in best_indices], dtype=np.int8)
    fallback_indices = np.asarray(
        [SITE_ACTIONS.index(int(action)) for action in fallback_actions], dtype=np.int64)
    advantage = ensemble[np.arange(len(ensemble)), fallback_indices] - ensemble[
        np.arange(len(ensemble)), best_indices]
    votes = np.sum(seed_choices == best_actions[None, :], axis=0)
    switched = (
        (best_actions != fallback_actions)
        & (votes >= recipe.minimum_agreeing_seeds)
        & (advantage >= recipe.normalized_margin * margin_scale)
    )
    selected = np.where(switched, best_actions, fallback_actions).astype(np.int8)
    return selected, switched, ensemble, seed_choices


def compatible_fallback_actions(
    epoch_schedule: np.ndarray, prefix_action: int,
) -> np.ndarray:
    if epoch_schedule.ndim != 1 or len(epoch_schedule) % 4 or prefix_action not in SITE_ACTIONS:
        raise ValueError("Daphnet patient-adapter reference schedule is invalid")
    rows = epoch_schedule.reshape(-1, 4)
    if (
        np.any(rows[:, 0] != prefix_action)
        or np.any(rows[:, 1:] != rows[:, 1, None])
        or any(int(action) not in SITE_ACTIONS for action in rows[:, 1])
    ):
        raise ValueError("Daphnet patient-adapter whole reference is not a compatible fallback")
    return rows[:, 1].astype(np.int8, copy=True)


def _sequences_for_blocks(
    held_blocks: np.ndarray, prefix_action: int, mode_features, blocks,
    predictions: np.ndarray, weights: np.ndarray,
) -> list[RiskSequence]:
    features = build_paid_prefix_features(
        mode_features, blocks, held_blocks, prefix_action, predictions)
    targets = build_remainder_risk_targets(
        mode_features, blocks, held_blocks, predictions, weights)
    return split_risk_sequences(features, targets, held_blocks, blocks)


def _sequence_array(sequences: list[RiskSequence], field: str) -> np.ndarray:
    return np.concatenate([getattr(sequence, field) for sequence in sequences])


def _risk_stack(bundles: list[Any], sequences: list[RiskSequence]) -> np.ndarray:
    return np.stack([predict_risk_sequences(bundle, sequences) for bundle in bundles], axis=0)


def _recipe_payload(recipe: PatientCalibrationRecipe) -> dict[str, float | int]:
    return {
        "dynamic_shrinkage": recipe.dynamic_shrinkage,
        "minimum_agreeing_seeds": recipe.minimum_agreeing_seeds,
        "normalized_margin": recipe.normalized_margin,
    }


def run_patient_calibrated_selective_adapter(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_patient_adapter_config(config)
    mode_features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge = float(config["decoder"]["ridge"])
    model_config = config["direct_model"]
    recipes = patient_recipe_grid(config)
    subject_rows = []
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
        strong_reference = evaluation_rows[reference_name]
        complete_name = min(
            (name for name in calibration_rows if name.startswith("complete::")),
            key=lambda name: (calibration_rows[name]["loss"], name))
        old_complete_reference = evaluation_rows[complete_name]

        training_sequences: list[RiskSequence] = []
        for teacher in outer:
            decoder_subjects = tuple(subject for subject in outer if subject != teacher)
            training_sequences.extend(_subject_sequences(
                teacher, decoder_subjects, prefix_action,
                mode_features, epochs, blocks, ridge)[0])
        bundles, model_reports = _train_direct_ensemble(training_sequences, model_config)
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

        scored = []
        for recipe in recipes:
            actions, switched, _, _ = apply_patient_recipe(
                calibration_stack, target_center, prediction_center,
                calibration_fallback, margin_scale, recipe)
            metrics = epoch_schedule_metrics(
                _epoch_actions(prefix_action, actions), calibration_blocks, blocks,
                predictions, mode_features.labels, weights)
            scored.append((
                float(metrics["loss"]), int(np.count_nonzero(switched)),
                -recipe.minimum_agreeing_seeds, -recipe.normalized_margin,
                recipe.dynamic_shrinkage, recipe, metrics,
            ))
        selected_row = min(scored)
        recipe = selected_row[-2]
        calibration_adapter = selected_row[-1]
        selected, switched, calibrated_risks, seed_choices = apply_patient_recipe(
            evaluation_stack, target_center, prediction_center,
            evaluation_fallback, margin_scale, recipe)
        selected_epoch = _epoch_actions(prefix_action, selected)
        adapter = epoch_schedule_metrics(
            selected_epoch, evaluation_blocks, blocks,
            predictions, mode_features.labels, weights)
        oracle_epoch, oracle_actions = build_prefix_oracle_epoch_actions(
            evaluation_targets, prefix_action)
        oracle = epoch_schedule_metrics(
            oracle_epoch, evaluation_blocks, blocks,
            predictions, mode_features.labels, weights)
        selected_indices = np.asarray(
            [SITE_ACTIONS.index(int(action)) for action in selected], dtype=np.int64)
        regret = evaluation_targets[np.arange(len(selected)), selected_indices] - np.min(
            evaluation_targets, axis=1)
        disagreements = [
            float(np.mean(left != right)) for left, right in combinations(seed_choices, 2)]
        event_rows = blocks.epoch_indices[evaluation_blocks].reshape(-1)
        event_epochs = int(np.count_nonzero(mode_features.labels[event_rows] > 0.5))
        event_bearing = event_epochs > 0
        if event_bearing != (held in EVENT_SUBJECTS):
            raise ValueError(f"Daphnet subject {held} evaluation event roster changed")
        subject_rows.append({
            "held_subject": held,
            "calibration_recording": calibration_recording,
            "evaluation_recordings": list(evaluation_recordings),
            "calibration_blocks": len(calibration_blocks),
            "evaluation_blocks": len(evaluation_blocks),
            "evaluation_event_epochs": event_epochs,
            "event_bearing_evaluation": event_bearing,
            "prefix_site": NODE_NAMES[SITE_ACTIONS.index(prefix_action)],
            "calibration_reference_arm": reference_name,
            "calibration_reference_loss": calibration_rows[reference_name]["loss"],
            "selected_recipe": _recipe_payload(recipe),
            "calibration_margin_scale": margin_scale,
            "calibration_adapter": calibration_adapter,
            "strong_reference": strong_reference,
            "old_complete_reference_arm": complete_name,
            "old_complete_reference": old_complete_reference,
            "patient_calibrated_adapter": adapter,
            "prefix_remainder_site_oracle": oracle,
            "relative_gain": (
                float(strong_reference["loss"]) - float(adapter["loss"]))
                / float(strong_reference["loss"]),
            "switches": int(np.count_nonzero(switched)),
            "switch_fraction": float(np.mean(switched)),
            "switch_precision": float(np.mean(selected[switched] == oracle_actions[switched]))
            if np.any(switched) else 0.0,
            "best_site_accuracy": float(np.mean(selected == oracle_actions)),
            "mean_remainder_regret": float(np.mean(regret)),
            "mean_seed_action_disagreement": float(np.mean(disagreements)),
            "model_reports": model_reports,
            "action_counts": {
                NODE_NAMES[index]: int(np.count_nonzero(selected == action))
                for index, action in enumerate(SITE_ACTIONS)
            },
            "schedule_sha256": {
                "reference": hashlib.sha256(
                    evaluation_schedules[reference_name].tobytes()).hexdigest(),
                "adapter": hashlib.sha256(selected_epoch.tobytes()).hexdigest(),
                "oracle": hashlib.sha256(oracle_epoch.tobytes()).hexdigest(),
                "calibrated_risk": hashlib.sha256(calibrated_risks.tobytes()).hexdigest(),
            },
        })

    reference_loss = float(np.mean([row["strong_reference"]["loss"] for row in subject_rows]))
    old_reference_loss = float(np.mean([
        row["old_complete_reference"]["loss"] for row in subject_rows]))
    adapter_loss = float(np.mean([
        row["patient_calibrated_adapter"]["loss"] for row in subject_rows]))
    oracle_loss = float(np.mean([
        row["prefix_remainder_site_oracle"]["loss"] for row in subject_rows]))
    gain = (reference_loss - adapter_loss) / reference_loss
    wins = sum(
        row["patient_calibrated_adapter"]["loss"] < row["strong_reference"]["loss"]
        for row in subject_rows)
    event_wins = sum(
        row["patient_calibrated_adapter"]["loss"] < row["strong_reference"]["loss"]
        for row in subject_rows if row["event_bearing_evaluation"])
    no_event_noninferiority = all(
        row["patient_calibrated_adapter"]["loss"] <= row["strong_reference"]["loss"]
        for row in subject_rows if not row["event_bearing_evaluation"])
    exact_work = all(
        row["patient_calibrated_adapter"]["high_rate_site_epochs"]
        == row["strong_reference"]["high_rate_site_epochs"]
        == row["evaluation_blocks"] * 4 for row in subject_rows)
    disjoint = all(
        row["calibration_recording"] not in row["evaluation_recordings"]
        for row in subject_rows)
    checks = {
        "minimum_relative_gain": gain >= float(config["gate"]["minimum_relative_gain"]),
        "minimum_subject_wins": wins >= int(config["gate"]["minimum_subject_wins"]),
        "minimum_event_subject_wins": event_wins >= int(
            config["gate"]["minimum_event_subject_wins"]),
        "no_event_noninferiority": no_event_noninferiority,
        "exact_site_epoch_work": exact_work,
        "disjoint_recordings": disjoint,
        "compatible_whole_reference": True,
    }
    return {
        "schema": "autorole.daphnet-patient-calibrated-selective-adapter-result.v1",
        "decision": (
            "OPEN_PATIENT_CALIBRATED_RESPONSIBILITY"
            if all(checks.values()) else "REJECT_PATIENT_CALIBRATED_SELECTIVE_ADAPTER"),
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "strong_reference_loss": reference_loss,
                "old_complete_reference_loss": old_reference_loss,
                "patient_calibrated_adapter_loss": adapter_loss,
                "prefix_remainder_site_oracle_loss": oracle_loss,
                "relative_gain": gain,
                "subject_wins": wins,
                "event_subject_wins": event_wins,
                "event_subject_count": len(EVENT_SUBJECTS),
                "no_event_subject_count": len(NO_EVENT_SUBJECTS),
                "switch_fraction": float(np.mean([
                    row["switch_fraction"] for row in subject_rows])),
                "switch_precision": float(np.mean([
                    row["switch_precision"] for row in subject_rows])),
                "mean_seed_action_disagreement": float(np.mean([
                    row["mean_seed_action_disagreement"] for row in subject_rows])),
            },
            "checks": checks,
        },
        "scientific_boundary": {
            "calibration_labels_and_counterfactual_losses_used": True,
            "evaluation_labels_and_losses_used_for_action_or_recipe": False,
            "same_cut_paid_prefix_policy": True,
            "task_admission_eligible": all(checks.values()),
            "network_admission_eligible": False,
            "recording_disjoint": True,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "evaluated_subjects": list(EVALUATION_SUBJECTS),
            "excluded_subjects": {"4": "no_later_recording"},
            "reserved_subjects_opened": [],
            "network_q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "PatientCalibrationRecipe",
    "apply_patient_recipe",
    "calibration_statistics",
    "compatible_fallback_actions",
    "patient_recipe_grid",
    "run_patient_calibrated_selective_adapter",
    "validate_patient_adapter_config",
]
