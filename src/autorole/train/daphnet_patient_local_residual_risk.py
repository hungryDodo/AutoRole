"""Patient-local residual-risk pilot for Daphnet paid-prefix responsibility."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import product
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
    EXPECTED_MODEL,
    _risk_stack,
    _sequence_array,
    _sequences_for_blocks,
    compatible_fallback_actions,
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


@dataclass(frozen=True, order=True)
class ResidualRecipe:
    ridge: float
    patient_weight: float
    normalized_margin: float


@dataclass(frozen=True)
class RidgeResidualModel:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray


EXPECTED_RESIDUAL = {
    "target": "calibration_counterfactual_remainder_risk_minus_shared_ensemble_risk",
    "features": "existing_paid_prefix_features_only",
    "model": "three_output_linear_ridge_with_unpenalized_intercept",
    "feature_normalization": "fit_fold_only_mean_std",
    "blocked_folds": 3,
    "fold_assignment": "contiguous_thirds_within_each_segment",
    "embargo_blocks_each_side": 1,
    "ridge": [0.1, 1.0, 10.0, 100.0],
    "patient_weight": [0.25, 0.5, 0.75, 1.0],
    "normalized_margin": [0.0, 0.1, 0.25],
    "margin_scale": "median_positive_calibration_site_risk_span",
    "candidate_count": 48,
    "select_by": "blocked_oof_full_schedule_loss",
    "tie_break": "fewer_switches_then_larger_ridge_margin_and_smaller_patient_weight",
}
EXPECTED_REFERENCE = {
    "primary": "calibration_best_whole_arm_across_complete_and_fixed_remainder",
    "compatible_fallback": "complete_fixed_prefix_or_fixed_remainder_only",
    "retained_shared_adapter": "diagnostic_only",
    "current_label_oracle": "diagnostic_only",
    "exact_high_rate_site_epochs_per_block": 4,
}


def validate_patient_residual_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-patient-local-residual-risk.v1":
        raise ValueError("Daphnet patient-residual schema mismatch")
    data = config.get("data")
    model = config.get("shared_model")
    residual = config.get("patient_residual")
    reference = config.get("reference")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (
        data, model, residual, reference, gate,
    )):
        raise ValueError("Daphnet patient-residual sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet patient-residual opened roster changed")
    if tuple(data.get("evaluation_subjects", ())) != EVALUATION_SUBJECTS:
        raise ValueError("Daphnet patient-residual evaluation roster changed")
    if data.get("excluded_subjects") != {4: "no_later_recording"}:
        raise ValueError("Daphnet patient-residual exclusion changed")
    if tuple(data.get("expected_event_bearing_evaluation_subjects", ())) != EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-residual event roster changed")
    if tuple(data.get("expected_no_event_evaluation_subjects", ())) != NO_EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-residual no-event roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet patient-residual reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (
        64, 16, 4,
    ):
        raise ValueError("Daphnet patient-residual timing changed")
    if dict(model) != EXPECTED_MODEL:
        raise ValueError("Daphnet patient-residual shared model changed")
    if dict(residual) != EXPECTED_RESIDUAL:
        raise ValueError("Daphnet patient-residual grid changed")
    if dict(reference) != EXPECTED_REFERENCE:
        raise ValueError("Daphnet patient-residual reference changed")
    if (
        float(gate.get("minimum_relative_gain", 0.0)) != 0.05
        or gate.get("minimum_subject_wins") != 4
        or gate.get("minimum_event_subject_wins") != 3
        or not gate.get("require_no_event_noninferiority")
        or not gate.get("require_exact_site_epoch_work")
        or not gate.get("require_disjoint_recordings")
    ):
        raise ValueError("Daphnet patient-residual gate changed")
    return config


def residual_recipe_grid(config: Mapping[str, Any]) -> tuple[ResidualRecipe, ...]:
    grid = config["patient_residual"]
    recipes = tuple(ResidualRecipe(float(ridge), float(weight), float(margin))
                    for ridge, weight, margin in product(
                        grid["ridge"], grid["patient_weight"], grid["normalized_margin"]))
    if len(recipes) != int(grid["candidate_count"]):
        raise ValueError("Daphnet patient-residual candidate count changed")
    return recipes


def contiguous_segment_folds(
    block_indices: np.ndarray, blocks, fold_count: int,
) -> np.ndarray:
    if block_indices.ndim != 1 or not len(block_indices) or fold_count < 2:
        raise ValueError("Daphnet patient-residual fold request is invalid")
    segments = blocks.segment_ids[block_indices]
    folds = np.full(len(block_indices), -1, dtype=np.int8)
    for segment in dict.fromkeys(int(value) for value in segments.tolist()):
        local = np.flatnonzero(segments == segment)
        if len(local) < fold_count:
            raise ValueError("Daphnet patient-residual segment is too short for blocked folds")
        for fold, portion in enumerate(np.array_split(local, fold_count)):
            folds[portion] = fold
    if set(folds.tolist()) != set(range(fold_count)):
        raise RuntimeError("Daphnet patient-residual blocked folds are incomplete")
    return folds


def embargoed_training_mask(
    folds: np.ndarray, segments: np.ndarray, validation_fold: int, embargo: int,
) -> np.ndarray:
    if (
        folds.ndim != 1 or segments.shape != folds.shape or embargo < 0
        or validation_fold not in set(int(value) for value in folds.tolist())
    ):
        raise ValueError("Daphnet patient-residual embargo request is invalid")
    train = folds != validation_fold
    for segment in dict.fromkeys(int(value) for value in segments.tolist()):
        local = np.flatnonzero(segments == segment)
        validation_positions = np.flatnonzero(folds[local] == validation_fold)
        for position in validation_positions.tolist():
            start = max(0, position - embargo)
            stop = min(len(local), position + embargo + 1)
            train[local[start:stop]] = False
    if not np.any(train):
        raise ValueError("Daphnet patient-residual embargo removed all training rows")
    return train


def fit_ridge_residual(
    features: np.ndarray, residual_targets: np.ndarray, ridge: float,
) -> RidgeResidualModel:
    if (
        features.ndim != 2 or residual_targets.shape != (len(features), len(SITE_ACTIONS))
        or len(features) < 2 or ridge <= 0.0
        or not np.all(np.isfinite(features)) or not np.all(np.isfinite(residual_targets))
    ):
        raise ValueError("Daphnet patient-residual fit arrays are invalid")
    mean = features.mean(axis=0, dtype=np.float64)
    scale = features.std(axis=0, dtype=np.float64)
    scale[scale < 1e-8] = 1.0
    normalized = (features - mean) / scale
    design = np.concatenate((np.ones((len(features), 1)), normalized), axis=1)
    gram = design.T @ design
    penalty = np.eye(design.shape[1], dtype=np.float64) * ridge
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(gram + penalty, design.T @ residual_targets)
    return RidgeResidualModel(mean, scale, coefficients)


def predict_ridge_residual(model: RidgeResidualModel, features: np.ndarray) -> np.ndarray:
    if features.ndim != 2 or features.shape[1] != len(model.feature_mean):
        raise ValueError("Daphnet patient-residual prediction features are invalid")
    normalized = (features - model.feature_mean) / model.feature_scale
    design = np.concatenate((np.ones((len(features), 1)), normalized), axis=1)
    result = design @ model.coefficients
    if result.shape != (len(features), len(SITE_ACTIONS)) or not np.all(np.isfinite(result)):
        raise RuntimeError("Daphnet patient-residual prediction became invalid")
    return result


def apply_residual_recipe(
    shared_risks: np.ndarray,
    residual_predictions: np.ndarray,
    fallback_actions: np.ndarray,
    margin_scale: float,
    recipe: ResidualRecipe,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        shared_risks.shape != residual_predictions.shape
        or shared_risks.shape != (len(fallback_actions), len(SITE_ACTIONS))
        or any(int(action) not in SITE_ACTIONS for action in fallback_actions)
        or not 0.0 < recipe.patient_weight <= 1.0
        or recipe.normalized_margin < 0.0
        or not np.isfinite(margin_scale) or margin_scale <= 0.0
    ):
        raise ValueError("Daphnet patient-residual recipe arrays are invalid")
    risks = shared_risks + recipe.patient_weight * residual_predictions
    best_indices = np.argmin(risks, axis=1)
    best_actions = np.asarray(
        [SITE_ACTIONS[int(index)] for index in best_indices], dtype=np.int8)
    fallback_indices = np.asarray(
        [SITE_ACTIONS.index(int(action)) for action in fallback_actions], dtype=np.int64)
    advantage = risks[np.arange(len(risks)), fallback_indices] - risks[
        np.arange(len(risks)), best_indices]
    switched = (
        (best_actions != fallback_actions)
        & (advantage >= recipe.normalized_margin * margin_scale)
    )
    return np.where(switched, best_actions, fallback_actions).astype(np.int8), switched, risks


def _recipe_key(
    loss: float, switches: int, recipe: ResidualRecipe,
) -> tuple[float, int, float, float, float]:
    return loss, switches, -recipe.ridge, -recipe.normalized_margin, recipe.patient_weight


def _recipe_payload(recipe: ResidualRecipe) -> dict[str, float]:
    return {
        "ridge": recipe.ridge,
        "patient_weight": recipe.patient_weight,
        "normalized_margin": recipe.normalized_margin,
    }


def run_patient_local_residual_risk(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
    retained_shared_adapter: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_patient_residual_config(config)
    if retained_shared_adapter.get("schema") != (
        "autorole.daphnet-patient-calibrated-selective-adapter-retained.v1"
    ):
        raise ValueError("Daphnet patient-residual retained adapter changed")
    retained_rows = {
        int(row["held_subject"]): row
        for row in retained_shared_adapter["result"]["by_subject"]}
    if tuple(sorted(retained_rows)) != EVALUATION_SUBJECTS:
        raise ValueError("Daphnet patient-residual retained adapter roster changed")
    mode_features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge_decoder = float(config["decoder"]["ridge"])
    recipes = residual_recipe_grid(config)
    fold_count = int(config["patient_residual"]["blocked_folds"])
    embargo = int(config["patient_residual"]["embargo_blocks_each_side"])
    subject_rows = []
    for held in EVALUATION_SUBJECTS:
        outer = tuple(subject for subject in range(1, 7) if subject != held)
        train = np.flatnonzero(np.isin(epochs.subjects, outer))
        predictions, weights = _predictions_and_weights(
            mode_features, train, ridge_decoder)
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
                mode_features, epochs, blocks, ridge_decoder)[0])
        bundles, model_reports = _train_direct_ensemble(
            training_sequences, config["shared_model"])
        calibration_sequences = _sequences_for_blocks(
            calibration_blocks, prefix_action, mode_features, blocks, predictions, weights)
        evaluation_sequences = _sequences_for_blocks(
            evaluation_blocks, prefix_action, mode_features, blocks, predictions, weights)
        calibration_features = _sequence_array(calibration_sequences, "features").astype(np.float64)
        evaluation_features = _sequence_array(evaluation_sequences, "features").astype(np.float64)
        calibration_targets = _sequence_array(calibration_sequences, "targets").astype(np.float64)
        evaluation_targets = _sequence_array(evaluation_sequences, "targets").astype(np.float64)
        calibration_block_order = _sequence_array(calibration_sequences, "block_indices")
        evaluation_block_order = _sequence_array(evaluation_sequences, "block_indices")
        if (
            not np.array_equal(calibration_block_order, calibration_blocks)
            or not np.array_equal(evaluation_block_order, evaluation_blocks)
        ):
            raise RuntimeError("Daphnet patient-residual sequence order changed")
        calibration_shared = _risk_stack(bundles, calibration_sequences).mean(axis=0)
        evaluation_shared = _risk_stack(bundles, evaluation_sequences).mean(axis=0)
        residual_targets = calibration_targets - calibration_shared
        spans = calibration_targets.max(axis=1) - calibration_targets.min(axis=1)
        positive = spans[spans > 1e-12]
        margin_scale = float(np.median(positive)) if len(positive) else 1.0
        folds = contiguous_segment_folds(calibration_block_order, blocks, fold_count)
        segments = blocks.segment_ids[calibration_block_order]
        oof_by_ridge = {}
        fold_train_counts = {}
        for ridge in config["patient_residual"]["ridge"]:
            oof = np.full_like(residual_targets, np.nan)
            counts = []
            for fold in range(fold_count):
                train_mask = embargoed_training_mask(folds, segments, fold, embargo)
                validation_mask = folds == fold
                model = fit_ridge_residual(
                    calibration_features[train_mask], residual_targets[train_mask], float(ridge))
                oof[validation_mask] = predict_ridge_residual(
                    model, calibration_features[validation_mask])
                counts.append(int(np.count_nonzero(train_mask)))
            if not np.all(np.isfinite(oof)):
                raise RuntimeError("Daphnet patient-residual OOF predictions are incomplete")
            oof_by_ridge[float(ridge)] = oof
            fold_train_counts[str(float(ridge))] = counts

        scored = []
        for recipe in recipes:
            actions, switched, _ = apply_residual_recipe(
                calibration_shared, oof_by_ridge[recipe.ridge],
                calibration_fallback, margin_scale, recipe)
            metrics = epoch_schedule_metrics(
                _epoch_actions(prefix_action, actions), calibration_blocks, blocks,
                predictions, mode_features.labels, weights)
            scored.append((
                *_recipe_key(float(metrics["loss"]), int(np.count_nonzero(switched)), recipe),
                recipe, metrics,
            ))
        selected_row = min(scored)
        recipe = selected_row[-2]
        oof_metrics = selected_row[-1]
        final_model = fit_ridge_residual(
            calibration_features, residual_targets, recipe.ridge)
        evaluation_residual = predict_ridge_residual(final_model, evaluation_features)
        selected, switched, patient_risks = apply_residual_recipe(
            evaluation_shared, evaluation_residual,
            evaluation_fallback, margin_scale, recipe)
        selected_epoch = _epoch_actions(prefix_action, selected)
        patient_metrics = epoch_schedule_metrics(
            selected_epoch, evaluation_blocks, blocks,
            predictions, mode_features.labels, weights)
        oracle_epoch, oracle_actions = build_prefix_oracle_epoch_actions(
            evaluation_targets, prefix_action)
        oracle = epoch_schedule_metrics(
            oracle_epoch, evaluation_blocks, blocks,
            predictions, mode_features.labels, weights)
        retained = retained_rows[held]
        event_rows = blocks.epoch_indices[evaluation_blocks].reshape(-1)
        event_epochs = int(np.count_nonzero(mode_features.labels[event_rows] > 0.5))
        if (event_epochs > 0) != (held in EVENT_SUBJECTS):
            raise ValueError(f"Daphnet subject {held} evaluation event roster changed")
        subject_rows.append({
            "held_subject": held,
            "calibration_recording": calibration_recording,
            "evaluation_recordings": list(evaluation_recordings),
            "calibration_blocks": len(calibration_blocks),
            "evaluation_blocks": len(evaluation_blocks),
            "calibration_fold_counts": {
                str(fold): int(np.count_nonzero(folds == fold)) for fold in range(fold_count)},
            "fold_train_counts": fold_train_counts[str(recipe.ridge)],
            "evaluation_event_epochs": event_epochs,
            "event_bearing_evaluation": event_epochs > 0,
            "prefix_site": NODE_NAMES[SITE_ACTIONS.index(prefix_action)],
            "reference_arm": reference_name,
            "strong_reference": reference,
            "retained_shared_adapter": retained["patient_calibrated_adapter"],
            "selected_recipe": _recipe_payload(recipe),
            "blocked_oof_patient_residual": oof_metrics,
            "patient_local_residual": patient_metrics,
            "prefix_remainder_site_oracle": oracle,
            "relative_gain": (
                float(reference["loss"]) - float(patient_metrics["loss"]))
                / float(reference["loss"]),
            "switches": int(np.count_nonzero(switched)),
            "switch_fraction": float(np.mean(switched)),
            "switch_precision": float(np.mean(selected[switched] == oracle_actions[switched]))
            if np.any(switched) else 0.0,
            "feature_count": calibration_features.shape[1],
            "coefficient_l2": float(np.linalg.norm(final_model.coefficients)),
            "model_reports": model_reports,
            "schedule_sha256": {
                "reference": hashlib.sha256(
                    evaluation_schedules[reference_name].tobytes()).hexdigest(),
                "patient_residual": hashlib.sha256(selected_epoch.tobytes()).hexdigest(),
                "oracle": hashlib.sha256(oracle_epoch.tobytes()).hexdigest(),
                "patient_risk": hashlib.sha256(patient_risks.tobytes()).hexdigest(),
            },
        })

    reference_loss = float(np.mean([row["strong_reference"]["loss"] for row in subject_rows]))
    shared_loss = float(np.mean([
        row["retained_shared_adapter"]["loss"] for row in subject_rows]))
    patient_loss = float(np.mean([row["patient_local_residual"]["loss"] for row in subject_rows]))
    oracle_loss = float(np.mean([
        row["prefix_remainder_site_oracle"]["loss"] for row in subject_rows]))
    gain = (reference_loss - patient_loss) / reference_loss
    wins = sum(
        row["patient_local_residual"]["loss"] < row["strong_reference"]["loss"]
        for row in subject_rows)
    event_wins = sum(
        row["patient_local_residual"]["loss"] < row["strong_reference"]["loss"]
        for row in subject_rows if row["event_bearing_evaluation"])
    no_event_noninferiority = all(
        row["patient_local_residual"]["loss"] <= row["strong_reference"]["loss"]
        for row in subject_rows if not row["event_bearing_evaluation"])
    exact_work = all(
        row["patient_local_residual"]["high_rate_site_epochs"]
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
    }
    return {
        "schema": "autorole.daphnet-patient-local-residual-risk-result.v1",
        "decision": (
            "OPEN_PATIENT_LOCAL_RESPONSIBILITY"
            if all(checks.values()) else "REJECT_DAPHNET_PATIENT_LOCAL_RESIDUAL"),
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "strong_reference_loss": reference_loss,
                "retained_shared_adapter_loss": shared_loss,
                "patient_local_residual_loss": patient_loss,
                "prefix_remainder_site_oracle_loss": oracle_loss,
                "relative_gain": gain,
                "gain_over_retained_shared_adapter": (shared_loss - patient_loss) / shared_loss,
                "subject_wins": wins,
                "event_subject_wins": event_wins,
                "event_subject_count": len(EVENT_SUBJECTS),
                "no_event_subject_count": len(NO_EVENT_SUBJECTS),
                "switch_fraction": float(np.mean([
                    row["switch_fraction"] for row in subject_rows])),
                "switch_precision": float(np.mean([
                    row["switch_precision"] for row in subject_rows])),
            },
            "checks": checks,
        },
        "scientific_boundary": {
            "patient_training_uses_calibration_labels_and_counterfactual_losses": True,
            "evaluation_labels_and_losses_used_for_action_model_or_recipe": False,
            "shared_model_excludes_held_subject": True,
            "blocked_calibration_oof_selection": True,
            "task_admission_eligible": all(checks.values()),
            "network_admission_eligible": False,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "evaluated_subjects": list(EVALUATION_SUBJECTS),
            "reserved_subjects_opened": [],
            "network_q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "ResidualRecipe",
    "RidgeResidualModel",
    "apply_residual_recipe",
    "contiguous_segment_folds",
    "embargoed_training_mask",
    "fit_ridge_residual",
    "predict_ridge_residual",
    "residual_recipe_grid",
    "run_patient_local_residual_risk",
    "validate_patient_residual_config",
]
