"""Cross-fitted selective ensemble for paid-prefix Daphnet responsibility."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations, product
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
from autorole.train.daphnet_prefix_conditioned_teacher import (
    RiskSequence,
    _epoch_actions,
    _subject_sequences,
    predict_risk_sequences,
    train_risk_model,
)
from autorole.train.daphnet_responsibility_persistence import (
    SITE_ACTIONS,
    _nested_static_action,
    _predictions_and_weights,
)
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
class AbstentionRecipe:
    minimum_agreeing_seeds: int
    predicted_risk_margin: float
    prefix_event_probability_floor: float


@dataclass(frozen=True)
class CrossFitRecord:
    subject: int
    ensemble_risks: np.ndarray
    seed_choices: np.ndarray
    targets: np.ndarray
    prefix_probability: np.ndarray


EXPECTED_GRID = {
    "minimum_agreeing_seeds": [2, 3],
    "predicted_risk_margins": [0.0, 0.0025, 0.005, 0.01, 0.02],
    "prefix_event_probability_floors": [0.0, 0.25, 0.5],
    "fallback": "nested_outer_train_static_site",
    "select_by": "subject_balanced_cross_fitted_remainder_risk",
    "tie_break": "fewer_switches_then_stricter_recipe",
}


def validate_selective_ensemble_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-selective-prefix-ensemble.v1":
        raise ValueError("Daphnet selective-ensemble schema mismatch")
    data = config.get("data")
    model = config.get("direct_model")
    grid = config.get("abstention_grid")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (data, model, grid, gate)):
        raise ValueError("Daphnet selective-ensemble sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet selective-ensemble subject roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet selective-ensemble reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet selective-ensemble timing changed")
    expected_model = {
        "hidden": 52,
        "train_epochs": 160,
        "learning_rate": 0.003,
        "weight_decay": 0.0001,
        "regret_weight": 2.0,
        "seeds": [31627, 31643, 31649],
        "no_model_hyperparameter_sweep": True,
    }
    if dict(model) != expected_model:
        raise ValueError("Daphnet selective-ensemble model budget changed")
    if dict(grid) != EXPECTED_GRID:
        raise ValueError("Daphnet selective-ensemble abstention grid changed")
    expected_reference = {
        "primary": "nested_outer_train_selected_complete_control",
        "diagnostic": "held_subject_best_complete_control_envelope",
        "exact_high_rate_site_epoch_work": True,
    }
    if dict(config.get("reference", {})) != expected_reference:
        raise ValueError("Daphnet selective-ensemble reference changed")
    if float(gate.get("minimum_relative_gain", 0.0)) != 0.05 or gate.get("minimum_subject_wins") != 5:
        raise ValueError("Daphnet selective-ensemble gate changed")
    return config


def recipe_grid(config: Mapping[str, Any]) -> tuple[AbstentionRecipe, ...]:
    grid = config["abstention_grid"]
    return tuple(AbstentionRecipe(int(votes), float(margin), float(event)) for votes, margin, event in product(
        grid["minimum_agreeing_seeds"],
        grid["predicted_risk_margins"],
        grid["prefix_event_probability_floors"],
    ))


def apply_abstention_recipe(
    ensemble_risks: np.ndarray, seed_choices: np.ndarray,
    prefix_probability: np.ndarray, fallback_action: int,
    recipe: AbstentionRecipe,
) -> tuple[np.ndarray, np.ndarray]:
    if (
        ensemble_risks.ndim != 2 or ensemble_risks.shape[1] != len(SITE_ACTIONS)
        or seed_choices.ndim != 2 or seed_choices.shape[1] != len(ensemble_risks)
        or prefix_probability.shape != (len(ensemble_risks),)
        or fallback_action not in SITE_ACTIONS
    ):
        raise ValueError("Daphnet selective-ensemble recipe arrays are invalid")
    best_indices = np.argmin(ensemble_risks, axis=1)
    best_actions = np.asarray([SITE_ACTIONS[int(index)] for index in best_indices], dtype=np.int8)
    fallback_index = SITE_ACTIONS.index(fallback_action)
    margins = ensemble_risks[:, fallback_index] - ensemble_risks[np.arange(len(best_indices)), best_indices]
    votes = np.sum(seed_choices == best_actions[None, :], axis=0)
    switch = (
        (best_actions != fallback_action)
        & (votes >= recipe.minimum_agreeing_seeds)
        & (margins >= recipe.predicted_risk_margin)
        & (prefix_probability >= recipe.prefix_event_probability_floor)
    )
    selected = np.where(switch, best_actions, fallback_action).astype(np.int8)
    return selected, switch


def select_cross_fitted_recipe(
    records: list[CrossFitRecord], fallback_action: int,
    candidates: tuple[AbstentionRecipe, ...],
) -> tuple[AbstentionRecipe, dict[str, Any]]:
    if not records or not candidates:
        raise ValueError("Daphnet selective-ensemble cross-fit roster is empty")
    scored = []
    for recipe in candidates:
        subject_losses = []
        switches = 0
        blocks = 0
        for record in records:
            selected, switched = apply_abstention_recipe(
                record.ensemble_risks, record.seed_choices,
                record.prefix_probability, fallback_action, recipe)
            indices = np.asarray([SITE_ACTIONS.index(int(action)) for action in selected])
            subject_losses.append(float(np.mean(record.targets[np.arange(len(indices)), indices])))
            switches += int(np.count_nonzero(switched))
            blocks += len(selected)
        scored.append((
            float(np.mean(subject_losses)),
            switches / blocks,
            -recipe.minimum_agreeing_seeds,
            -recipe.predicted_risk_margin,
            -recipe.prefix_event_probability_floor,
            recipe,
        ))
    best = min(scored)
    return best[-1], {
        "subject_balanced_remainder_risk": best[0],
        "switch_fraction": best[1],
        "candidate_count": len(candidates),
    }


def _nested_control_name(
    held: int, outer: tuple[int, ...], mode_features, epochs, blocks, ridge: float,
) -> tuple[str, dict[str, float]]:
    losses: dict[str, list[float]] = {}
    for validation in outer:
        train = np.flatnonzero(np.isin(
            epochs.subjects, [subject for subject in outer if subject != validation]))
        predictions, weights = _predictions_and_weights(mode_features, train, ridge)
        held_blocks = np.flatnonzero(blocks.subjects == validation)
        for name, schedule in _control_schedules(blocks, held_blocks).items():
            metrics = epoch_schedule_metrics(
                np.repeat(schedule, 4), held_blocks, blocks,
                predictions, mode_features.labels, weights)
            losses.setdefault(name, []).append(float(metrics["loss"]))
    means = {name: float(np.mean(values)) for name, values in losses.items()}
    return min(means, key=lambda name: (means[name], name)), means


def _train_direct_ensemble(
    sequences: list[RiskSequence], model_config: Mapping[str, Any],
) -> tuple[list[Any], list[dict[str, Any]]]:
    bundles = []
    reports = []
    for seed in model_config["seeds"]:
        bundle = train_risk_model(
            sequences, kind="direct", direct_hidden=int(model_config["hidden"]),
            recurrent_hidden=16, epochs=int(model_config["train_epochs"]),
            learning_rate=float(model_config["learning_rate"]),
            weight_decay=float(model_config["weight_decay"]), seed=int(seed))
        bundles.append(bundle)
        reports.append({
            "seed": int(seed), "parameter_count": bundle.parameter_count,
            "final_train_loss": bundle.final_train_loss,
        })
    return bundles, reports


def _ensemble_predictions(
    bundles: list[Any], sequences: list[RiskSequence],
) -> tuple[np.ndarray, np.ndarray]:
    predictions = np.stack([
        predict_risk_sequences(bundle, sequences) for bundle in bundles], axis=0)
    choices = np.asarray([
        [[SITE_ACTIONS[int(index)] for index in np.argmin(seed_rows, axis=1)]]
        for seed_rows in predictions
    ], dtype=np.int8)[:, 0]
    return predictions.mean(axis=0), choices


def run_selective_prefix_ensemble(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_selective_ensemble_config(config)
    mode_features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge = float(config["decoder"]["ridge"])
    model_config = config["direct_model"]
    candidates = recipe_grid(config)
    subject_rows = []
    for held in range(1, 7):
        outer = tuple(subject for subject in range(1, 7) if subject != held)
        fallback_action = _nested_static_action(held, mode_features, epochs, blocks, ridge)
        artifacts = {}
        for teacher in outer:
            decoder_subjects = tuple(subject for subject in outer if subject != teacher)
            artifacts[teacher] = _subject_sequences(
                teacher, decoder_subjects, fallback_action,
                mode_features, epochs, blocks, ridge)[0]
        crossfit_records = []
        for validation in outer:
            train_sequences = [
                sequence for subject in outer if subject != validation
                for sequence in artifacts[subject]
            ]
            bundles, _ = _train_direct_ensemble(train_sequences, model_config)
            ensemble_risks, seed_choices = _ensemble_predictions(
                bundles, artifacts[validation])
            features = np.concatenate([
                sequence.features for sequence in artifacts[validation]])
            targets = np.concatenate([
                sequence.targets for sequence in artifacts[validation]])
            crossfit_records.append(CrossFitRecord(
                validation, ensemble_risks, seed_choices, targets, features[:, -3]))
        recipe, recipe_fit = select_cross_fitted_recipe(
            crossfit_records, fallback_action, candidates)

        all_train = [sequence for subject in outer for sequence in artifacts[subject]]
        bundles, model_reports = _train_direct_ensemble(all_train, model_config)
        held_sequences, predictions, weights, held_blocks = _subject_sequences(
            held, outer, fallback_action, mode_features, epochs, blocks, ridge)
        ensemble_risks, seed_choices = _ensemble_predictions(bundles, held_sequences)
        held_features = np.concatenate([sequence.features for sequence in held_sequences])
        held_targets = np.concatenate([sequence.targets for sequence in held_sequences])
        selected, switched = apply_abstention_recipe(
            ensemble_risks, seed_choices, held_features[:, -3], fallback_action, recipe)
        selected_epoch = _epoch_actions(fallback_action, selected)
        selective = epoch_schedule_metrics(
            selected_epoch, held_blocks, blocks,
            predictions, mode_features.labels, weights)
        static_epoch = np.full(len(held_blocks) * 4, fallback_action, dtype=np.int8)
        static = epoch_schedule_metrics(
            static_epoch, held_blocks, blocks,
            predictions, mode_features.labels, weights)
        control_name, control_fit_losses = _nested_control_name(
            held, outer, mode_features, epochs, blocks, ridge)
        controls = _control_schedules(blocks, held_blocks)
        legal_reference = epoch_schedule_metrics(
            np.repeat(controls[control_name], 4), held_blocks, blocks,
            predictions, mode_features.labels, weights)
        held_control_metrics = {
            name: epoch_schedule_metrics(
                np.repeat(schedule, 4), held_blocks, blocks,
                predictions, mode_features.labels, weights)
            for name, schedule in controls.items()
        }
        held_envelope_name = min(
            held_control_metrics, key=lambda name: (held_control_metrics[name]["loss"], name))
        held_envelope = held_control_metrics[held_envelope_name]
        oracle_epoch, oracle_actions = build_prefix_oracle_epoch_actions(
            held_targets, fallback_action)
        oracle = epoch_schedule_metrics(
            oracle_epoch, held_blocks, blocks,
            predictions, mode_features.labels, weights)
        selected_indices = np.asarray([SITE_ACTIONS.index(int(action)) for action in selected])
        regret = held_targets[np.arange(len(selected)), selected_indices] - np.min(held_targets, axis=1)
        seed_disagreements = [
            float(np.mean(left != right)) for left, right in combinations(seed_choices, 2)]
        subject_rows.append({
            "held_subject": held,
            "blocks": len(held_blocks),
            "fallback_site": NODE_NAMES[SITE_ACTIONS.index(fallback_action)],
            "selected_recipe": {
                "minimum_agreeing_seeds": recipe.minimum_agreeing_seeds,
                "predicted_risk_margin": recipe.predicted_risk_margin,
                "prefix_event_probability_floor": recipe.prefix_event_probability_floor,
            },
            "recipe_cross_fit": recipe_fit,
            "nested_control_name": control_name,
            "nested_control_fit_losses": control_fit_losses,
            "legal_reference": legal_reference,
            "nested_static": static,
            "held_envelope_name": held_envelope_name,
            "held_envelope": held_envelope,
            "selective_ensemble": selective,
            "prefix_remainder_site_oracle": oracle,
            "relative_gain": (
                float(legal_reference["loss"]) - float(selective["loss"]))
                / float(legal_reference["loss"]),
            "switches": int(np.count_nonzero(switched)),
            "switch_fraction": float(np.mean(switched)),
            "switch_precision": float(np.mean(selected[switched] == oracle_actions[switched]))
            if np.any(switched) else 0.0,
            "best_site_accuracy": float(np.mean(selected == oracle_actions)),
            "mean_remainder_regret": float(np.mean(regret)),
            "mean_seed_action_disagreement": float(np.mean(seed_disagreements)),
            "model_reports": model_reports,
            "schedule_sha256": hashlib.sha256(selected_epoch.tobytes()).hexdigest(),
        })

    legal_loss = float(np.mean([row["legal_reference"]["loss"] for row in subject_rows]))
    static_loss = float(np.mean([row["nested_static"]["loss"] for row in subject_rows]))
    selective_loss = float(np.mean([
        row["selective_ensemble"]["loss"] for row in subject_rows]))
    held_envelope_loss = float(np.mean([row["held_envelope"]["loss"] for row in subject_rows]))
    oracle_loss = float(np.mean([
        row["prefix_remainder_site_oracle"]["loss"] for row in subject_rows]))
    gain = (legal_loss - selective_loss) / legal_loss
    wins = sum(
        row["selective_ensemble"]["loss"] < row["legal_reference"]["loss"]
        for row in subject_rows)
    exact_work = all(
        row["selective_ensemble"]["high_rate_site_epochs"]
        == row["legal_reference"]["high_rate_site_epochs"]
        == row["blocks"] * 4 for row in subject_rows)
    checks = {
        "minimum_relative_gain": gain >= float(config["gate"]["minimum_relative_gain"]),
        "minimum_subject_wins": wins >= int(config["gate"]["minimum_subject_wins"]),
        "exact_site_epoch_work": exact_work,
    }
    return {
        "schema": "autorole.daphnet-selective-prefix-ensemble-result.v1",
        "decision": (
            "OPEN_SELECTIVE_PREFIX_RESPONSIBILITY"
            if all(checks.values()) else "PIVOT_PATIENT_CALIBRATION_OR_FAULT_TASK"),
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "legal_reference_loss": legal_loss,
                "nested_static_loss": static_loss,
                "selective_ensemble_loss": selective_loss,
                "held_envelope_diagnostic_loss": held_envelope_loss,
                "prefix_oracle_loss": oracle_loss,
                "relative_gain": gain,
                "subject_wins": wins,
                "switch_fraction": float(np.mean([
                    row["switch_fraction"] for row in subject_rows])),
                "switch_precision": float(np.mean([
                    row["switch_precision"] for row in subject_rows])),
            },
            "checks": checks,
        },
        "scientific_boundary": {
            "held_values_labels_losses_used_for_recipe_or_action": False,
            "outer_cross_fitted_recipe_selection": True,
            "same_cut_causal_task_policy": True,
            "all_node_sentinel_telemetry_accounted": False,
            "network_admission_eligible": False,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "reserved_subjects_opened": [],
            "q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "AbstentionRecipe",
    "CrossFitRecord",
    "apply_abstention_recipe",
    "recipe_grid",
    "run_selective_prefix_ensemble",
    "select_cross_fitted_recipe",
    "validate_selective_ensemble_config",
]
