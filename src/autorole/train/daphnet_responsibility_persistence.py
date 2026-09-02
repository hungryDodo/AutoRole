"""Temporal-persistence diagnostic for Daphnet single-site responsibility."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
from autorole.train.daphnet_temporal_allocation import (
    ACTION_COSTS,
    ACTION_COUNT,
    NODE_NAMES,
    _action_features,
    _control_schedules,
    _schedule_metrics,
    build_blocks,
    extract_features,
    fit_masked_decoder,
)


SITE_ACTIONS = (1, 2, 4)


def validate_responsibility_persistence_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-responsibility-persistence.v1":
        raise ValueError("Daphnet responsibility-persistence schema mismatch")
    data = config.get("data")
    responsibility = config.get("responsibility")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (data, responsibility, gate)):
        raise ValueError("Daphnet responsibility-persistence sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet responsibility-persistence subject roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet responsibility-persistence reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet responsibility-persistence timing changed")
    expected = {
        "single_site_actions": [1, 2, 4],
        "segment_initialization": "nested_outer_train_static_site",
        "subsequent_action": "previous_block_counterfactual_best_site",
        "no_cross_segment_state": True,
    }
    if dict(responsibility) != expected:
        raise ValueError("Daphnet responsibility-persistence action rule changed")
    if gate.get("minimum_subject_wins") != 5 or float(gate.get("minimum_relative_gain", 0.0)) != 0.05:
        raise ValueError("Daphnet responsibility-persistence gate changed")
    if float(config.get("decoder", {}).get("ridge", 0.0)) <= 0.0:
        raise ValueError("Daphnet responsibility-persistence decoder ridge must be positive")
    return config


def previous_best_schedule(
    current_best: np.ndarray, segments: np.ndarray, initial_action: int,
) -> np.ndarray:
    if current_best.ndim != 1 or segments.shape != current_best.shape or not len(current_best):
        raise ValueError("Daphnet responsibility sequence is invalid")
    if initial_action not in SITE_ACTIONS or any(int(action) not in SITE_ACTIONS for action in current_best):
        raise ValueError("Daphnet responsibility action is not single-site")
    schedule = np.empty_like(current_best, dtype=np.int8)
    for index in range(len(current_best)):
        if index == 0 or segments[index] != segments[index - 1]:
            schedule[index] = initial_action
        else:
            schedule[index] = current_best[index - 1]
    return schedule


def responsibility_transition_summary(
    actions: np.ndarray, segments: np.ndarray,
) -> dict[str, Any]:
    if actions.ndim != 1 or segments.shape != actions.shape:
        raise ValueError("Daphnet responsibility transition sequence is invalid")
    counts = np.zeros((3, 3), dtype=np.int64)
    runs: list[int] = []
    for segment in np.unique(segments).tolist():
        local = actions[segments == segment]
        if not len(local):
            continue
        run = 1
        for previous, current in zip(local[:-1], local[1:], strict=True):
            source = SITE_ACTIONS.index(int(previous))
            target = SITE_ACTIONS.index(int(current))
            counts[source, target] += 1
            if previous == current:
                run += 1
            else:
                runs.append(run)
                run = 1
        runs.append(run)
    transitions = int(np.sum(counts))
    return {
        "site_order": list(NODE_NAMES),
        "transition_counts": counts.tolist(),
        "transitions": transitions,
        "self_transition_fraction": (
            float(np.trace(counts) / transitions) if transitions else 0.0),
        "mean_run_blocks": float(np.mean(runs)) if runs else 0.0,
        "median_run_blocks": float(np.median(runs)) if runs else 0.0,
        "maximum_run_blocks": max(runs, default=0),
    }


def _predictions_and_weights(features, rows: np.ndarray, ridge: float) -> tuple[np.ndarray, np.ndarray]:
    model, positive, negative = fit_masked_decoder(features, rows, ridge)
    epoch_rows = np.arange(len(features.labels), dtype=np.int64)
    predictions = np.stack([
        np.clip(model.predict(_action_features(features, epoch_rows, action)), 0.0, 1.0)
        for action in range(ACTION_COUNT)
    ], axis=1)
    return predictions, np.where(features.labels > 0.5, positive, negative)


def _single_site_losses(
    held_blocks: np.ndarray, blocks, predictions: np.ndarray,
    labels: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    losses = np.empty((len(held_blocks), len(SITE_ACTIONS)), dtype=np.float64)
    for local, block in enumerate(held_blocks.tolist()):
        rows = blocks.epoch_indices[block]
        for site, action in enumerate(SITE_ACTIONS):
            losses[local, site] = float(np.sum(
                weights[rows] * np.square(predictions[rows, action] - labels[rows]),
                dtype=np.float64,
            ))
    return losses


def _nested_static_action(held: int, features, epochs, blocks, ridge: float) -> int:
    outer = tuple(subject for subject in range(1, 7) if subject != held)
    losses: dict[int, list[float]] = {action: [] for action in SITE_ACTIONS}
    for validation in outer:
        train = np.flatnonzero(np.isin(epochs.subjects, [subject for subject in outer if subject != validation]))
        predictions, weights = _predictions_and_weights(features, train, ridge)
        held_blocks = np.flatnonzero(blocks.subjects == validation)
        for action in SITE_ACTIONS:
            schedule = np.full(len(held_blocks), action, dtype=np.int8)
            metrics = _schedule_metrics(
                schedule, held_blocks, blocks, predictions, features.labels, weights)
            losses[action].append(float(metrics["loss"]))
    return min(SITE_ACTIONS, key=lambda action: (float(np.mean(losses[action])), action))


def run_responsibility_persistence(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_responsibility_persistence_config(config)
    features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge = float(config["decoder"]["ridge"])
    subject_rows = []
    for held in range(1, 7):
        train = np.flatnonzero(epochs.subjects != held)
        predictions, weights = _predictions_and_weights(features, train, ridge)
        held_blocks = np.flatnonzero(blocks.subjects == held)
        segments = blocks.segment_ids[held_blocks]
        site_losses = _single_site_losses(
            held_blocks, blocks, predictions, features.labels, weights)
        current_best = np.asarray([
            SITE_ACTIONS[int(index)] for index in np.argmin(site_losses, axis=1)
        ], dtype=np.int8)
        initial = _nested_static_action(held, features, epochs, blocks, ridge)
        previous_best = previous_best_schedule(current_best, segments, initial)
        static = np.full(len(held_blocks), initial, dtype=np.int8)
        controls = _control_schedules(blocks, held_blocks)
        control_metrics = {
            name: _schedule_metrics(schedule, held_blocks, blocks, predictions, features.labels, weights)
            for name, schedule in controls.items()
        }
        reference_name = min(control_metrics, key=lambda name: (control_metrics[name]["loss"], name))
        reference = control_metrics[reference_name]
        arms = {
            "nested_static_site": _schedule_metrics(
                static, held_blocks, blocks, predictions, features.labels, weights),
            "previous_best_site": _schedule_metrics(
                previous_best, held_blocks, blocks, predictions, features.labels, weights),
            "current_best_site_oracle": _schedule_metrics(
                current_best, held_blocks, blocks, predictions, features.labels, weights),
        }
        subject_rows.append({
            "held_subject": held,
            "blocks": len(held_blocks),
            "nested_static_site": NODE_NAMES[SITE_ACTIONS.index(initial)],
            "reference_arm": reference_name,
            "reference": reference,
            "arms": arms,
            "previous_best_relative_gain": (
                float(reference["loss"]) - float(arms["previous_best_site"]["loss"]))
                / float(reference["loss"]),
            "previous_matches_current_fraction": float(np.mean(previous_best == current_best)),
            "current_best_site_counts": {
                NODE_NAMES[index]: int(np.count_nonzero(current_best == action))
                for index, action in enumerate(SITE_ACTIONS)
            },
            "transition": responsibility_transition_summary(current_best, segments),
            "schedule_sha256": {
                "static": hashlib.sha256(static.tobytes()).hexdigest(),
                "previous_best": hashlib.sha256(previous_best.tobytes()).hexdigest(),
                "current_best": hashlib.sha256(current_best.tobytes()).hexdigest(),
            },
        })

    reference_loss = float(np.mean([row["reference"]["loss"] for row in subject_rows]))
    arm_losses = {
        name: float(np.mean([row["arms"][name]["loss"] for row in subject_rows]))
        for name in ("nested_static_site", "previous_best_site", "current_best_site_oracle")
    }
    previous_gain = (reference_loss - arm_losses["previous_best_site"]) / reference_loss
    previous_wins = sum(
        row["arms"]["previous_best_site"]["loss"] < row["reference"]["loss"]
        for row in subject_rows
    )
    prior = config["prior_evidence"]["action_family"]
    tolerance = float(config["gate"]["require_prior_reproduction_tolerance"])
    reproduction = {
        "reference_loss_difference": reference_loss - float(prior["expected_reference_loss"]),
        "current_site_oracle_loss_difference": (
            arm_losses["current_best_site_oracle"]
            - float(prior["expected_current_site_oracle_loss"])),
    }
    reproduction["passed"] = all(abs(value) <= tolerance for value in reproduction.values())
    exact_work = all(
        all(row["arms"][name]["high_rate_node_blocks"] == row["blocks"] for name in row["arms"])
        for row in subject_rows
    )
    checks = {
        "minimum_relative_gain": previous_gain >= float(config["gate"]["minimum_relative_gain"]),
        "minimum_subject_wins": previous_wins >= int(config["gate"]["minimum_subject_wins"]),
        "exact_work": exact_work,
        "prior_reproduced": reproduction["passed"],
    }
    pooled_counts = np.sum(np.asarray([
        row["transition"]["transition_counts"] for row in subject_rows], dtype=np.int64), axis=0)
    pooled_transitions = int(np.sum(pooled_counts))
    return {
        "schema": "autorole.daphnet-responsibility-persistence-result.v1",
        "decision": (
            "OPEN_PRIOR_HISTORY_RESPONSIBILITY_TEACHER"
            if all(checks.values())
            else "PIVOT_SHORTER_WITHIN_BLOCK_RESPONSIBILITY_CUT"),
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "reference_loss": reference_loss,
                "arm_losses": arm_losses,
                "previous_best_relative_gain": previous_gain,
                "previous_best_subject_wins": previous_wins,
                "previous_matches_current_fraction": float(np.mean([
                    row["previous_matches_current_fraction"] for row in subject_rows])),
                "transition_counts": pooled_counts.tolist(),
                "self_transition_fraction": (
                    float(np.trace(pooled_counts) / pooled_transitions) if pooled_transitions else 0.0),
            },
            "reproduction": reproduction,
            "checks": checks,
        },
        "scientific_boundary": {
            "previous_counterfactual_losses_used": True,
            "current_values_labels_or_losses_used_at_decision": False,
            "causal_timing_but_privileged_feedback": True,
            "admission_eligible": False,
            "exact_per_segment_high_rate_work": True,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "reserved_subjects_opened": [],
            "network_q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "previous_best_schedule",
    "responsibility_transition_summary",
    "run_responsibility_persistence",
    "validate_responsibility_persistence_config",
]
