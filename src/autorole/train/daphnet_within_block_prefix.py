"""One-second-prefix opportunity ceiling for Daphnet responsibility assignment."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
from autorole.train.daphnet_responsibility_persistence import (
    SITE_ACTIONS,
    _nested_static_action,
    _predictions_and_weights,
    _single_site_losses,
)
from autorole.train.daphnet_temporal_allocation import (
    ACTION_COSTS,
    NODE_NAMES,
    _control_schedules,
    _schedule_metrics,
    build_blocks,
    extract_features,
)


def validate_within_block_prefix_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-within-block-prefix-opportunity.v1":
        raise ValueError("Daphnet within-block-prefix schema mismatch")
    data = config.get("data")
    protocol = config.get("prefix_protocol")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (data, protocol, gate)):
        raise ValueError("Daphnet within-block-prefix sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet within-block-prefix subject roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet within-block-prefix reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet within-block-prefix timing changed")
    expected = {
        "single_site_actions": [1, 2, 4],
        "paid_prefix_epochs": 1,
        "assigned_remainder_epochs": 3,
        "prefix_site": "nested_outer_train_static_site",
        "remainder_oracle": "current_remainder_labels_and_counterfactual_site_losses",
        "exact_high_rate_site_epochs_per_block": 4,
    }
    if dict(protocol) != expected:
        raise ValueError("Daphnet within-block-prefix protocol changed")
    if gate.get("minimum_subject_wins") != 5 or float(gate.get("minimum_relative_gain", 0.0)) != 0.10:
        raise ValueError("Daphnet within-block-prefix gate changed")
    if float(config.get("decoder", {}).get("ridge", 0.0)) <= 0.0:
        raise ValueError("Daphnet within-block-prefix decoder ridge must be positive")
    return config


def build_prefix_oracle_epoch_actions(
    remainder_site_losses: np.ndarray, prefix_action: int,
) -> tuple[np.ndarray, np.ndarray]:
    if remainder_site_losses.ndim != 2 or remainder_site_losses.shape[1] != len(SITE_ACTIONS):
        raise ValueError("Daphnet prefix remainder losses are invalid")
    if prefix_action not in SITE_ACTIONS:
        raise ValueError("Daphnet prefix action is not single-site")
    remainder = np.asarray([
        SITE_ACTIONS[int(index)] for index in np.argmin(remainder_site_losses, axis=1)
    ], dtype=np.int8)
    actions = np.empty((len(remainder), 4), dtype=np.int8)
    actions[:, 0] = prefix_action
    actions[:, 1:] = remainder[:, None]
    return actions.reshape(-1), remainder


def epoch_schedule_metrics(
    epoch_actions: np.ndarray, held_blocks: np.ndarray, blocks,
    predictions: np.ndarray, labels: np.ndarray, weights: np.ndarray,
) -> dict[str, float | int]:
    epoch_rows = blocks.epoch_indices[held_blocks].reshape(-1)
    if epoch_actions.shape != epoch_rows.shape:
        raise ValueError("Daphnet epoch action schedule length changed")
    if any(int(action) < 0 or int(action) >= len(ACTION_COSTS) for action in epoch_actions):
        raise ValueError("Daphnet epoch action schedule contains an illegal action")
    selected = predictions[epoch_rows, epoch_actions]
    truth = labels[epoch_rows]
    weighted_loss = weights[epoch_rows] * np.square(selected - truth)
    positives = truth > 0.5
    predicted = selected >= 0.5
    false_negative = float(np.mean(~predicted[positives])) if np.any(positives) else 0.0
    false_positive = float(np.mean(predicted[~positives])) if np.any(~positives) else 0.0
    segment_rows = np.repeat(blocks.segment_ids[held_blocks], 4)
    delays: list[int] = []
    for segment in np.unique(segment_rows).tolist():
        local = np.flatnonzero(segment_rows == segment)
        active = positives[local]
        starts = np.flatnonzero(active & np.concatenate(([True], ~active[:-1])))
        for start in starts.tolist():
            stop = start + 1
            while stop < len(active) and active[stop]:
                stop += 1
            detections = np.flatnonzero(predicted[local[start:stop]])
            delays.append(int(detections[0]) if len(detections) else stop - start + 1)
    block_segments = blocks.segment_ids[held_blocks]
    block_remainder = epoch_actions.reshape(-1, 4)[:, 1]
    switches = (block_remainder[1:] != block_remainder[:-1]) & (block_segments[1:] == block_segments[:-1])
    remainder_rows = epoch_rows.reshape(-1, 4)[:, 1:].reshape(-1)
    remainder_actions = epoch_actions.reshape(-1, 4)[:, 1:].reshape(-1)
    remainder_selected = predictions[remainder_rows, remainder_actions]
    remainder_loss = weights[remainder_rows] * np.square(
        remainder_selected - labels[remainder_rows])
    return {
        "loss": float(np.sum(weighted_loss, dtype=np.float64) / np.sum(weights[epoch_rows], dtype=np.float64)),
        "remainder_loss": float(
            np.sum(remainder_loss, dtype=np.float64) / np.sum(weights[remainder_rows], dtype=np.float64)),
        "balanced_error": 0.5 * (false_negative + false_positive),
        "mean_onset_delay_epochs": float(np.mean(delays)) if delays else 0.0,
        "fog_onsets": len(delays),
        "high_rate_site_epochs": int(np.sum(ACTION_COSTS[epoch_actions], dtype=np.int64)),
        "remainder_switches": int(np.count_nonzero(switches)),
    }


def _remainder_site_losses(
    held_blocks: np.ndarray, blocks, predictions: np.ndarray,
    labels: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    losses = np.empty((len(held_blocks), len(SITE_ACTIONS)), dtype=np.float64)
    for local, block in enumerate(held_blocks.tolist()):
        rows = blocks.epoch_indices[block][1:]
        for site, action in enumerate(SITE_ACTIONS):
            losses[local, site] = float(np.sum(
                weights[rows] * np.square(predictions[rows, action] - labels[rows]),
                dtype=np.float64,
            ))
    return losses


def _repeat_block_schedule(schedule: np.ndarray) -> np.ndarray:
    return np.repeat(schedule, 4).astype(np.int8, copy=False)


def run_within_block_prefix_ceiling(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_within_block_prefix_config(config)
    features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge = float(config["decoder"]["ridge"])
    subject_rows = []
    for held in range(1, 7):
        train = np.flatnonzero(epochs.subjects != held)
        predictions, weights = _predictions_and_weights(features, train, ridge)
        held_blocks = np.flatnonzero(blocks.subjects == held)
        prefix_action = _nested_static_action(held, features, epochs, blocks, ridge)
        remainder_losses = _remainder_site_losses(
            held_blocks, blocks, predictions, features.labels, weights)
        prefix_oracle_actions, remainder_actions = build_prefix_oracle_epoch_actions(
            remainder_losses, prefix_action)
        block_losses = _single_site_losses(
            held_blocks, blocks, predictions, features.labels, weights)
        block_oracle = np.asarray([
            SITE_ACTIONS[int(index)] for index in np.argmin(block_losses, axis=1)
        ], dtype=np.int8)
        controls = _control_schedules(blocks, held_blocks)
        control_metrics = {
            name: _schedule_metrics(schedule, held_blocks, blocks, predictions, features.labels, weights)
            for name, schedule in controls.items()
        }
        reference_name = min(control_metrics, key=lambda name: (control_metrics[name]["loss"], name))
        reference = control_metrics[reference_name]
        reference_epoch = epoch_schedule_metrics(
            _repeat_block_schedule(controls[reference_name]), held_blocks, blocks,
            predictions, features.labels, weights)
        block_oracle_metrics = epoch_schedule_metrics(
            _repeat_block_schedule(block_oracle), held_blocks, blocks,
            predictions, features.labels, weights)
        prefix_oracle = epoch_schedule_metrics(
            prefix_oracle_actions, held_blocks, blocks, predictions, features.labels, weights)
        static = epoch_schedule_metrics(
            np.full(len(held_blocks) * 4, prefix_action, dtype=np.int8), held_blocks, blocks,
            predictions, features.labels, weights)
        subject_rows.append({
            "held_subject": held,
            "blocks": len(held_blocks),
            "prefix_site": NODE_NAMES[SITE_ACTIONS.index(prefix_action)],
            "reference_arm": reference_name,
            "reference": reference_epoch,
            "nested_static_site": static,
            "block_site_oracle": block_oracle_metrics,
            "prefix_remainder_site_oracle": prefix_oracle,
            "relative_gain": (
                float(reference_epoch["loss"]) - float(prefix_oracle["loss"]))
                / float(reference_epoch["loss"]),
            "remainder_site_counts": {
                NODE_NAMES[index]: int(np.count_nonzero(remainder_actions == action))
                for index, action in enumerate(SITE_ACTIONS)
            },
            "schedule_sha256": {
                "reference": hashlib.sha256(
                    _repeat_block_schedule(controls[reference_name]).tobytes()).hexdigest(),
                "block_site_oracle": hashlib.sha256(
                    _repeat_block_schedule(block_oracle).tobytes()).hexdigest(),
                "prefix_remainder_site_oracle": hashlib.sha256(
                    prefix_oracle_actions.tobytes()).hexdigest(),
            },
        })

    reference_loss = float(np.mean([row["reference"]["loss"] for row in subject_rows]))
    prefix_loss = float(np.mean([
        row["prefix_remainder_site_oracle"]["loss"] for row in subject_rows]))
    block_loss = float(np.mean([row["block_site_oracle"]["loss"] for row in subject_rows]))
    relative_gain = (reference_loss - prefix_loss) / reference_loss
    wins = sum(
        row["prefix_remainder_site_oracle"]["loss"] < row["reference"]["loss"]
        for row in subject_rows
    )
    prior = config["prior_evidence"]["persistence"]
    tolerance = float(config["gate"]["require_prior_reproduction_tolerance"])
    reproduction = {
        "reference_loss_difference": reference_loss - float(prior["expected_reference_loss"]),
        "block_site_oracle_loss_difference": (
            block_loss - float(prior["expected_block_site_oracle_loss"])),
    }
    reproduction["passed"] = all(abs(value) <= tolerance for value in reproduction.values())
    exact_work = all(
        row["reference"]["high_rate_site_epochs"]
        == row["nested_static_site"]["high_rate_site_epochs"]
        == row["block_site_oracle"]["high_rate_site_epochs"]
        == row["prefix_remainder_site_oracle"]["high_rate_site_epochs"]
        == row["blocks"] * 4
        for row in subject_rows
    )
    checks = {
        "minimum_relative_gain": relative_gain >= float(config["gate"]["minimum_relative_gain"]),
        "minimum_subject_wins": wins >= int(config["gate"]["minimum_subject_wins"]),
        "exact_site_epoch_work": exact_work,
        "prior_reproduced": reproduction["passed"],
    }
    return {
        "schema": "autorole.daphnet-within-block-prefix-opportunity-result.v1",
        "decision": (
            "OPEN_PREFIX_CONDITIONED_RESPONSIBILITY_TEACHER"
            if all(checks.values())
            else "CLOSE_DAPHNET_RESPONSIBILITY_ALLOCATION"),
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "reference_loss": reference_loss,
                "nested_static_site_loss": float(np.mean([
                    row["nested_static_site"]["loss"] for row in subject_rows])),
                "block_site_oracle_loss": block_loss,
                "prefix_remainder_site_oracle_loss": prefix_loss,
                "prefix_remainder_relative_gain": relative_gain,
                "prefix_remainder_subject_wins": wins,
                "reference_remainder_loss": float(np.mean([
                    row["reference"]["remainder_loss"] for row in subject_rows])),
                "prefix_remainder_only_loss": float(np.mean([
                    row["prefix_remainder_site_oracle"]["remainder_loss"]
                    for row in subject_rows])),
            },
            "reproduction": reproduction,
            "checks": checks,
        },
        "scientific_boundary": {
            "current_remainder_labels_and_counterfactual_losses_used": True,
            "prefix_signal_used_by_oracle": False,
            "admission_eligible": False,
            "exact_high_rate_site_epochs_per_block": 4,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "reserved_subjects_opened": [],
            "network_q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "build_prefix_oracle_epoch_actions",
    "epoch_schedule_metrics",
    "run_within_block_prefix_ceiling",
    "validate_within_block_prefix_config",
]
