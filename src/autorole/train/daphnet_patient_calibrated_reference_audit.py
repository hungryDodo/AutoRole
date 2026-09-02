"""Stronger patient-calibrated Daphnet whole-reference audit."""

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
from autorole.train.daphnet_prefix_conditioned_teacher import _epoch_actions
from autorole.train.daphnet_responsibility_persistence import (
    SITE_ACTIONS,
    _predictions_and_weights,
)
from autorole.train.daphnet_temporal_allocation import (
    NODE_NAMES,
    _control_schedules,
    build_blocks,
    extract_features,
)
from autorole.train.daphnet_within_block_prefix import (
    _remainder_site_losses,
    build_prefix_oracle_epoch_actions,
    epoch_schedule_metrics,
)


def validate_patient_reference_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-patient-calibrated-reference-audit.v1":
        raise ValueError("Daphnet patient-reference schema mismatch")
    data = config.get("data")
    reference = config.get("reference_family")
    oracle = config.get("opportunity_oracle")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (data, reference, oracle, gate)):
        raise ValueError("Daphnet patient-reference sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet patient-reference opened roster changed")
    if tuple(data.get("evaluation_subjects", ())) != EVALUATION_SUBJECTS:
        raise ValueError("Daphnet patient-reference evaluation roster changed")
    if data.get("excluded_subjects") != {4: "no_later_recording"}:
        raise ValueError("Daphnet patient-reference exclusion changed")
    if tuple(data.get("expected_event_bearing_evaluation_subjects", ())) != EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-reference event roster changed")
    if tuple(data.get("expected_no_event_evaluation_subjects", ())) != NO_EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-reference no-event roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet patient-reference reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet patient-reference timing changed")
    expected_reference = {
        "select_on": "earliest_subject_recording_only",
        "complete_controls": "fixed_round_robin_periodic",
        "prefix_site": "calibration_best_complete_fixed_site",
        "fixed_remainder_controls": "every_one_of_three_sites_for_last_three_epochs",
        "primary": "calibration_best_whole_arm_across_complete_and_fixed_remainder",
        "no_cross_recording_state": True,
    }
    if dict(reference) != expected_reference:
        raise ValueError("Daphnet patient-reference family changed")
    expected_oracle = {
        "paid_prefix_epochs": 1,
        "assigned_remainder_epochs": 3,
        "current_evaluation_remainder_labels_and_counterfactual_losses": True,
        "exact_high_rate_site_epochs_per_block": 4,
    }
    if dict(oracle) != expected_oracle:
        raise ValueError("Daphnet patient-reference oracle changed")
    if (
        float(gate.get("minimum_relative_gain", 0.0)) != 0.10
        or gate.get("minimum_subject_wins") != 4
        or gate.get("minimum_event_subject_wins") != 3
    ):
        raise ValueError("Daphnet patient-reference gate changed")
    return config


def fixed_remainder_epoch_actions(
    prefix_action: int, remainder_action: int, block_count: int,
) -> np.ndarray:
    if prefix_action not in SITE_ACTIONS or remainder_action not in SITE_ACTIONS or block_count <= 0:
        raise ValueError("Daphnet fixed-remainder action request is invalid")
    return _epoch_actions(
        prefix_action, np.full(block_count, remainder_action, dtype=np.int8))


def _whole_arm_rows(
    held_blocks: np.ndarray, blocks, predictions: np.ndarray,
    labels: np.ndarray, weights: np.ndarray, prefix_action: int,
) -> tuple[dict[str, dict[str, float | int]], dict[str, np.ndarray]]:
    metrics: dict[str, dict[str, float | int]] = {}
    schedules: dict[str, np.ndarray] = {}
    for name, schedule in _control_schedules(blocks, held_blocks).items():
        epoch_actions = np.repeat(schedule, 4)
        schedules[f"complete::{name}"] = epoch_actions
        metrics[f"complete::{name}"] = epoch_schedule_metrics(
            epoch_actions, held_blocks, blocks, predictions, labels, weights)
    for index, action in enumerate(SITE_ACTIONS):
        name = f"fixed_remainder::{NODE_NAMES[index]}"
        epoch_actions = fixed_remainder_epoch_actions(prefix_action, action, len(held_blocks))
        schedules[name] = epoch_actions
        metrics[name] = epoch_schedule_metrics(
            epoch_actions, held_blocks, blocks, predictions, labels, weights)
    return metrics, schedules


def run_patient_calibrated_reference_audit(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_patient_reference_config(config)
    mode_features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge = float(config["decoder"]["ridge"])
    subject_rows = []
    for held in EVALUATION_SUBJECTS:
        outer = tuple(subject for subject in range(1, 7) if subject != held)
        train = np.flatnonzero(np.isin(epochs.subjects, outer))
        predictions, weights = _predictions_and_weights(mode_features, train, ridge)
        calibration_recording, evaluation_recordings, calibration_blocks, evaluation_blocks = recording_split(
            held, epochs, blocks)

        calibration_complete = _control_schedules(blocks, calibration_blocks)
        fixed_names = [f"fixed_{name}" for name in NODE_NAMES]
        prefix_name = min(
            fixed_names,
            key=lambda name: (
                epoch_schedule_metrics(
                    np.repeat(calibration_complete[name], 4), calibration_blocks, blocks,
                    predictions, mode_features.labels, weights,
                )["loss"],
                name,
            ),
        )
        prefix_action = SITE_ACTIONS[fixed_names.index(prefix_name)]
        calibration_rows, _ = _whole_arm_rows(
            calibration_blocks, blocks, predictions, mode_features.labels, weights, prefix_action)
        reference_name = min(
            calibration_rows, key=lambda name: (calibration_rows[name]["loss"], name))
        evaluation_rows, evaluation_schedules = _whole_arm_rows(
            evaluation_blocks, blocks, predictions, mode_features.labels, weights, prefix_action)
        reference = evaluation_rows[reference_name]

        complete_name = min(
            (name for name in calibration_rows if name.startswith("complete::")),
            key=lambda name: (calibration_rows[name]["loss"], name),
        )
        old_complete_reference = evaluation_rows[complete_name]
        remainder_losses = _remainder_site_losses(
            evaluation_blocks, blocks, predictions, mode_features.labels, weights)
        oracle_epoch, oracle_actions = build_prefix_oracle_epoch_actions(
            remainder_losses, prefix_action)
        oracle = epoch_schedule_metrics(
            oracle_epoch, evaluation_blocks, blocks,
            predictions, mode_features.labels, weights)
        evaluation_epoch_rows = blocks.epoch_indices[evaluation_blocks].reshape(-1)
        event_epochs = int(np.count_nonzero(mode_features.labels[evaluation_epoch_rows] > 0.5))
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
            "old_complete_reference_arm": complete_name,
            "old_complete_reference": old_complete_reference,
            "strong_reference": reference,
            "prefix_remainder_site_oracle": oracle,
            "relative_gain": (
                float(reference["loss"]) - float(oracle["loss"])) / float(reference["loss"]),
            "remainder_site_counts": {
                NODE_NAMES[index]: int(np.count_nonzero(oracle_actions == action))
                for index, action in enumerate(SITE_ACTIONS)
            },
            "schedule_sha256": {
                "reference": hashlib.sha256(
                    evaluation_schedules[reference_name].tobytes()).hexdigest(),
                "oracle": hashlib.sha256(oracle_epoch.tobytes()).hexdigest(),
            },
        })

    reference_loss = float(np.mean([row["strong_reference"]["loss"] for row in subject_rows]))
    old_reference_loss = float(np.mean([
        row["old_complete_reference"]["loss"] for row in subject_rows]))
    oracle_loss = float(np.mean([
        row["prefix_remainder_site_oracle"]["loss"] for row in subject_rows]))
    gain = (reference_loss - oracle_loss) / reference_loss
    wins = sum(
        row["prefix_remainder_site_oracle"]["loss"] < row["strong_reference"]["loss"]
        for row in subject_rows)
    event_wins = sum(
        row["prefix_remainder_site_oracle"]["loss"] < row["strong_reference"]["loss"]
        for row in subject_rows if row["event_bearing_evaluation"])
    no_event_noninferiority = all(
        row["prefix_remainder_site_oracle"]["loss"] <= row["strong_reference"]["loss"]
        for row in subject_rows if not row["event_bearing_evaluation"])
    exact_work = all(
        row["strong_reference"]["high_rate_site_epochs"]
        == row["prefix_remainder_site_oracle"]["high_rate_site_epochs"]
        == row["evaluation_blocks"] * 4 for row in subject_rows)
    disjoint = all(
        row["calibration_recording"] not in row["evaluation_recordings"]
        for row in subject_rows)
    checks = {
        "minimum_relative_gain": gain >= float(config["gate"]["minimum_relative_gain"]),
        "minimum_subject_wins": wins >= int(config["gate"]["minimum_subject_wins"]),
        "minimum_event_subject_wins": event_wins >= int(config["gate"]["minimum_event_subject_wins"]),
        "no_event_noninferiority": no_event_noninferiority,
        "exact_site_epoch_work": exact_work,
        "disjoint_recordings": disjoint,
    }
    return {
        "schema": "autorole.daphnet-patient-calibrated-reference-audit-result.v1",
        "decision": (
            "OPEN_PATIENT_CALIBRATED_RESPONSIBILITY_ADAPTER"
            if all(checks.values()) else "CLOSE_DAPHNET_PATIENT_CALIBRATED_ROUTE"),
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "old_complete_reference_loss": old_reference_loss,
                "strong_reference_loss": reference_loss,
                "prefix_remainder_site_oracle_loss": oracle_loss,
                "relative_gain": gain,
                "subject_wins": wins,
                "event_subject_wins": event_wins,
                "event_subject_count": len(EVENT_SUBJECTS),
                "no_event_subject_count": len(NO_EVENT_SUBJECTS),
                "reference_strengthening": (
                    old_reference_loss - reference_loss) / old_reference_loss,
            },
            "checks": checks,
        },
        "scientific_boundary": {
            "calibration_labels_and_counterfactual_losses_used": True,
            "evaluation_labels_and_losses_used_by_oracle": True,
            "admission_eligible": False,
            "recording_disjoint": True,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "evaluated_subjects": list(EVALUATION_SUBJECTS),
            "excluded_subjects": {"4": "no_later_recording"},
            "reserved_subjects_opened": [],
            "network_q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "fixed_remainder_epoch_actions",
    "run_patient_calibrated_reference_audit",
    "validate_patient_reference_config",
]
