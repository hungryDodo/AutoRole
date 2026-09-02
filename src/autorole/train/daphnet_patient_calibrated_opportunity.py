"""Disjoint-recording patient-calibrated Daphnet opportunity ceiling."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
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


EVALUATION_SUBJECTS = (1, 2, 3, 5, 6)
EVENT_SUBJECTS = (1, 2, 3, 5)
NO_EVENT_SUBJECTS = (6,)


def validate_patient_calibration_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-patient-calibrated-opportunity.v1":
        raise ValueError("Daphnet patient-calibration schema mismatch")
    data = config.get("data")
    protocol = config.get("calibration_protocol")
    oracle = config.get("opportunity_oracle")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (data, protocol, oracle, gate)):
        raise ValueError("Daphnet patient-calibration sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet patient-calibration opened roster changed")
    if tuple(data.get("evaluation_subjects", ())) != EVALUATION_SUBJECTS:
        raise ValueError("Daphnet patient-calibration evaluation roster changed")
    if data.get("excluded_subjects") != {4: "no_later_recording"}:
        raise ValueError("Daphnet patient-calibration exclusion changed")
    if tuple(data.get("expected_event_bearing_evaluation_subjects", ())) != EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-calibration event roster changed")
    if tuple(data.get("expected_no_event_evaluation_subjects", ())) != NO_EVENT_SUBJECTS:
        raise ValueError("Daphnet patient-calibration no-event roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet patient-calibration reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet patient-calibration timing changed")
    expected_protocol = {
        "calibration_recording": "earliest_subject_recording",
        "evaluation_recordings": "all_strictly_later_subject_recordings",
        "prefix_site": "calibration_best_static_site",
        "primary_reference": "calibration_best_complete_fixed_round_robin_periodic",
        "no_cross_recording_state": True,
    }
    if dict(protocol) != expected_protocol:
        raise ValueError("Daphnet patient-calibration protocol changed")
    expected_oracle = {
        "paid_prefix_epochs": 1,
        "assigned_remainder_epochs": 3,
        "current_evaluation_remainder_labels_and_counterfactual_losses": True,
        "exact_high_rate_site_epochs_per_block": 4,
    }
    if dict(oracle) != expected_oracle:
        raise ValueError("Daphnet patient-calibration oracle changed")
    if (
        float(gate.get("minimum_relative_gain", 0.0)) != 0.10
        or gate.get("minimum_subject_wins") != 4
        or gate.get("minimum_event_subject_wins") != 3
    ):
        raise ValueError("Daphnet patient-calibration gate changed")
    return config


def recording_split(
    subject: int, epochs: DaphnetEpochs, blocks,
) -> tuple[int, tuple[int, ...], np.ndarray, np.ndarray]:
    subject_blocks = np.flatnonzero(blocks.subjects == subject)
    recordings = epochs.recording_ids[blocks.epoch_indices[subject_blocks, 0]]
    unique = tuple(dict.fromkeys(int(value) for value in recordings.tolist()))
    if len(unique) < 2:
        raise ValueError(f"Daphnet subject {subject} has no later recording")
    calibration = min(unique)
    evaluation = tuple(value for value in unique if value > calibration)
    if not evaluation:
        raise ValueError(f"Daphnet subject {subject} has no strictly later recording")
    calibration_blocks = subject_blocks[recordings == calibration]
    evaluation_blocks = subject_blocks[np.isin(recordings, evaluation)]
    if len(np.intersect1d(calibration_blocks, evaluation_blocks)) or not len(evaluation_blocks):
        raise RuntimeError("Daphnet patient-calibration recording split overlaps")
    return calibration, evaluation, calibration_blocks, evaluation_blocks


def _metrics_by_control(
    held_blocks: np.ndarray, blocks, predictions: np.ndarray,
    labels: np.ndarray, weights: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float | int]]]:
    schedules = _control_schedules(blocks, held_blocks)
    metrics = {
        name: epoch_schedule_metrics(
            np.repeat(schedule, 4), held_blocks, blocks, predictions, labels, weights)
        for name, schedule in schedules.items()
    }
    return schedules, metrics


def run_patient_calibrated_opportunity(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_patient_calibration_config(config)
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
        calibration_schedules, calibration_metrics = _metrics_by_control(
            calibration_blocks, blocks, predictions, mode_features.labels, weights)
        reference_name = min(
            calibration_metrics,
            key=lambda name: (calibration_metrics[name]["loss"], name))
        static_names = [f"fixed_{name}" for name in NODE_NAMES]
        static_name = min(
            static_names, key=lambda name: (calibration_metrics[name]["loss"], name))
        prefix_action = SITE_ACTIONS[static_names.index(static_name)]
        evaluation_schedules, evaluation_metrics = _metrics_by_control(
            evaluation_blocks, blocks, predictions, mode_features.labels, weights)
        reference = evaluation_metrics[reference_name]
        static = evaluation_metrics[static_name]
        remainder_losses = _remainder_site_losses(
            evaluation_blocks, blocks, predictions, mode_features.labels, weights)
        oracle_epoch, remainder_actions = build_prefix_oracle_epoch_actions(
            remainder_losses, prefix_action)
        oracle = epoch_schedule_metrics(
            oracle_epoch, evaluation_blocks, blocks,
            predictions, mode_features.labels, weights)
        evaluation_epoch_rows = blocks.epoch_indices[evaluation_blocks].reshape(-1)
        event_epochs = int(np.count_nonzero(mode_features.labels[evaluation_epoch_rows] > 0.5))
        event_bearing = event_epochs > 0
        expected_event = held in EVENT_SUBJECTS
        if event_bearing != expected_event:
            raise ValueError(f"Daphnet subject {held} evaluation event roster changed")
        subject_rows.append({
            "held_subject": held,
            "calibration_recording": calibration_recording,
            "evaluation_recordings": list(evaluation_recordings),
            "calibration_blocks": len(calibration_blocks),
            "evaluation_blocks": len(evaluation_blocks),
            "evaluation_event_epochs": event_epochs,
            "event_bearing_evaluation": event_bearing,
            "calibrated_prefix_site": NODE_NAMES[SITE_ACTIONS.index(prefix_action)],
            "calibrated_reference_arm": reference_name,
            "calibration_reference_loss": calibration_metrics[reference_name]["loss"],
            "calibration_static_loss": calibration_metrics[static_name]["loss"],
            "reference": reference,
            "calibrated_static": static,
            "prefix_remainder_site_oracle": oracle,
            "relative_gain": (
                float(reference["loss"]) - float(oracle["loss"])) / float(reference["loss"]),
            "remainder_site_counts": {
                NODE_NAMES[index]: int(np.count_nonzero(remainder_actions == action))
                for index, action in enumerate(SITE_ACTIONS)
            },
            "schedule_sha256": {
                "reference": hashlib.sha256(
                    np.repeat(evaluation_schedules[reference_name], 4).tobytes()).hexdigest(),
                "oracle": hashlib.sha256(oracle_epoch.tobytes()).hexdigest(),
            },
        })

    reference_loss = float(np.mean([row["reference"]["loss"] for row in subject_rows]))
    oracle_loss = float(np.mean([
        row["prefix_remainder_site_oracle"]["loss"] for row in subject_rows]))
    gain = (reference_loss - oracle_loss) / reference_loss
    wins = sum(
        row["prefix_remainder_site_oracle"]["loss"] < row["reference"]["loss"]
        for row in subject_rows)
    event_wins = sum(
        row["prefix_remainder_site_oracle"]["loss"] < row["reference"]["loss"]
        for row in subject_rows if row["event_bearing_evaluation"])
    no_event_rows = [row for row in subject_rows if not row["event_bearing_evaluation"]]
    no_event_noninferiority = all(
        row["prefix_remainder_site_oracle"]["loss"] <= row["reference"]["loss"]
        for row in no_event_rows)
    exact_work = all(
        row["reference"]["high_rate_site_epochs"]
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
        "schema": "autorole.daphnet-patient-calibrated-opportunity-result.v1",
        "decision": (
            "OPEN_PATIENT_CALIBRATED_RESPONSIBILITY_ADAPTER"
            if all(checks.values()) else "CLOSE_DAPHNET_PRIMARY_ROUTE"),
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "reference_loss": reference_loss,
                "calibrated_static_loss": float(np.mean([
                    row["calibrated_static"]["loss"] for row in subject_rows])),
                "prefix_remainder_site_oracle_loss": oracle_loss,
                "relative_gain": gain,
                "subject_wins": wins,
                "event_subject_wins": event_wins,
                "event_subject_count": len(EVENT_SUBJECTS),
                "no_event_subject_count": len(NO_EVENT_SUBJECTS),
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
    "recording_split",
    "run_patient_calibrated_opportunity",
    "validate_patient_calibration_config",
]
