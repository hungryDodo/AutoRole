"""Exact-budget paid-probe event controller for the Daphnet FOG task."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs, NODE_NAMES
from autorole.train.daphnet_causal_controller import block_freeze_indices
from autorole.train.daphnet_temporal_allocation import (
    ACTION_COSTS,
    ACTION_COUNT,
    DecisionBlocks,
    ModeFeatures,
    _action_features,
    _control_schedules,
    _schedule_metrics,
    build_blocks,
    extract_features,
    fit_masked_decoder,
)


@dataclass(frozen=True)
class ProbeArtifact:
    subject: int
    held_blocks: np.ndarray
    predictions: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class ProbeRecipe:
    train_loss: float
    site: int
    threshold: float
    burst_blocks: int


def validate_active_probe_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-paid-probe-event-controller.v1":
        raise ValueError("Daphnet active-probe schema mismatch")
    data = config.get("data")
    trigger = config.get("trigger")
    controller = config.get("controller")
    gate = config.get("gate")
    if not all(isinstance(section, Mapping) for section in (data, trigger, controller, gate)):
        raise ValueError("Daphnet active-probe sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet active-probe subject roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet active-probe reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet active-probe timing changed")
    expected_trigger = {
        "statistic": "previous_paid_vertical_freeze_index",
        "locomotion_band_hz": [0.5, 3.0],
        "freeze_band_hz": [3.0, 8.0],
        "threshold_quantiles": [0.50, 0.60, 0.70, 0.80, 0.90, 0.95],
        "probe_site_candidates": ["ankle", "thigh", "trunk"],
        "select_site_and_threshold_on_nested_outer_train_only": True,
    }
    if dict(trigger) != expected_trigger:
        raise ValueError("Daphnet active-probe trigger recipe changed")
    expected_controller = {
        "normal_action": "one_selected_site_high_rate_probe",
        "burst_action": "all_three_sites_high_rate",
        "repayment_action": "sentinel_only",
        "persistent_burst_blocks": 2,
        "matched_direct_burst_blocks": 1,
        "repayment_blocks_per_burst": 2,
        "require_complete_burst_and_repayment_before_segment_end": True,
        "reset_trigger_and_resource_state_at_source_segment": True,
        "exact_high_rate_node_blocks_per_segment": True,
    }
    if dict(controller) != expected_controller:
        raise ValueError("Daphnet active-probe controller recipe changed")
    if gate.get("minimum_subject_wins") != 5:
        raise ValueError("Daphnet active-probe win gate changed")
    if float(config.get("decoder", {}).get("ridge", 0.0)) <= 0.0:
        raise ValueError("Daphnet active-probe decoder ridge must be positive")
    return config


def _all_predictions(model: Any, features: ModeFeatures) -> np.ndarray:
    rows = np.arange(len(features.labels), dtype=np.int64)
    return np.stack([
        np.clip(model.predict(_action_features(features, rows, action)), 0.0, 1.0)
        for action in range(ACTION_COUNT)
    ], axis=1)


def _artifact(
    subject: int,
    decoder_subjects: tuple[int, ...],
    features: ModeFeatures,
    epochs: DaphnetEpochs,
    blocks: DecisionBlocks,
    ridge: float,
) -> ProbeArtifact:
    train_rows = np.flatnonzero(np.isin(epochs.subjects, decoder_subjects))
    model, positive, negative = fit_masked_decoder(features, train_rows, ridge)
    predictions = _all_predictions(model, features)
    weights = np.where(features.labels > 0.5, positive, negative)
    return ProbeArtifact(
        subject=subject,
        held_blocks=np.flatnonzero(blocks.subjects == subject),
        predictions=predictions,
        weights=weights,
    )


def probe_burst_schedule(
    held_blocks: np.ndarray,
    blocks: DecisionBlocks,
    freeze_indices: np.ndarray,
    *,
    probe_site: int,
    threshold: float,
    burst_blocks: int,
) -> np.ndarray:
    """Use only a previous paid FI, then repay every burst to exact segment work."""
    if probe_site not in (0, 1, 2) or burst_blocks not in (1, 2):
        raise ValueError("Daphnet active-probe schedule parameters are invalid")
    if freeze_indices.shape != (len(blocks.epoch_indices), 3) or not np.isfinite(threshold):
        raise ValueError("Daphnet active-probe evidence is invalid")
    probe_action = 1 << probe_site
    actions = np.full(len(held_blocks), probe_action, dtype=np.int8)
    held_segments = blocks.segment_ids[held_blocks]
    for segment in np.unique(held_segments).tolist():
        local = np.flatnonzero(held_segments == segment)
        active_remaining = 0
        repayment_remaining = 0
        for offset, position in enumerate(local.tolist()):
            remaining = len(local) - offset
            if active_remaining:
                actions[position] = 7
                active_remaining -= 1
                repayment_remaining += 2
            elif repayment_remaining:
                actions[position] = 0
                repayment_remaining -= 1
            else:
                score = -np.inf
                if offset:
                    previous_position = int(local[offset - 1])
                    previous_action = int(actions[previous_position])
                    if (previous_action >> probe_site) & 1:
                        previous_block = int(held_blocks[previous_position])
                        score = float(freeze_indices[previous_block, probe_site])
                if score >= threshold and remaining >= 3 * burst_blocks:
                    active_remaining = burst_blocks
                    actions[position] = 7
                    active_remaining -= 1
                    repayment_remaining += 2
            if int(actions[position]) not in (0, probe_action, 7):
                raise RuntimeError("Daphnet active-probe emitted an illegal action")
        if active_remaining or repayment_remaining:
            raise RuntimeError("Daphnet active-probe cycle crossed a source boundary")
        if int(np.sum(ACTION_COSTS[actions[local]], dtype=np.int64)) != len(local):
            raise RuntimeError("Daphnet active-probe work is not exact within a source segment")
    return actions


def _metrics(
    artifact: ProbeArtifact,
    schedule: np.ndarray,
    blocks: DecisionBlocks,
    features: ModeFeatures,
) -> dict[str, float | int]:
    return _schedule_metrics(
        schedule,
        artifact.held_blocks,
        blocks,
        artifact.predictions,
        features.labels,
        artifact.weights,
    )


def _thresholds(
    artifacts: list[ProbeArtifact],
    blocks: DecisionBlocks,
    freeze_indices: np.ndarray,
    site: int,
    quantiles: tuple[float, ...],
) -> tuple[float, ...]:
    values = []
    for artifact in artifacts:
        eligible = artifact.held_blocks[blocks.block_in_segment[artifact.held_blocks] > 0] - 1
        values.append(freeze_indices[eligible, site])
    merged = np.concatenate(values)
    if not len(merged) or not np.all(np.isfinite(merged)):
        raise ValueError("Daphnet active-probe has no train-only threshold evidence")
    return tuple(sorted(set(float(np.quantile(merged, value)) for value in quantiles)))


def _select_recipe(
    artifacts: list[ProbeArtifact],
    blocks: DecisionBlocks,
    features: ModeFeatures,
    freeze_indices: np.ndarray,
    *,
    burst_blocks: int,
    quantiles: tuple[float, ...],
) -> ProbeRecipe:
    rows: list[ProbeRecipe] = []
    for site in range(3):
        for threshold in _thresholds(artifacts, blocks, freeze_indices, site, quantiles):
            losses = []
            for artifact in artifacts:
                schedule = probe_burst_schedule(
                    artifact.held_blocks,
                    blocks,
                    freeze_indices,
                    probe_site=site,
                    threshold=threshold,
                    burst_blocks=burst_blocks,
                )
                losses.append(float(_metrics(artifact, schedule, blocks, features)["loss"]))
            rows.append(ProbeRecipe(float(np.mean(losses)), site, threshold, burst_blocks))
    return min(rows, key=lambda row: (row.train_loss, row.site, row.threshold))


def _select_fixed(
    artifacts: list[ProbeArtifact], blocks: DecisionBlocks, features: ModeFeatures,
) -> tuple[str, float]:
    totals: dict[str, list[float]] = {}
    for artifact in artifacts:
        for name, schedule in _control_schedules(blocks, artifact.held_blocks).items():
            totals.setdefault(name, []).append(float(_metrics(artifact, schedule, blocks, features)["loss"]))
    candidates = [(float(np.mean(losses)), name) for name, losses in totals.items()]
    best = min(candidates, key=lambda row: (row[0], row[1]))
    return best[1], best[0]


def _schedule_record(schedule: np.ndarray) -> dict[str, Any]:
    values, counts = np.unique(schedule, return_counts=True)
    return {
        "action_counts": {str(int(value)): int(count) for value, count in zip(values, counts, strict=True)},
        "sha256": hashlib.sha256(schedule.tobytes()).hexdigest(),
    }


def run_active_probe_controller(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_active_probe_config(config)
    features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    freeze_indices = block_freeze_indices(data, epochs, blocks)
    ridge = float(config["decoder"]["ridge"])
    quantiles = tuple(float(value) for value in config["trigger"]["threshold_quantiles"])
    subject_rows = []
    for held in range(1, 7):
        outer_subjects = tuple(subject for subject in range(1, 7) if subject != held)
        train_artifacts = [
            _artifact(
                subject,
                tuple(candidate for candidate in outer_subjects if candidate != subject),
                features,
                epochs,
                blocks,
                ridge,
            )
            for subject in outer_subjects
        ]
        persistent_recipe = _select_recipe(
            train_artifacts,
            blocks,
            features,
            freeze_indices,
            burst_blocks=2,
            quantiles=quantiles,
        )
        direct_recipe = _select_recipe(
            train_artifacts,
            blocks,
            features,
            freeze_indices,
            burst_blocks=1,
            quantiles=quantiles,
        )
        fixed_name, fixed_train_loss = _select_fixed(train_artifacts, blocks, features)
        reference_name = "matched_direct" if direct_recipe.train_loss < fixed_train_loss else fixed_name
        held_artifact = _artifact(held, outer_subjects, features, epochs, blocks, ridge)
        persistent_schedule = probe_burst_schedule(
            held_artifact.held_blocks,
            blocks,
            freeze_indices,
            probe_site=persistent_recipe.site,
            threshold=persistent_recipe.threshold,
            burst_blocks=2,
        )
        direct_schedule = probe_burst_schedule(
            held_artifact.held_blocks,
            blocks,
            freeze_indices,
            probe_site=direct_recipe.site,
            threshold=direct_recipe.threshold,
            burst_blocks=1,
        )
        fixed_schedule = _control_schedules(blocks, held_artifact.held_blocks)[fixed_name]
        persistent = _metrics(held_artifact, persistent_schedule, blocks, features)
        direct = _metrics(held_artifact, direct_schedule, blocks, features)
        fixed = _metrics(held_artifact, fixed_schedule, blocks, features)
        reference = direct if reference_name == "matched_direct" else fixed
        subject_rows.append({
            "held_subject": held,
            "blocks": len(held_artifact.held_blocks),
            "persistent_recipe": {
                "probe_site": NODE_NAMES[persistent_recipe.site],
                "threshold": persistent_recipe.threshold,
                "train_loss": persistent_recipe.train_loss,
            },
            "direct_recipe": {
                "probe_site": NODE_NAMES[direct_recipe.site],
                "threshold": direct_recipe.threshold,
                "train_loss": direct_recipe.train_loss,
            },
            "selected_fixed_arm": fixed_name,
            "selected_fixed_train_loss": fixed_train_loss,
            "reference_arm": reference_name,
            "persistent": persistent,
            "matched_direct": direct,
            "selected_fixed": fixed,
            "reference": reference,
            "persistent_gain": (float(reference["loss"]) - float(persistent["loss"])) / float(reference["loss"]),
            "persistent_gain_over_direct": (float(direct["loss"]) - float(persistent["loss"])) / float(direct["loss"]),
            "persistent_trace": _schedule_record(persistent_schedule),
            "direct_trace": _schedule_record(direct_schedule),
            "fixed_trace": _schedule_record(fixed_schedule),
        })

    def mean(arm: str, metric: str) -> float:
        return float(np.mean([row[arm][metric] for row in subject_rows]))

    reference_loss = mean("reference", "loss")
    persistent_loss = mean("persistent", "loss")
    direct_loss = mean("matched_direct", "loss")
    fixed_loss = mean("selected_fixed", "loss")
    gain = (reference_loss - persistent_loss) / reference_loss
    state_gain = (direct_loss - persistent_loss) / direct_loss
    direct_gain = (fixed_loss - direct_loss) / fixed_loss
    wins = sum(row["persistent"]["loss"] < row["reference"]["loss"] for row in subject_rows)
    direct_wins = sum(row["matched_direct"]["loss"] < row["selected_fixed"]["loss"] for row in subject_rows)
    gate = config["gate"]
    persistent_checks = {
        "relative_gain": gain >= float(gate["minimum_relative_gain"]),
        "subject_wins": wins >= int(gate["minimum_subject_wins"]),
        "persistent_gain_over_direct": state_gain >= float(gate["minimum_persistent_gain_over_direct"]),
        "balanced_error_noninferior": mean("persistent", "balanced_error") <= mean("reference", "balanced_error") + 1e-12,
        "onset_delay_noninferior": mean("persistent", "mean_onset_delay_epochs") <= mean("reference", "mean_onset_delay_epochs") + 1e-12,
        "exact_reference_work_each_subject": all(
            row["persistent"]["high_rate_node_blocks"] == row["reference"]["high_rate_node_blocks"] == row["blocks"]
            for row in subject_rows
        ),
        "switches_not_above_direct": all(
            row["persistent"]["switches"] <= row["matched_direct"]["switches"]
            for row in subject_rows
        ),
    }
    direct_checks = {
        "relative_gain": direct_gain >= float(gate["minimum_relative_gain"]),
        "subject_wins": direct_wins >= int(gate["minimum_subject_wins"]),
        "balanced_error_noninferior": mean("matched_direct", "balanced_error") <= mean("selected_fixed", "balanced_error") + 1e-12,
        "onset_delay_noninferior": mean("matched_direct", "mean_onset_delay_epochs") <= mean("selected_fixed", "mean_onset_delay_epochs") + 1e-12,
        "exact_reference_work_each_subject": all(
            row["matched_direct"]["high_rate_node_blocks"] == row["selected_fixed"]["high_rate_node_blocks"] == row["blocks"]
            for row in subject_rows
        ),
    }
    if all(persistent_checks.values()):
        decision = "OPEN_DAPHNET_PERSISTENT_ACTIVE_PROBE_CONTROLLER"
    elif all(direct_checks.values()):
        decision = "NARROW_DAPHNET_DIRECT_ACTIVE_PROBE_CONTROLLER"
    else:
        decision = "PIVOT_HELD_FAULT_ALLOCATION_CEILING"
    return {
        "schema": "autorole.daphnet-paid-probe-event-controller-result.v1",
        "decision": decision,
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "reference_loss": reference_loss,
                "persistent_loss": persistent_loss,
                "matched_direct_loss": direct_loss,
                "selected_fixed_loss": fixed_loss,
                "persistent_relative_gain": gain,
                "persistent_gain_over_direct": state_gain,
                "direct_relative_gain_over_fixed": direct_gain,
                "subject_wins": wins,
                "direct_subject_wins": direct_wins,
                "reference_balanced_error": mean("reference", "balanced_error"),
                "persistent_balanced_error": mean("persistent", "balanced_error"),
                "reference_onset_delay_epochs": mean("reference", "mean_onset_delay_epochs"),
                "persistent_onset_delay_epochs": mean("persistent", "mean_onset_delay_epochs"),
                "reference_work": mean("reference", "high_rate_node_blocks"),
                "persistent_work": mean("persistent", "high_rate_node_blocks"),
                "oracle_gap_recovery": gain / 0.2511570783834477,
            },
            "checks": {"persistent": persistent_checks, "matched_direct": direct_checks},
        },
        "scientific_boundary": {
            "action_is_previous_paid_probe_causal": True,
            "current_values_labels_future_hidden_outcomes_used": False,
            "nested_outer_train_site_and_threshold_selection": True,
            "exact_per_segment_high_rate_work": True,
            "centralized_prior_probe_state": True,
            "telemetry_accounted": False,
            "network_admission_eligible": False,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "reserved_subjects_opened": [],
            "q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "ProbeArtifact",
    "ProbeRecipe",
    "probe_burst_schedule",
    "run_active_probe_controller",
    "validate_active_probe_config",
]
