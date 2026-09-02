"""Action-family opportunity decomposition for the Daphnet event task."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.daphnet import DaphnetData, DaphnetEpochs
from autorole.train.daphnet_temporal_allocation import (
    ACTION_COSTS,
    ACTION_COUNT,
    _action_features,
    _control_schedules,
    _schedule_metrics,
    build_blocks,
    extract_features,
    fit_masked_decoder,
)


EXPECTED_FAMILIES = {
    "single_site_only": [1, 2, 4],
    "thigh_burst": [0, 2, 7],
    "thigh_pair_burst": [0, 2, 6, 7],
    "full_subset": list(range(8)),
}


def validate_action_family_config(value: Mapping[str, Any]) -> dict[str, Any]:
    config = dict(value)
    if config.get("schema") != "autorole.daphnet-action-family-opportunity.v1":
        raise ValueError("Daphnet action-family schema mismatch")
    data = config.get("data")
    gate = config.get("gate")
    families = config.get("action_families")
    if not all(isinstance(section, Mapping) for section in (data, gate, families)):
        raise ValueError("Daphnet action-family sections are incomplete")
    if tuple(data.get("opened_subjects", ())) != (1, 2, 3, 4, 5, 6):
        raise ValueError("Daphnet action-family subject roster changed")
    if tuple(data.get("reserved_subjects", ())) != (7, 8, 9, 10):
        raise ValueError("Daphnet action-family reserved roster changed")
    if (data.get("epoch_samples"), data.get("active_samples"), data.get("block_epochs")) != (64, 16, 4):
        raise ValueError("Daphnet action-family timing changed")
    if dict(families) != EXPECTED_FAMILIES:
        raise ValueError("Daphnet action families changed")
    if gate.get("primary_family") != "single_site_only" or gate.get("minimum_subject_wins") != 5:
        raise ValueError("Daphnet action-family gate changed")
    if float(config.get("decoder", {}).get("ridge", 0.0)) <= 0.0:
        raise ValueError("Daphnet action-family decoder ridge must be positive")
    return config


def restricted_exact_budget_oracle(
    block_losses: np.ndarray,
    segments: np.ndarray,
    allowed_actions: tuple[int, ...],
) -> np.ndarray:
    if block_losses.ndim != 2 or block_losses.shape[1] != ACTION_COUNT:
        raise ValueError("Daphnet action-family block losses are invalid")
    if segments.shape != (len(block_losses),) or not allowed_actions:
        raise ValueError("Daphnet action-family segments or actions are invalid")
    if any(action < 0 or action >= ACTION_COUNT for action in allowed_actions):
        raise ValueError("Daphnet action-family contains an illegal action")
    chosen = np.empty(len(block_losses), dtype=np.int8)
    for segment in np.unique(segments).tolist():
        local = np.flatnonzero(segments == segment)
        count = len(local)
        dp = np.full((count + 1, count + 1), np.inf, dtype=np.float64)
        previous_budget = np.full((count + 1, count + 1), -1, dtype=np.int32)
        previous_action = np.full((count + 1, count + 1), -1, dtype=np.int8)
        dp[0, 0] = 0.0
        for step in range(count):
            for budget in np.flatnonzero(np.isfinite(dp[step])).tolist():
                for action in allowed_actions:
                    new_budget = budget + int(ACTION_COSTS[action])
                    if new_budget > count:
                        continue
                    candidate = dp[step, budget] + block_losses[local[step], action]
                    if candidate < dp[step + 1, new_budget] - 1e-15:
                        dp[step + 1, new_budget] = candidate
                        previous_budget[step + 1, new_budget] = budget
                        previous_action[step + 1, new_budget] = action
        if not np.isfinite(dp[count, count]):
            raise ValueError("Daphnet action family cannot satisfy the exact segment budget")
        budget = count
        for step in range(count, 0, -1):
            action = int(previous_action[step, budget])
            if action < 0:
                raise RuntimeError("Daphnet action-family backtrace failed")
            chosen[local[step - 1]] = action
            budget = int(previous_budget[step, budget])
        if budget or int(np.sum(ACTION_COSTS[chosen[local]], dtype=np.int64)) != count:
            raise RuntimeError("Daphnet action-family budget backtrace changed")
    return chosen


def _action_counts(actions: np.ndarray) -> dict[str, int]:
    values, counts = np.unique(actions, return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts, strict=True)}


def _cost_counts(actions: np.ndarray) -> dict[str, int]:
    costs = ACTION_COSTS[actions]
    return {str(cost): int(np.count_nonzero(costs == cost)) for cost in range(4)}


def run_action_family_ceiling(
    data: DaphnetData, epochs: DaphnetEpochs, config: Mapping[str, Any],
) -> dict[str, Any]:
    config = validate_action_family_config(config)
    features = extract_features(data, epochs)
    blocks = build_blocks(epochs)
    ridge = float(config["decoder"]["ridge"])
    subject_rows = []
    for held in range(1, 7):
        train_rows = np.flatnonzero(epochs.subjects != held)
        model, positive, negative = fit_masked_decoder(features, train_rows, ridge)
        epoch_rows = np.arange(len(features.labels), dtype=np.int64)
        predictions = np.stack([
            np.clip(model.predict(_action_features(features, epoch_rows, action)), 0.0, 1.0)
            for action in range(ACTION_COUNT)
        ], axis=1)
        weights = np.where(features.labels > 0.5, positive, negative)
        held_blocks = np.flatnonzero(blocks.subjects == held)
        block_losses = np.empty((len(held_blocks), ACTION_COUNT), dtype=np.float64)
        for local, block in enumerate(held_blocks.tolist()):
            rows = blocks.epoch_indices[block]
            for action in range(ACTION_COUNT):
                block_losses[local, action] = float(np.sum(
                    weights[rows] * np.square(predictions[rows, action] - features.labels[rows]),
                    dtype=np.float64,
                ))
        controls = _control_schedules(blocks, held_blocks)
        control_metrics = {
            name: _schedule_metrics(
                schedule, held_blocks, blocks, predictions, features.labels, weights)
            for name, schedule in controls.items()
        }
        reference_name = min(control_metrics, key=lambda name: (control_metrics[name]["loss"], name))
        reference = control_metrics[reference_name]
        family_rows = {}
        for name, allowed in config["action_families"].items():
            schedule = restricted_exact_budget_oracle(
                block_losses, blocks.segment_ids[held_blocks], tuple(int(value) for value in allowed))
            metrics = _schedule_metrics(
                schedule, held_blocks, blocks, predictions, features.labels, weights)
            family_rows[name] = {
                **metrics,
                "relative_gain": (
                    float(reference["loss"]) - float(metrics["loss"])) / float(reference["loss"]),
                "action_counts": _action_counts(schedule),
                "cost_counts": _cost_counts(schedule),
                "schedule_sha256": hashlib.sha256(schedule.tobytes()).hexdigest(),
            }
        subject_rows.append({
            "held_subject": held,
            "blocks": len(held_blocks),
            "reference_arm": reference_name,
            "reference": reference,
            "families": family_rows,
        })

    reference_loss = float(np.mean([row["reference"]["loss"] for row in subject_rows]))
    aggregate_families = {}
    for name in EXPECTED_FAMILIES:
        loss = float(np.mean([row["families"][name]["loss"] for row in subject_rows]))
        aggregate_families[name] = {
            "loss": loss,
            "relative_gain": (reference_loss - loss) / reference_loss,
            "subject_wins": sum(
                row["families"][name]["loss"] < row["reference"]["loss"]
                for row in subject_rows
            ),
            "balanced_error": float(np.mean([
                row["families"][name]["balanced_error"] for row in subject_rows])),
            "mean_onset_delay_epochs": float(np.mean([
                row["families"][name]["mean_onset_delay_epochs"] for row in subject_rows])),
        }
    prior = config["prior_evidence"]["temporal_ceiling"]
    tolerance = float(config["gate"]["require_full_family_reproduction_tolerance"])
    reproduction = {
        "reference_loss_difference": reference_loss - float(prior["expected_reference_loss"]),
        "full_oracle_loss_difference": (
            aggregate_families["full_subset"]["loss"] - float(prior["expected_full_oracle_loss"])),
    }
    reproduction["passed"] = all(abs(value) <= tolerance for value in reproduction.values())
    primary = aggregate_families["single_site_only"]
    exact_work = all(
        row["reference"]["high_rate_node_blocks"] == row["families"]["single_site_only"]["high_rate_node_blocks"] == row["blocks"]
        for row in subject_rows
    )
    checks = {
        "relative_gain": primary["relative_gain"] >= float(config["gate"]["minimum_relative_gain"]),
        "subject_wins": primary["subject_wins"] >= int(config["gate"]["minimum_subject_wins"]),
        "exact_reference_work_each_subject": exact_work,
        "full_family_reproduced": reproduction["passed"],
    }
    decision = (
        "OPEN_CAUSAL_DAPHNET_RESPONSIBILITY_SELECTOR"
        if all(checks.values())
        else "PIVOT_STRONGEST_SURVIVING_ACTION_FAMILY"
    )
    return {
        "schema": "autorole.daphnet-action-family-opportunity-result.v1",
        "decision": decision,
        "result": {
            "by_subject": subject_rows,
            "aggregate": {
                "reference_loss": reference_loss,
                "families": aggregate_families,
            },
            "reproduction": reproduction,
            "checks": checks,
        },
        "scientific_boundary": {
            "current_labels_and_counterfactual_losses_used": True,
            "admission_eligible": False,
            "causal_or_deployable": False,
            "exact_per_segment_high_rate_work": True,
            "opened_subjects": [1, 2, 3, 4, 5, 6],
            "reserved_subjects_opened": [],
            "network_q7_hardware_ble_energy_used": False,
        },
    }


__all__ = [
    "restricted_exact_budget_oracle",
    "run_action_family_ceiling",
    "validate_action_family_config",
]
