"""Pure sequential-anchor acquisition math over an immutable historical decoder API."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np


RUN_NAMES = ("ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill")
NODE_COUNT = 5
CHANNEL_COUNT = 13
HISTORY_STEPS = 32
CURRENT_STEPS = 64
SUMMARY_DIM = CHANNEL_COUNT * 4
ANCHOR_FEATURE_DIM = SUMMARY_DIM * 2 + NODE_COUNT * 2 + 2


def _exact_keys(value: object, expected: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ValueError(f"{name} keys changed")
    return value


def validate_sequential_config(config: Mapping[str, Any]) -> dict[str, Any]:
    root = _exact_keys(
        config,
        {"schema", "task_id", "source", "historical_core", "decoder", "method", "controls", "gate", "decision"},
        "sequential config",
    )
    if (
        root["schema"] != "autorole.opportunity_sequential_anchor_acquisition.v1"
        or root["task_id"] != "opportunity-sequential-anchor-acquisition-pilot-v1"
    ):
        raise ValueError("sequential task identity changed")
    if root["source"] != {
        "dataset": "uci_opportunity_upper_body_imu",
        "archive_sha256": "3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0",
        "allowed_subjects": [1, 2],
        "forbidden_subjects": [3, 4],
        "label": "ML_Both_Arms",
    }:
        raise ValueError("sequential source boundary changed")
    if root["historical_core"] != {
        "commit": "2f7fe6c5fd57dd9f52201271a63acc921f9ca286",
        "decoder_config_path": "configs/experiments/opportunity_pair_interaction_gate_v3.yaml",
        "decoder_config_sha256": "6c4eae979b02273c0d0d9855c9bfbfc143b2a0dfc25bfba14a5be0cf07b03775",
        "input_trace_sha256": "171ae18c7a93133adb23761e6f215daf687f6f54ffd591a54fa9f51f30ca2908",
    }:
        raise ValueError("historical decoder binding changed")
    if root["decoder"] != {
        "history_steps": 32,
        "current_reporter_steps": 64,
        "stride_steps": 64,
        "selected_reporters": 2,
        "ridge": 0.001,
    }:
        raise ValueError("sequential decoder semantics changed")
    method = _exact_keys(
        root["method"],
        {
            "type", "outer_folds", "anchor_fit", "second_reporter_fit", "neighbors",
            "distance", "input", "forbidden_input", "action",
        },
        "sequential method",
    )
    if method != {
        "type": "anchor_conditioned_expected_pair_loss_knn",
        "outer_folds": list(RUN_NAMES),
        "anchor_fit": "minimum_nested_oof_anchor_constrained_oracle_loss",
        "second_reporter_fit": "nested_oof_uniform_knn",
        "neighbors": 64,
        "distance": "standardized_squared_euclidean",
        "input": [
            "target_prior_32_step_summary", "paid_anchor_current_64_step_summary",
            "public_target_anchor_identity", "public_window_phase",
        ],
        "forbidden_input": [
            "second_reporter_current_value_before_selection", "current_label",
            "future", "subjects_3_4", "packet_outcome",
        ],
        "action": "choose_one_of_three_remaining_reporters_after_anchor_delivery",
    }:
        raise ValueError("sequential method or information boundary changed")
    if root["controls"] != {
        "reference": "strongest_whole_local_train_static_round_robin_clock_only",
        "diagnostic": ["anchor_constrained_label_oracle", "unrestricted_label_oracle"],
        "schedule_shift_seed": 91,
        "schedule_shift_replicates": 128,
    }:
        raise ValueError("sequential controls changed")
    if root["gate"] != {
        "minimum_anchor_oracle_relative_gain": 0.03,
        "minimum_candidate_relative_gain": 0.03,
        "minimum_run_wins": 9,
        "total_runs": 12,
        "minimum_fold_wins": 5,
        "total_folds": 6,
        "minimum_cell_wins": 36,
        "total_cells": 60,
        "minimum_oracle_headroom_recovery": 0.20,
        "minimum_action_change_fraction": 0.10,
        "minimum_gain_over_shift_p95": 0.01,
        "maximum_shift_retained_positive_gain": 0.50,
    }:
        raise ValueError("sequential gates changed")
    if root["decision"] != {
        "pass": "OPEN_SEQUENTIAL_ACQUISITION_REPLICATION_AND_NETWORK_TIMING",
        "fail": "REJECT_OPPORTUNITY_SEQUENTIAL_ANCHOR_ACQUISITION_V1",
        "scope": "train_only_s1_s2_task_headroom_second_round_latency_not_yet_admitted",
    }:
        raise ValueError("sequential decision boundary changed")
    return dict(root)


def anchor_features(record, *, target: int, anchor: int, api) -> np.ndarray:
    if (
        not 0 <= target < NODE_COUNT
        or not 0 <= anchor < NODE_COUNT
        or target == anchor
    ):
        raise ValueError("target and anchor must be distinct valid nodes")
    starts = tuple(api.window_starts_for_run(len(record.values)))
    result = np.empty((len(starts), ANCHOR_FEATURE_DIM), dtype=np.float64)
    target_id = np.eye(NODE_COUNT, dtype=np.float64)[target]
    anchor_id = np.eye(NODE_COUNT, dtype=np.float64)[anchor]
    for index, start in enumerate(starts):
        target_history = api.summarize_segment(
            record.values[start - HISTORY_STEPS : start, target],
            record.mask[start - HISTORY_STEPS : start, target],
        )
        anchor_current = api.summarize_segment(
            record.values[start : start + CURRENT_STEPS, anchor],
            record.mask[start : start + CURRENT_STEPS, anchor],
        )
        phase = index / (index + 1.0)
        result[index] = np.concatenate(
            (target_history, anchor_current, target_id, anchor_id, (phase, phase * phase))
        )
    if result.shape[1] != ANCHOR_FEATURE_DIM or not np.all(np.isfinite(result)):
        raise ValueError("anchor feature construction failed")
    return result


@dataclass(frozen=True)
class ConditionalLossKNN:
    mean: np.ndarray
    scale: np.ndarray
    features: np.ndarray
    losses: np.ndarray
    neighbors: int


def fit_conditional_loss_knn(
    features: np.ndarray, losses: np.ndarray, *, neighbors: int
) -> ConditionalLossKNN:
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(losses, dtype=np.float64)
    if (
        x.ndim != 2
        or x.shape[1] != ANCHOR_FEATURE_DIM
        or y.shape != (len(x), 3)
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(y))
        or isinstance(neighbors, bool)
        or not 1 <= int(neighbors) <= len(x)
    ):
        raise ValueError("conditional-loss kNN rows are invalid")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return ConditionalLossKNN(mean, scale, (x - mean) / scale, y.copy(), int(neighbors))


def predict_conditional_losses(
    fitted: ConditionalLossKNN, features: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    query = np.asarray(features, dtype=np.float64)
    if query.ndim != 2 or query.shape[1] != len(fitted.mean) or not np.all(np.isfinite(query)):
        raise ValueError("conditional-loss query rows are invalid")
    normalized = (query - fitted.mean) / fitted.scale
    output = np.empty((len(query), 3), dtype=np.float64)
    distances_out = np.empty(len(query), dtype=np.float64)
    train_squared = np.sum(np.square(fitted.features), axis=1)
    for start in range(0, len(query), 128):
        batch = normalized[start : start + 128]
        distance = (
            np.sum(np.square(batch), axis=1)[:, None]
            + train_squared[None, :]
            - 2.0 * batch @ fitted.features.T
        )
        np.maximum(distance, 0.0, out=distance)
        nearest = np.argpartition(distance, fitted.neighbors - 1, axis=1)[:, : fitted.neighbors]
        for row, indices in enumerate(nearest):
            output[start + row] = fitted.losses[indices].mean(axis=0)
            distances_out[start + row] = float(distance[row, indices].mean())
    return output, distances_out


def _weighted_row_loss(losses: np.ndarray, labels: np.ndarray, weights: Mapping[int, float]) -> float:
    values = np.asarray(losses, dtype=np.float64)
    label_values = np.asarray(labels)
    sample = np.asarray([weights[int(label)] for label in label_values], dtype=np.float64)
    if values.shape != label_values.shape or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("weighted row losses are invalid")
    return float(np.sum(sample * values) / np.sum(sample))


def _pair_indices_for_anchor(api, target: int, anchor: int) -> np.ndarray:
    return np.asarray(
        [index for index, pair in enumerate(api.reporter_pairs(target)) if anchor in pair],
        dtype=np.int8,
    )


def _schedule_sha256(schedules: Mapping[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for group in sorted(schedules):
        values = np.ascontiguousarray(schedules[group], dtype="<i2")
        digest.update(group.encode())
        digest.update(str(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def shift_schedules(
    schedules: Mapping[str, np.ndarray], *, seed: int
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    generator = np.random.default_rng(int(seed))
    shifted, offsets = {}, {}
    for group in sorted(schedules):
        values = np.asarray(schedules[group], dtype=np.int8)
        if values.ndim != 2 or values.shape[1] != NODE_COUNT or len(values) < 2:
            raise ValueError("schedule shift needs [window,5] runs with at least two windows")
        offset = int(generator.integers(1, len(values)))
        shifted[group] = np.roll(values, offset, axis=0)
        offsets[group] = offset
    return shifted, offsets


def _chosen_prediction(cube: np.ndarray, indices: np.ndarray) -> np.ndarray:
    windows = np.arange(len(cube))[:, None]
    targets = np.arange(NODE_COUNT)[None, :]
    return cube[windows, targets, np.asarray(indices) + 1]


def _cell_losses(cube, labels, schedules, classes, weights, api):
    predictions = {"local_history_only": cube[:, :, 0]}
    predictions.update({name: _chosen_prediction(cube, indices) for name, indices in schedules.items()})
    return {
        target: {
            name: api.weighted_one_hot_mse(value[:, target], labels, classes, weights)
            for name, value in predictions.items()
        }
        for target in range(NODE_COUNT)
    }


def _relative_gain(reference: float, candidate: float) -> float:
    if not math.isfinite(reference) or not math.isfinite(candidate) or reference <= 0:
        raise ValueError("relative gain requires finite positive reference")
    return (reference - candidate) / reference


def _prepare_fold(records, held, rows, classes, ridge, neighbors, api):
    outer = tuple(record for record in records if record.run_name != held)
    historical_bidders, historical_static, outer_weights, historical_inner = (
        api.train_outer_bidders(outer, held, rows, classes, ridge)
    )
    pair_group_losses = {
        target: {index: {} for index in range(6)} for target in range(NODE_COUNT)
    }
    anchor_rows = {
        target: {
            anchor: {"features": [], "losses": [], "labels": [], "groups": []}
            for anchor in range(NODE_COUNT) if anchor != target
        }
        for target in range(NODE_COUNT)
    }
    inner_hashes = {}
    for teacher in RUN_NAMES:
        if teacher == held:
            continue
        fit = tuple(record for record in outer if record.run_name != teacher)
        decoder = api.fit_decoder(fit, rows, classes, ridge)
        inner_hashes[teacher] = api.model_sha(decoder)
        for record in sorted(
            (row for row in outer if row.run_name == teacher), key=lambda row: row.subject
        ):
            run = rows[record.group_id]
            cube = api.prediction_cube(decoder, run, classes)
            for target in range(NODE_COUNT):
                losses = api.teacher_six_pair_row_losses(
                    cube[:, target, 1:], run.window_labels, classes
                )
                for pair_index in range(6):
                    pair_group_losses[target][pair_index][record.group_id] = _weighted_row_loss(
                        losses[:, pair_index], run.window_labels, outer_weights
                    )
                for anchor in anchor_rows[target]:
                    pair_indices = _pair_indices_for_anchor(api, target, anchor)
                    slot = anchor_rows[target][anchor]
                    slot["features"].append(anchor_features(record, target=target, anchor=anchor, api=api))
                    slot["losses"].append(losses[:, pair_indices])
                    slot["labels"].append(run.window_labels)
                    slot["groups"].append(record.group_id)
    static, anchor_models, audit = {}, {}, {}
    for target in range(NODE_COUNT):
        static[target] = min(
            range(6),
            key=lambda index: (
                float(np.mean(list(pair_group_losses[target][index].values()))), index
            ),
        )
        expected_static = api.reporter_pairs(target).index(historical_static[target])
        if static[target] != expected_static:
            raise ValueError("sequential train-static pair differs from historical core")
        anchor_scores = {}
        for anchor, slot in anchor_rows[target].items():
            group_scores = []
            for losses, labels in zip(slot["losses"], slot["labels"], strict=True):
                group_scores.append(_weighted_row_loss(losses.min(axis=1), labels, outer_weights))
            anchor_scores[anchor] = float(np.mean(group_scores))
        anchor = min(anchor_scores, key=lambda value: (anchor_scores[value], value))
        slot = anchor_rows[target][anchor]
        features = np.concatenate(slot["features"])
        losses = np.concatenate(slot["losses"])
        pair_indices = _pair_indices_for_anchor(api, target, anchor)
        model = fit_conditional_loss_knn(features, losses, neighbors=neighbors)
        anchor_models[target] = (anchor, pair_indices, model)
        audit[str(target)] = {
            "anchor": anchor,
            "anchor_oof_oracle_loss": anchor_scores[anchor],
            "anchor_scores": {str(key): value for key, value in anchor_scores.items()},
            "static_pair_index": static[target],
            "fit_rows": len(features),
        }
    if inner_hashes != historical_inner:
        raise ValueError("sequential nested decoder hashes differ from historical core")
    return (
        outer,
        outer_weights,
        static,
        historical_bidders["clock"],
        anchor_models,
        audit,
        inner_hashes,
    )


def _evaluate_shift(schedules, contexts, classes, api, seed):
    shifted, offsets = shift_schedules(schedules, seed=seed)
    losses = []
    for group, indices in shifted.items():
        cube, labels, weights = contexts[group]
        cells = _cell_losses(
            cube, labels, {"shifted": indices}, classes, weights, api
        )
        losses.extend(cells[target]["shifted"] for target in range(NODE_COUNT))
    return float(np.mean(losses)), offsets, _schedule_sha256(shifted)


def run_sequential_acquisition(data: Sequence[object], config: Mapping[str, Any], api) -> dict[str, Any]:
    parsed = validate_sequential_config(config)
    records = tuple(api.canonical_records(data))
    classes = tuple(api.class_codes)
    rows = api.decoder_rows(records, classes)
    ridge = float(parsed["decoder"]["ridge"])
    neighbors = int(parsed["method"]["neighbors"])
    schedules = {name: {} for name in (
        "train_static", "round_robin", "clock_only", "sequential",
        "anchor_oracle", "unrestricted_oracle",
    )}
    cells, contexts, fold_audit = [], {}, {}
    decoder_hashes, inner_hashes = {}, {}
    for held in RUN_NAMES:
        outer, weights, static, clock_bidder, anchor_models, audit, inner = _prepare_fold(
            records, held, rows, classes, ridge, neighbors, api
        )
        decoder = api.fit_decoder(outer, rows, classes, ridge)
        decoder_hashes[held], inner_hashes[held] = api.model_sha(decoder), inner
        fold_audit[held] = audit
        for record in (row for row in records if row.run_name == held):
            run = rows[record.group_id]
            cube = api.prediction_cube(decoder, run, classes)
            window_count = len(run.window_starts)
            static_schedule = np.repeat(
                np.asarray([static[target] for target in range(NODE_COUNT)], dtype=np.int8)[None],
                window_count,
                axis=0,
            )
            round_robin = np.repeat(
                (np.arange(window_count) % 6)[:, None], NODE_COUNT, axis=1
            ).astype(np.int8)
            clock_only = api.actor_pair_indices(
                record, clock_bidder, feature_kind="clock"
            )
            pair_losses = np.stack([
                api.teacher_six_pair_row_losses(
                    cube[:, target, 1:], run.window_labels, classes
                )
                for target in range(NODE_COUNT)
            ], axis=1)
            sequential = np.empty((window_count, NODE_COUNT), dtype=np.int8)
            anchor_oracle = np.empty_like(sequential)
            neighbor_distance = {}
            for target, (anchor, pair_indices, model) in anchor_models.items():
                query = anchor_features(record, target=target, anchor=anchor, api=api)
                predicted, distance = predict_conditional_losses(model, query)
                sequential[:, target] = pair_indices[np.argmin(predicted, axis=1)]
                anchor_oracle[:, target] = pair_indices[
                    np.argmin(pair_losses[:, target, pair_indices], axis=1)
                ]
                neighbor_distance[str(target)] = float(distance.mean())
            run_schedules = {
                "train_static": static_schedule,
                "round_robin": round_robin,
                "clock_only": clock_only,
                "sequential": sequential,
                "anchor_oracle": anchor_oracle,
                "unrestricted_oracle": np.argmin(pair_losses, axis=2).astype(np.int8),
            }
            for name, schedule in run_schedules.items():
                schedules[name][record.group_id] = schedule
            loss = _cell_losses(cube, run.window_labels, run_schedules, classes, weights, api)
            contexts[record.group_id] = (cube, run.window_labels, weights)
            cells.extend({
                "group": record.group_id,
                "fold": held,
                "target": target,
                "neighbor_distance": neighbor_distance[str(target)],
                "losses": values,
            } for target, values in loss.items())
    arms = (
        "local_history_only", "train_static", "round_robin", "clock_only", "sequential",
        "anchor_oracle", "unrestricted_oracle",
    )
    metrics_by_arm = {
        arm: float(np.mean([cell["losses"][arm] for cell in cells])) for arm in arms
    }
    reference_roster = ("local_history_only", "train_static", "round_robin", "clock_only")
    reference_arm = min(
        reference_roster, key=lambda arm: (metrics_by_arm[arm], reference_roster.index(arm))
    )
    reference = metrics_by_arm[reference_arm]
    candidate_gain = _relative_gain(reference, metrics_by_arm["sequential"])
    anchor_gain = _relative_gain(reference, metrics_by_arm["anchor_oracle"])
    unrestricted_gain = _relative_gain(reference, metrics_by_arm["unrestricted_oracle"])
    run_metrics = {
        group: {
            arm: float(np.mean([
                cell["losses"][arm] for cell in cells if cell["group"] == group
            ]))
            for arm in arms
        }
        for group in sorted(contexts)
    }
    fold_metrics = {
        fold: {
            arm: float(np.mean([
                cell["losses"][arm] for cell in cells if cell["fold"] == fold
            ]))
            for arm in arms
        }
        for fold in RUN_NAMES
    }
    change_count = sum(
        np.count_nonzero(schedules["sequential"][group] != schedules["train_static"][group])
        for group in schedules["sequential"]
    )
    change_total = sum(values.size for values in schedules["sequential"].values())
    adjacent_count = sum(
        np.count_nonzero(values[1:] != values[:-1]) for values in schedules["sequential"].values()
    )
    adjacent_total = sum((len(values) - 1) * NODE_COUNT for values in schedules["sequential"].values())
    shift_losses, shift_offsets, shift_hashes = [], [], []
    for replicate in range(int(parsed["controls"]["schedule_shift_replicates"])):
        loss, offsets, digest = _evaluate_shift(
            schedules["sequential"],
            contexts,
            classes,
            api,
            int(parsed["controls"]["schedule_shift_seed"]) + replicate,
        )
        shift_losses.append(loss)
        shift_offsets.append(offsets)
        shift_hashes.append(digest)
    shift_gains = [_relative_gain(reference, value) for value in shift_losses]
    shift_p95 = float(np.percentile(shift_gains, 95, method="linear"))
    recovery = candidate_gain / anchor_gain if anchor_gain > 0 else 0.0
    action_change = change_count / change_total
    run_wins = sum(row["sequential"] < row[reference_arm] for row in run_metrics.values())
    fold_wins = sum(
        fold_metrics[fold]["sequential"] < fold_metrics[fold][reference_arm]
        for fold in RUN_NAMES
    )
    cell_wins = sum(
        cell["losses"]["sequential"] < cell["losses"][reference_arm] for cell in cells
    )
    retained = max(0.0, shift_p95) / max(candidate_gain, np.finfo(float).eps)
    metrics = {
        "candidate_relative_gain": candidate_gain,
        "anchor_oracle_relative_gain": anchor_gain,
        "unrestricted_oracle_relative_gain": unrestricted_gain,
        "anchor_oracle_headroom_recovery": recovery,
        "action_change_from_static_fraction": action_change,
        "adjacent_pair_change_fraction": adjacent_count / adjacent_total,
        "schedule_shift_gain_p95": shift_p95,
        "gain_over_schedule_shift_p95": candidate_gain - shift_p95,
        "schedule_shift_retained_positive_gain": retained,
    }
    gate = parsed["gate"]
    checks = {
        "anchor_oracle_gain_ge_3pct": anchor_gain >= gate["minimum_anchor_oracle_relative_gain"],
        "candidate_gain_ge_3pct": candidate_gain >= gate["minimum_candidate_relative_gain"],
        "run_wins_ge_9of12": run_wins >= gate["minimum_run_wins"],
        "fold_wins_ge_5of6": fold_wins >= gate["minimum_fold_wins"],
        "cell_wins_ge_36of60": cell_wins >= gate["minimum_cell_wins"],
        "oracle_headroom_recovery_ge_20pct": recovery >= gate["minimum_oracle_headroom_recovery"],
        "action_change_ge_10pct": action_change >= gate["minimum_action_change_fraction"],
        "gain_over_shift_p95_ge_1pct": candidate_gain - shift_p95 >= gate["minimum_gain_over_shift_p95"],
        "shift_retained_positive_gain_le_50pct": retained <= gate["maximum_shift_retained_positive_gain"],
    }
    passed = all(checks.values())
    return {
        "schema": "autorole.opportunity_sequential_anchor_acquisition_result.v1",
        "task_id": parsed["task_id"],
        "decision": parsed["decision"]["pass" if passed else "fail"],
        "checks": checks,
        "metrics_by_arm": metrics_by_arm,
        "reference_arm": reference_arm,
        "metrics": metrics,
        "counts": {
            "outer_folds": 6,
            "subject_runs": 12,
            "correlated_subject_run_target_cells": 60,
            "run_wins": run_wins,
            "fold_wins": fold_wins,
            "cell_wins": cell_wins,
            "schedule_shift_replicates": len(shift_gains),
        },
        "cell_metrics": cells,
        "run_metrics": run_metrics,
        "fold_metrics": fold_metrics,
        "fold_train_audit": fold_audit,
        "schedule_pair_indices": {
            name: {group: values.tolist() for group, values in groups.items()}
            for name, groups in schedules.items()
        },
        "schedule_sha256": {
            name: _schedule_sha256(groups) for name, groups in schedules.items()
        },
        "schedule_shift": {
            "seed": parsed["controls"]["schedule_shift_seed"],
            "gains": shift_gains,
            "offsets": shift_offsets,
            "schedule_sha256": shift_hashes,
        },
        "hashes": {
            "input_trace_sha256": api.input_sha(records),
            "outer_decoders": decoder_hashes,
            "inner_decoders": inner_hashes,
        },
        "information_boundary": {
            "candidate_input": parsed["method"]["input"],
            "forbidden_input": parsed["method"]["forbidden_input"],
            "current_anchor_is_paid_before_second_action": True,
            "second_reporter_current_value_before_action": False,
            "current_label_at_inference": False,
            "s3_or_s4_opened": False,
            "second_round_latency_admitted": False,
            "hardware": False,
        },
    }


__all__ = [
    "ANCHOR_FEATURE_DIM",
    "ConditionalLossKNN",
    "anchor_features",
    "fit_conditional_loss_knn",
    "predict_conditional_losses",
    "run_sequential_acquisition",
    "shift_schedules",
    "validate_sequential_config",
]
