"""Nested-OOF recurrent acquisition-conditioned loss pilot for OPPORTUNITY."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from autorole.train.opportunity_recurrent_loss_model import (
    LossSequence,
    fit_recurrent_loss_model,
    predict_recurrent_losses,
)
from autorole.train.opportunity_sequential_acquisition import (
    ANCHOR_FEATURE_DIM,
    NODE_COUNT,
    RUN_NAMES,
    _cell_losses,
    _pair_indices_for_anchor,
    _schedule_sha256,
    _weighted_row_loss,
    anchor_features,
    fit_conditional_loss_knn,
    predict_conditional_losses,
    shift_schedules,
)


def _exact(value: object, keys: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f"{name} keys changed")
    return value


def validate_recurrent_config(value: Mapping[str, Any]) -> dict[str, Any]:
    root = _exact(
        value,
        {
            "schema", "task_id", "source", "historical_core", "indexed_controls",
            "decoder", "method", "controls", "gate", "decision",
            "information_boundary", "primary_sources",
        },
        "recurrent acquisition config",
    )
    if (
        root["schema"] != "autorole.opportunity_recurrent_acquisition_conditioned_loss.v1"
        or root["task_id"] != "opportunity-recurrent-acquisition-conditioned-loss-consumed-v1"
    ):
        raise ValueError("recurrent acquisition identity changed")
    if root["source"] != {
        "dataset": "uci_opportunity_upper_body_imu",
        "archive_sha256": "3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0",
        "allowed_subjects": [1, 2], "forbidden_subjects": [3, 4],
        "label": "ML_Both_Arms",
    }:
        raise ValueError("recurrent acquisition source boundary changed")
    if root["historical_core"] != {
        "commit": "2f7fe6c5fd57dd9f52201271a63acc921f9ca286",
        "decoder_config_path": "configs/experiments/opportunity_pair_interaction_gate_v3.yaml",
        "decoder_config_sha256": "6c4eae979b02273c0d0d9855c9bfbfc143b2a0dfc25bfba14a5be0cf07b03775",
        "input_trace_sha256": "171ae18c7a93133adb23761e6f215daf687f6f54ffd591a54fa9f51f30ca2908",
    }:
        raise ValueError("recurrent acquisition historical core changed")
    if root["indexed_controls"] != {
        "pair_replay_path": "outputs/p1r_opportunity/opportunity_pair_interaction_replay_20260901T152401Z.json",
        "pair_replay_sha256": "90b5a3e681292103335ca6c5e8f7946f1771e65ccc0b8abd06312ab22fe0f39f",
        "sequential_path": "outputs/p1r_opportunity/opportunity_sequential_anchor_acquisition_v1.json",
        "sequential_sha256": "496707e00d0e3341203ecbec2dab324eb42582fb3c791696ccb103c7eee6457e",
    }:
        raise ValueError("recurrent acquisition indexed controls changed")
    if root["decoder"] != {
        "history_steps": 32, "current_reporter_steps": 64, "stride_steps": 64,
        "selected_reporters": 2, "ridge": 0.001,
    }:
        raise ValueError("recurrent acquisition decoder changed")
    method = root["method"]
    if method != {
        "type": "shared_recurrent_acquisition_conditioned_loss",
        "outer_folds": list(RUN_NAMES),
        "anchor_fit": "minimum_nested_oof_anchor_constrained_oracle_loss",
        "training_target": "nested_oof_three_partner_downstream_decoder_losses",
        "hidden_size": 16, "initialization_seeds": [9701, 9719, 9733],
        "epochs": 60, "learning_rate": 0.003, "weight_decay": 0.0001,
        "gradient_clip_norm": 1.0,
        "ensemble": "mean_predicted_loss_then_argmin",
        "sequence_reset": "each_subject_run_and_target",
        "phase": "exact_window_index_divided_by_last_window_index",
        "input": [
            "target_prior_32_step_summary", "paid_anchor_current_64_step_summary",
            "public_target_anchor_identity", "public_normalized_window_phase",
            "recurrent_state_from_prior_legal_windows",
        ],
        "forbidden_input": [
            "second_reporter_current_value_before_selection", "current_label", "future",
            "held_outer_run_training_rows", "subjects_3_4", "packet_outcome",
        ],
        "action": "choose_one_of_three_remaining_reporters_after_anchor_delivery",
    }:
        raise ValueError("recurrent acquisition method or information cut changed")
    if root["controls"] != {
        "whole_arms": [
            "local_history_only", "train_static", "round_robin", "sequential_knn",
            "indexed_bilinear_clock",
        ],
        "sequential_knn_neighbors": 64,
        "diagnostics": ["fixed_anchor_label_oracle"],
        "ablations": ["recurrent_reset_each_window", "within_run_schedule_shift"],
        "schedule_shift_seed": 181,
        "schedule_shift_replicates": 128,
    }:
        raise ValueError("recurrent acquisition controls changed")
    if root["gate"] != {
        "minimum_oracle_relative_gain": 0.03,
        "minimum_candidate_relative_gain": 0.03,
        "minimum_run_wins": 9, "total_runs": 12,
        "minimum_fold_wins": 5, "total_folds": 6,
        "minimum_cell_wins": 36, "total_cells": 60,
        "minimum_oracle_headroom_recovery": 0.20,
        "minimum_action_change_fraction": 0.10,
        "minimum_recurrent_removed_gain": 0.10,
        "minimum_gain_over_shift_p95": 0.01,
    }:
        raise ValueError("recurrent acquisition gate changed")
    if root["decision"] != {
        "pass": "OPEN_RECURRENT_ACQUISITION_REPLICATION_AND_NETWORK_TIMING",
        "fail": "REJECT_FIXED_ANCHOR_RECURRENT_ACQUISITION",
        "scope": "train_only_s1_s2_task_headroom_second_round_latency_not_yet_admitted",
    }:
        raise ValueError("recurrent acquisition decision changed")
    if root["information_boundary"] != {
        "current_anchor_is_paid_before_second_action": True,
        "acquisition_does_not_change_recorded_signal": True,
        "indexed_control_is_whole_schedule_not_rowwise_stitched": True,
        "deployment_claim": False,
        "forbidden": [
            "s3", "s4", "held_run_fit", "label_at_inference",
            "unacquired_current_reporter", "future", "network_admission", "Q7",
            "hardware", "BLE", "energy", "deployment_claim",
        ],
    }:
        raise ValueError("recurrent acquisition boundary changed")
    if root["primary_sources"] != [
        "https://proceedings.mlr.press/v106/yoon19a.html",
        "https://arxiv.org/abs/2302.13960",
        "https://arxiv.org/abs/2312.01530",
    ]:
        raise ValueError("recurrent acquisition sources changed")
    return dict(root)


def load_recurrent_config(path: str | Path) -> tuple[dict[str, Any], bytes]:
    raw = Path(path).read_bytes()
    parsed = yaml.safe_load(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError("recurrent acquisition config must be a mapping")
    return validate_recurrent_config(parsed), raw


def recurrent_anchor_features(record, *, target: int, anchor: int, api) -> np.ndarray:
    result = anchor_features(record, target=target, anchor=anchor, api=api).copy()
    count = len(result)
    phase = np.arange(count, dtype=np.float64) / max(1, count - 1)
    result[:, -2] = phase
    result[:, -1] = np.square(phase)
    return result


@dataclass(frozen=True)
class _AnchorRows:
    features: tuple[np.ndarray, ...]
    losses: tuple[np.ndarray, ...]
    labels: tuple[np.ndarray, ...]
    groups: tuple[str, ...]


def _prepare_fold(records, held, rows, classes, ridge, api):
    outer = tuple(record for record in records if record.run_name != held)
    historical_bidders, historical_static, weights, historical_inner = (
        api.train_outer_bidders(outer, held, rows, classes, ridge)
    )
    pair_group_losses = {
        target: {index: {} for index in range(6)} for target in range(NODE_COUNT)
    }
    slots = {
        target: {anchor: {"features": [], "losses": [], "labels": [], "groups": []}
                 for anchor in range(NODE_COUNT) if anchor != target}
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
            (item for item in outer if item.run_name == teacher), key=lambda item: item.subject
        ):
            run = rows[record.group_id]
            cube = api.prediction_cube(decoder, run, classes)
            for target in range(NODE_COUNT):
                losses = api.teacher_six_pair_row_losses(
                    cube[:, target, 1:], run.window_labels, classes
                )
                for pair in range(6):
                    pair_group_losses[target][pair][record.group_id] = _weighted_row_loss(
                        losses[:, pair], run.window_labels, weights
                    )
                for anchor, slot in slots[target].items():
                    pair_indices = _pair_indices_for_anchor(api, target, anchor)
                    slot["features"].append(
                        recurrent_anchor_features(record, target=target, anchor=anchor, api=api)
                    )
                    slot["losses"].append(losses[:, pair_indices])
                    slot["labels"].append(np.asarray(run.window_labels))
                    slot["groups"].append(record.group_id)
    if inner_hashes != historical_inner:
        raise ValueError("recurrent acquisition nested decoder hashes changed")
    static, anchors, sequences, knn, audit = {}, {}, [], {}, {}
    for target in range(NODE_COUNT):
        static[target] = min(
            range(6),
            key=lambda index: (
                float(np.mean(list(pair_group_losses[target][index].values()))), index
            ),
        )
        if static[target] != api.reporter_pairs(target).index(historical_static[target]):
            raise ValueError("recurrent acquisition train-static changed")
        anchor_scores = {}
        for anchor, slot in slots[target].items():
            anchor_scores[anchor] = float(np.mean([
                _weighted_row_loss(losses.min(axis=1), labels, weights)
                for losses, labels in zip(slot["losses"], slot["labels"], strict=True)
            ]))
        anchor = min(anchor_scores, key=lambda item: (anchor_scores[item], item))
        anchors[target] = anchor
        slot = slots[target][anchor]
        pair_indices = _pair_indices_for_anchor(api, target, anchor)
        features = tuple(np.asarray(value) for value in slot["features"])
        losses = tuple(np.asarray(value) for value in slot["losses"])
        labels = tuple(np.asarray(value) for value in slot["labels"])
        for x, y, label in zip(features, losses, labels, strict=True):
            sample = np.asarray([weights[int(value)] for value in label], dtype=np.float64)
            sequences.append(LossSequence(x, y, sample))
        knn[target] = (
            pair_indices,
            fit_conditional_loss_knn(
                np.concatenate(features), np.concatenate(losses), neighbors=64
            ),
        )
        audit[str(target)] = {
            "anchor": anchor,
            "anchor_oof_oracle_loss": anchor_scores[anchor],
            "anchor_scores": {str(key): value for key, value in anchor_scores.items()},
            "static_pair_index": static[target],
            "fit_rows": int(sum(len(value) for value in features)),
        }
    return outer, weights, static, anchors, tuple(sequences), knn, audit, inner_hashes


def _relative(reference: float, candidate: float) -> float:
    if not math.isfinite(reference) or not math.isfinite(candidate) or reference <= 0:
        raise ValueError("invalid recurrent acquisition comparison")
    return (reference - candidate) / reference


def _validate_indexed_schedules(
    schedules: Mapping[str, object], expected_groups: set[str]
) -> dict[str, np.ndarray]:
    if set(schedules) != expected_groups:
        raise ValueError("indexed bilinear group roster changed")
    result = {}
    for group, value in schedules.items():
        array = np.asarray(value, dtype=np.int8)
        if array.ndim != 2 or array.shape[1] != NODE_COUNT or np.any((array < 0) | (array > 5)):
            raise ValueError("indexed bilinear schedule changed")
        result[group] = array
    return result


def run_recurrent_acquisition(
    data: Sequence[object],
    config: Mapping[str, Any],
    indexed_bilinear: Mapping[str, object],
    api,
) -> dict[str, Any]:
    parsed = validate_recurrent_config(config)
    records = tuple(api.canonical_records(data))
    expected_groups = {record.group_id for record in records}
    indexed = _validate_indexed_schedules(indexed_bilinear, expected_groups)
    classes = tuple(api.class_codes)
    rows = api.decoder_rows(records, classes)
    ridge = float(parsed["decoder"]["ridge"])
    seeds = tuple(int(value) for value in parsed["method"]["initialization_seeds"])
    schedules = {name: {} for name in (
        "train_static", "round_robin", "sequential_knn", "indexed_bilinear_clock",
        "recurrent", "recurrent_reset", "fixed_anchor_oracle",
    )}
    cells, contexts, fold_audit = [], {}, {}
    decoder_hashes, inner_hashes, model_hashes, train_losses = {}, {}, {}, {}
    seed_disagreements = []
    for held in RUN_NAMES:
        outer, weights, static, anchors, sequences, knn, audit, inner = _prepare_fold(
            records, held, rows, classes, ridge, api
        )
        models = [
            fit_recurrent_loss_model(
                sequences,
                feature_dim=ANCHOR_FEATURE_DIM,
                hidden_size=int(parsed["method"]["hidden_size"]),
                seed=seed,
                epochs=int(parsed["method"]["epochs"]),
                learning_rate=float(parsed["method"]["learning_rate"]),
                weight_decay=float(parsed["method"]["weight_decay"]),
                gradient_clip_norm=float(parsed["method"]["gradient_clip_norm"]),
            )
            for seed in seeds
        ]
        model_hashes[held] = {str(model.seed): model.model_sha256 for model in models}
        train_losses[held] = {str(model.seed): model.final_weighted_mse for model in models}
        inner_hashes[held] = inner
        fold_audit[held] = audit
        decoder = api.fit_decoder(outer, rows, classes, ridge)
        decoder_hashes[held] = api.model_sha(decoder)
        for record in (item for item in records if item.run_name == held):
            run = rows[record.group_id]
            cube = api.prediction_cube(decoder, run, classes)
            count = len(run.window_starts)
            static_schedule = np.repeat(
                np.asarray([static[target] for target in range(NODE_COUNT)], dtype=np.int8)[None],
                count, axis=0,
            )
            round_robin = np.repeat(
                (np.arange(count) % 6)[:, None], NODE_COUNT, axis=1
            ).astype(np.int8)
            pair_losses = np.stack([
                api.teacher_six_pair_row_losses(
                    cube[:, target, 1:], run.window_labels, classes
                )
                for target in range(NODE_COUNT)
            ], axis=1)
            recurrent = np.empty((count, NODE_COUNT), dtype=np.int8)
            reset = np.empty_like(recurrent)
            sequential = np.empty_like(recurrent)
            oracle = np.empty_like(recurrent)
            for target in range(NODE_COUNT):
                anchor = anchors[target]
                query = recurrent_anchor_features(record, target=target, anchor=anchor, api=api)
                recurrent_predictions = [
                    predict_recurrent_losses(model, query) for model in models
                ]
                reset_predictions = [
                    predict_recurrent_losses(model, query, reset_each_step=True)
                    for model in models
                ]
                pair_indices, knn_model = knn[target]
                recurrent[:, target] = pair_indices[np.argmin(
                    np.mean(recurrent_predictions, axis=0), axis=1
                )]
                reset[:, target] = pair_indices[np.argmin(
                    np.mean(reset_predictions, axis=0), axis=1
                )]
                predicted, _ = predict_conditional_losses(knn_model, query)
                sequential[:, target] = pair_indices[np.argmin(predicted, axis=1)]
                oracle[:, target] = pair_indices[
                    np.argmin(pair_losses[:, target, pair_indices], axis=1)
                ]
                seed_choices = np.stack([
                    pair_indices[np.argmin(value, axis=1)] for value in recurrent_predictions
                ])
                seed_disagreements.append(float(np.mean(seed_choices != seed_choices[0])))
            run_schedules = {
                "train_static": static_schedule,
                "round_robin": round_robin,
                "sequential_knn": sequential,
                "indexed_bilinear_clock": indexed[record.group_id],
                "recurrent": recurrent,
                "recurrent_reset": reset,
                "fixed_anchor_oracle": oracle,
            }
            if any(value.shape != (count, NODE_COUNT) for value in run_schedules.values()):
                raise ValueError("recurrent acquisition schedule denominator changed")
            for name, schedule in run_schedules.items():
                schedules[name][record.group_id] = schedule
            loss = _cell_losses(cube, run.window_labels, run_schedules, classes, weights, api)
            contexts[record.group_id] = (cube, run.window_labels, weights)
            cells.extend({
                "group": record.group_id, "fold": held, "target": target, "losses": values,
            } for target, values in loss.items())
    arms = (
        "local_history_only", "train_static", "round_robin", "sequential_knn",
        "indexed_bilinear_clock", "recurrent", "recurrent_reset", "fixed_anchor_oracle",
    )
    metrics = {arm: float(np.mean([cell["losses"][arm] for cell in cells])) for arm in arms}
    reference_roster = tuple(parsed["controls"]["whole_arms"])
    reference_arm = min(
        reference_roster, key=lambda arm: (metrics[arm], reference_roster.index(arm))
    )
    reference, candidate = metrics[reference_arm], metrics["recurrent"]
    candidate_gain = _relative(reference, candidate)
    oracle_gain = _relative(reference, metrics["fixed_anchor_oracle"])
    recovery = candidate_gain / oracle_gain if oracle_gain > 0 else 0.0
    denominator = reference - candidate
    reset_removed = (
        (metrics["recurrent_reset"] - candidate) / denominator if denominator > 0 else None
    )
    run_metrics = {
        group: {arm: float(np.mean([
            cell["losses"][arm] for cell in cells if cell["group"] == group
        ])) for arm in arms}
        for group in sorted(contexts)
    }
    fold_metrics = {
        fold: {arm: float(np.mean([
            cell["losses"][arm] for cell in cells if cell["fold"] == fold
        ])) for arm in arms}
        for fold in RUN_NAMES
    }
    run_wins = sum(row["recurrent"] < row[reference_arm] for row in run_metrics.values())
    fold_wins = sum(row["recurrent"] < row[reference_arm] for row in fold_metrics.values())
    cell_wins = sum(cell["losses"]["recurrent"] < cell["losses"][reference_arm] for cell in cells)
    changes = sum(np.count_nonzero(
        schedules["recurrent"][group] != schedules[reference_arm][group]
    ) for group in schedules["recurrent"])
    total = sum(value.size for value in schedules["recurrent"].values())
    shift_gains, shift_hashes = [], []
    for replicate in range(int(parsed["controls"]["schedule_shift_replicates"])):
        shifted, _ = shift_schedules(
            schedules["recurrent"], seed=int(parsed["controls"]["schedule_shift_seed"]) + replicate
        )
        values = []
        for group, indices in shifted.items():
            cube, labels, weights = contexts[group]
            loss = _cell_losses(cube, labels, {"shifted": indices}, classes, weights, api)
            values.extend(loss[target]["shifted"] for target in range(NODE_COUNT))
        shift_gains.append(_relative(reference, float(np.mean(values))))
        shift_hashes.append(_schedule_sha256(shifted))
    shift_p95 = float(np.percentile(shift_gains, 95, method="linear"))
    gate = parsed["gate"]
    checks = {
        "oracle_gain_ge_3pct": oracle_gain >= gate["minimum_oracle_relative_gain"],
        "candidate_gain_ge_3pct": candidate_gain >= gate["minimum_candidate_relative_gain"],
        "run_wins_ge_9of12": run_wins >= gate["minimum_run_wins"],
        "fold_wins_ge_5of6": fold_wins >= gate["minimum_fold_wins"],
        "cell_wins_ge_36of60": cell_wins >= gate["minimum_cell_wins"],
        "oracle_headroom_recovery_ge_20pct": recovery >= gate["minimum_oracle_headroom_recovery"],
        "action_change_ge_10pct": changes / total >= gate["minimum_action_change_fraction"],
        "recurrent_removed_gain_ge_10pct": (
            reset_removed is not None and reset_removed >= gate["minimum_recurrent_removed_gain"]
        ),
        "gain_over_shift_p95_ge_1pct": (
            candidate_gain - shift_p95 >= gate["minimum_gain_over_shift_p95"]
        ),
    }
    passed = all(checks.values())
    return {
        "schema": "autorole.opportunity_recurrent_acquisition_result.v1",
        "task_id": parsed["task_id"],
        "decision": parsed["decision"]["pass" if passed else "fail"],
        "checks": checks,
        "metrics_by_arm": metrics,
        "reference_arm": reference_arm,
        "metrics": {
            "candidate_relative_gain": candidate_gain,
            "fixed_anchor_oracle_relative_gain": oracle_gain,
            "oracle_headroom_recovery": recovery,
            "recurrent_removed_gain": reset_removed,
            "action_change_from_reference_fraction": changes / total,
            "schedule_shift_gain_p95": shift_p95,
            "gain_over_schedule_shift_p95": candidate_gain - shift_p95,
            "ensemble_seed_choice_disagreement": float(np.mean(seed_disagreements)),
        },
        "counts": {
            "outer_folds": 6, "subject_runs": 12,
            "correlated_subject_run_target_cells": 60,
            "run_wins": run_wins, "fold_wins": fold_wins, "cell_wins": cell_wins,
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
        "schedule_sha256": {name: _schedule_sha256(groups) for name, groups in schedules.items()},
        "schedule_shift": {"gains": shift_gains, "schedule_sha256": shift_hashes},
        "hashes": {
            "input_trace_sha256": api.input_sha(records),
            "outer_decoders": decoder_hashes, "inner_decoders": inner_hashes,
            "recurrent_models": model_hashes,
        },
        "training": {"final_weighted_mse": train_losses},
        "information_boundary": {
            "candidate_input": parsed["method"]["input"],
            "forbidden_input": parsed["method"]["forbidden_input"],
            "current_anchor_is_paid_before_second_action": True,
            "labels_used_only_for_nested_oof_training_targets_and_evaluation": True,
            "recurrent_state_reset_each_subject_run_and_target": True,
            "indexed_bilinear_is_one_whole_schedule": True,
            "s3_or_s4_opened": False,
            "second_round_network_latency_admitted": False,
            "hardware": False,
        },
    }


__all__ = [
    "load_recurrent_config", "recurrent_anchor_features", "run_recurrent_acquisition",
    "validate_recurrent_config",
]
