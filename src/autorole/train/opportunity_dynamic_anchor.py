"""Causal-global first-anchor risk diagnostic over nested OPPORTUNITY rows."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from autorole.train.opportunity_dynamic_anchor_model import (
    AnchorRiskSequence,
    fit_anchor_risk_model,
    predict_anchor_risks,
)
from autorole.train.opportunity_sequential_acquisition import (
    CHANNEL_COUNT,
    HISTORY_STEPS,
    NODE_COUNT,
    RUN_NAMES,
    SUMMARY_DIM,
    _cell_losses,
    _pair_indices_for_anchor,
    _schedule_sha256,
    _weighted_row_loss,
    shift_schedules,
)


GLOBAL_FEATURE_DIM = SUMMARY_DIM * NODE_COUNT + NODE_COUNT + 2
FIXED_ARMS = (
    "train_oof_best_anchor", "fixed_offset_1", "fixed_offset_2",
    "fixed_offset_3", "fixed_offset_4",
)


def _exact(value: object, keys: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f"{name} keys changed")
    return value


def validate_dynamic_anchor_config(value: Mapping[str, Any]) -> dict[str, Any]:
    root = _exact(
        value,
        {
            "schema", "task_id", "source", "historical_core", "prior_evidence",
            "decoder", "method", "controls", "gate", "decision",
            "information_boundary", "primary_sources",
        },
        "dynamic-anchor config",
    )
    if (
        root["schema"] != "autorole.opportunity_causal_global_dynamic_anchor.v1"
        or root["task_id"] != "opportunity-causal-global-dynamic-anchor-ceiling-v1"
    ):
        raise ValueError("dynamic-anchor identity changed")
    if root["source"] != {
        "dataset": "uci_opportunity_upper_body_imu",
        "archive_sha256": "3df913b5e5a987d309596350385087737784c9d4b811389536eb3a9bcaf6f1d0",
        "allowed_subjects": [1, 2], "forbidden_subjects": [3, 4],
        "label": "ML_Both_Arms",
    }:
        raise ValueError("dynamic-anchor source boundary changed")
    if root["historical_core"] != {
        "commit": "2f7fe6c5fd57dd9f52201271a63acc921f9ca286",
        "decoder_config_path": "configs/experiments/opportunity_pair_interaction_gate_v3.yaml",
        "decoder_config_sha256": "6c4eae979b02273c0d0d9855c9bfbfc143b2a0dfc25bfba14a5be0cf07b03775",
        "input_trace_sha256": "171ae18c7a93133adb23761e6f215daf687f6f54ffd591a54fa9f51f30ca2908",
    }:
        raise ValueError("dynamic-anchor historical core changed")
    if root["prior_evidence"] != {
        "sequential_path": "outputs/p1r_opportunity/opportunity_sequential_anchor_acquisition_v1.json",
        "sequential_sha256": "496707e00d0e3341203ecbec2dab324eb42582fb3c791696ccb103c7eee6457e",
        "recurrent_path": "outputs/p1r_opportunity/opportunity_recurrent_acquisition_conditioned_loss_v1.json",
        "recurrent_sha256": "98dc938e1c958096f19a0928259372139cbb0bd33865d485b206e37408a939d4",
    }:
        raise ValueError("dynamic-anchor prior evidence changed")
    if root["decoder"] != {
        "history_steps": 32, "current_reporter_steps": 64, "stride_steps": 64,
        "selected_reporters": 2, "ridge": 0.001,
    }:
        raise ValueError("dynamic-anchor decoder changed")
    if root["method"] != {
        "type": "causal_global_budget_two_risk_to_go_gru",
        "outer_folds": list(RUN_NAMES),
        "training_target": "nested_oof_anchor_constrained_privileged_partner_loss",
        "hidden_size": 16, "initialization_seeds": [9901, 9919, 9931],
        "epochs": 40, "learning_rate": 0.003, "weight_decay": 0.0001,
        "gradient_clip_norm": 1.0,
        "ensemble": "mean_predicted_risk_then_argmin",
        "sequence_reset": "each_subject_run_and_target",
        "sequence_weighting": "equal_subject_run_target_then_class_balanced",
        "input": [
            "all_nodes_prior_32_step_summaries", "public_target_identity",
            "public_normalized_window_phase",
        ],
        "forbidden_input": [
            "any_current_reporter_value_before_anchor_selection", "current_label",
            "future", "held_outer_run_training_rows", "subjects_3_4", "packet_outcome",
        ],
        "first_action": "choose_one_of_four_reporter_anchors",
        "diagnostic_second_action": "privileged_current_label_best_partner_for_chosen_anchor",
    }:
        raise ValueError("dynamic-anchor method or information cut changed")
    if root["controls"] != {
        "whole_fixed_anchor_arms": list(FIXED_ARMS),
        "diagnostic": "unrestricted_current_label_pair_oracle",
        "ablations": ["recurrent_reset_each_window", "within_run_anchor_schedule_shift"],
        "schedule_shift_seed": 271, "schedule_shift_replicates": 128,
    }:
        raise ValueError("dynamic-anchor controls changed")
    if root["gate"] != {
        "minimum_unrestricted_oracle_relative_gain": 0.05,
        "minimum_candidate_relative_gain": 0.05,
        "minimum_run_wins": 9, "total_runs": 12,
        "minimum_fold_wins": 5, "total_folds": 6,
        "minimum_cell_wins": 36, "total_cells": 60,
        "minimum_oracle_headroom_recovery": 0.20,
        "minimum_anchor_change_fraction": 0.10,
        "minimum_gain_over_shift_p95": 0.01,
    }:
        raise ValueError("dynamic-anchor gate changed")
    if root["decision"] != {
        "pass": "OPEN_BRIG_TWO_STAGE_LEGAL_ACQUISITION_PILOT",
        "fail": "PIVOT_NATIVE_MISSINGNESS_FAULT_CEILING",
        "scope": "causal_global_first_action_diagnostic_privileged_second_action_not_admission_eligible",
    }:
        raise ValueError("dynamic-anchor decision changed")
    if root["information_boundary"] != {
        "causal_global_union": True, "causal_global_telemetry_accounted": False,
        "privileged_partner_oracle": True, "admission_eligible": False,
        "acquisition_does_not_change_recorded_signal": True,
        "fixed_controls_are_whole_schedules": True, "deployment_claim": False,
        "forbidden": [
            "s3", "s4", "held_run_fit", "current_value_before_first_action",
            "label_at_first_action", "future", "network_admission", "Q7",
            "hardware", "BLE", "energy", "deployment_claim",
        ],
    }:
        raise ValueError("dynamic-anchor boundary changed")
    if root["primary_sources"] != [
        "https://arxiv.org/abs/2608.02305",
        "https://proceedings.mlr.press/v235/valancius24a.html",
        "https://arxiv.org/abs/2312.01530",
    ]:
        raise ValueError("dynamic-anchor sources changed")
    return dict(root)


def load_dynamic_anchor_config(path: str | Path) -> tuple[dict[str, Any], bytes]:
    raw = Path(path).read_bytes()
    value = yaml.safe_load(raw)
    if not isinstance(value, Mapping):
        raise ValueError("dynamic-anchor config must be a mapping")
    return validate_dynamic_anchor_config(value), raw


def candidate_anchors(target: int) -> np.ndarray:
    if isinstance(target, bool) or not 0 <= int(target) < NODE_COUNT:
        raise ValueError("invalid dynamic-anchor target")
    return np.asarray([node for node in range(NODE_COUNT) if node != int(target)], dtype=np.int8)


def global_prior_features(record, *, target: int, api) -> np.ndarray:
    if isinstance(target, bool) or not 0 <= int(target) < NODE_COUNT:
        raise ValueError("invalid dynamic-anchor target")
    starts = tuple(api.window_starts_for_run(len(record.values)))
    result = np.empty((len(starts), GLOBAL_FEATURE_DIM), dtype=np.float64)
    target_id = np.eye(NODE_COUNT, dtype=np.float64)[int(target)]
    for index, start in enumerate(starts):
        histories = [
            api.summarize_segment(
                record.values[start - HISTORY_STEPS : start, node],
                record.mask[start - HISTORY_STEPS : start, node],
            )
            for node in range(NODE_COUNT)
        ]
        phase = index / max(1, len(starts) - 1)
        result[index] = np.concatenate((*histories, target_id, (phase, phase * phase)))
    if result.shape[1] != GLOBAL_FEATURE_DIM or not np.all(np.isfinite(result)):
        raise ValueError("dynamic-anchor feature construction failed")
    return result


def _oracle_pairs_for_anchors(pair_losses, anchors, api) -> np.ndarray:
    losses = np.asarray(pair_losses, dtype=np.float64)
    chosen = np.asarray(anchors, dtype=np.int8)
    if (
        losses.ndim != 3 or losses.shape[1:] != (NODE_COUNT, 6)
        or chosen.shape != losses.shape[:2] or not np.all(np.isfinite(losses))
    ):
        raise ValueError("invalid dynamic-anchor oracle join")
    result = np.empty(chosen.shape, dtype=np.int8)
    for target in range(NODE_COUNT):
        allowed_anchors = candidate_anchors(target)
        if not np.all(np.isin(chosen[:, target], allowed_anchors)):
            raise ValueError("selected reporter anchor is invalid for target")
        for anchor in allowed_anchors:
            rows = np.flatnonzero(chosen[:, target] == anchor)
            if not len(rows):
                continue
            pair_indices = _pair_indices_for_anchor(api, target, int(anchor))
            local = losses[rows, target][:, pair_indices]
            result[rows, target] = pair_indices[np.argmin(local, axis=1)]
    return result


def _relative(reference: float, candidate: float) -> float:
    if not math.isfinite(reference) or not math.isfinite(candidate) or reference <= 0:
        raise ValueError("invalid dynamic-anchor comparison")
    return (reference - candidate) / reference


def _prepare_fold(records, held, rows, classes, ridge, api):
    outer = tuple(record for record in records if record.run_name != held)
    _, _, weights, historical_inner = api.train_outer_bidders(
        outer, held, rows, classes, ridge
    )
    group_scores = {
        target: {int(anchor): {} for anchor in candidate_anchors(target)}
        for target in range(NODE_COUNT)
    }
    sequences, inner_hashes = [], {}
    for teacher in RUN_NAMES:
        if teacher == held:
            continue
        decoder = api.fit_decoder(
            tuple(record for record in outer if record.run_name != teacher),
            rows, classes, ridge,
        )
        inner_hashes[teacher] = api.model_sha(decoder)
        for record in sorted(
            (item for item in outer if item.run_name == teacher), key=lambda item: item.subject
        ):
            run = rows[record.group_id]
            cube = api.prediction_cube(decoder, run, classes)
            sample_weights = np.asarray(
                [weights[int(label)] for label in run.window_labels], dtype=np.float64
            )
            sample_weights /= sample_weights.sum()
            for target in range(NODE_COUNT):
                pair_losses = api.teacher_six_pair_row_losses(
                    cube[:, target, 1:], run.window_labels, classes
                )
                anchor_risks = np.stack([
                    pair_losses[:, _pair_indices_for_anchor(api, target, int(anchor))].min(axis=1)
                    for anchor in candidate_anchors(target)
                ], axis=1)
                sequences.append(AnchorRiskSequence(
                    global_prior_features(record, target=target, api=api),
                    anchor_risks, sample_weights,
                ))
                for column, anchor in enumerate(candidate_anchors(target)):
                    group_scores[target][int(anchor)][record.group_id] = _weighted_row_loss(
                        anchor_risks[:, column], run.window_labels, weights
                    )
    if inner_hashes != historical_inner:
        raise ValueError("dynamic-anchor nested decoder hashes changed")
    fixed, audit = {}, {}
    for target in range(NODE_COUNT):
        scores = {
            anchor: float(np.mean(list(values.values())))
            for anchor, values in group_scores[target].items()
        }
        fixed[target] = min(scores, key=lambda anchor: (scores[anchor], anchor))
        audit[str(target)] = {
            "train_oof_best_anchor": fixed[target],
            "anchor_privileged_partner_scores": {str(key): value for key, value in scores.items()},
        }
    return outer, weights, fixed, tuple(sequences), audit, inner_hashes


def run_dynamic_anchor(data: Sequence[object], config: Mapping[str, Any], api) -> dict[str, Any]:
    parsed = validate_dynamic_anchor_config(config)
    records = tuple(api.canonical_records(data))
    classes = tuple(api.class_codes)
    rows = api.decoder_rows(records, classes)
    ridge = float(parsed["decoder"]["ridge"])
    seeds = tuple(int(value) for value in parsed["method"]["initialization_seeds"])
    arm_names = (*FIXED_ARMS, "causal_global_dynamic_anchor", "recurrent_reset", "unrestricted_oracle")
    schedules = {name: {} for name in arm_names}
    anchor_schedules = {name: {} for name in (*FIXED_ARMS, "causal_global_dynamic_anchor", "recurrent_reset")}
    cells, contexts, fold_audit = [], {}, {}
    decoder_hashes, inner_hashes, model_hashes, train_losses = {}, {}, {}, {}
    seed_disagreements = []
    recipe = parsed["method"]
    for held in RUN_NAMES:
        outer, weights, fixed, sequences, audit, inner = _prepare_fold(
            records, held, rows, classes, ridge, api
        )
        models = [
            fit_anchor_risk_model(
                sequences, feature_dim=GLOBAL_FEATURE_DIM,
                hidden_size=int(recipe["hidden_size"]), seed=seed,
                epochs=int(recipe["epochs"]), learning_rate=float(recipe["learning_rate"]),
                weight_decay=float(recipe["weight_decay"]),
                gradient_clip_norm=float(recipe["gradient_clip_norm"]),
            )
            for seed in seeds
        ]
        model_hashes[held] = {str(model.seed): model.model_sha256 for model in models}
        train_losses[held] = {str(model.seed): model.final_weighted_mse for model in models}
        fold_audit[held], inner_hashes[held] = audit, inner
        decoder = api.fit_decoder(outer, rows, classes, ridge)
        decoder_hashes[held] = api.model_sha(decoder)
        for record in (item for item in records if item.run_name == held):
            run = rows[record.group_id]
            cube = api.prediction_cube(decoder, run, classes)
            count = len(run.window_starts)
            pair_losses = np.stack([
                api.teacher_six_pair_row_losses(cube[:, target, 1:], run.window_labels, classes)
                for target in range(NODE_COUNT)
            ], axis=1)
            dynamic = np.empty((count, NODE_COUNT), dtype=np.int8)
            reset = np.empty_like(dynamic)
            for target in range(NODE_COUNT):
                features = global_prior_features(record, target=target, api=api)
                candidates = candidate_anchors(target)
                predictions = [predict_anchor_risks(model, features) for model in models]
                resets = [
                    predict_anchor_risks(model, features, reset_each_step=True) for model in models
                ]
                dynamic[:, target] = candidates[np.argmin(np.mean(predictions, axis=0), axis=1)]
                reset[:, target] = candidates[np.argmin(np.mean(resets, axis=0), axis=1)]
                choices = np.stack([candidates[np.argmin(value, axis=1)] for value in predictions])
                seed_disagreements.append(float(np.mean(choices != choices[0])))
            anchors = {
                "train_oof_best_anchor": np.repeat(
                    np.asarray([fixed[target] for target in range(NODE_COUNT)], dtype=np.int8)[None],
                    count, axis=0,
                ),
                **{
                    f"fixed_offset_{offset}": np.repeat(
                        np.asarray([(target + offset) % NODE_COUNT for target in range(NODE_COUNT)], dtype=np.int8)[None],
                        count, axis=0,
                    )
                    for offset in range(1, NODE_COUNT)
                },
                "causal_global_dynamic_anchor": dynamic,
                "recurrent_reset": reset,
            }
            run_schedules = {
                name: _oracle_pairs_for_anchors(pair_losses, value, api)
                for name, value in anchors.items()
            }
            run_schedules["unrestricted_oracle"] = np.argmin(pair_losses, axis=2).astype(np.int8)
            for name, schedule in run_schedules.items():
                schedules[name][record.group_id] = schedule
            for name, schedule in anchors.items():
                anchor_schedules[name][record.group_id] = schedule
            loss = _cell_losses(cube, run.window_labels, run_schedules, classes, weights, api)
            contexts[record.group_id] = (cube, run.window_labels, weights, pair_losses)
            cells.extend({
                "group": record.group_id, "fold": held, "target": target, "losses": values,
            } for target, values in loss.items())
    arms = ("local_history_only", *arm_names)
    metrics = {arm: float(np.mean([cell["losses"][arm] for cell in cells])) for arm in arms}
    reference_arm = min(FIXED_ARMS, key=lambda arm: (metrics[arm], FIXED_ARMS.index(arm)))
    reference, candidate = metrics[reference_arm], metrics["causal_global_dynamic_anchor"]
    candidate_gain = _relative(reference, candidate)
    oracle_gain = _relative(reference, metrics["unrestricted_oracle"])
    recovery = candidate_gain / oracle_gain if oracle_gain > 0 else 0.0
    removed = (
        (metrics["recurrent_reset"] - candidate) / (reference - candidate)
        if reference > candidate else None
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
    dynamic_anchors = anchor_schedules["causal_global_dynamic_anchor"]
    changes = sum(np.count_nonzero(
        dynamic_anchors[group] != anchor_schedules["train_oof_best_anchor"][group]
    ) for group in dynamic_anchors)
    total = sum(value.size for value in dynamic_anchors.values())
    shift_gains, shift_hashes = [], []
    for replicate in range(int(parsed["controls"]["schedule_shift_replicates"])):
        shifted, _ = shift_schedules(
            dynamic_anchors, seed=int(parsed["controls"]["schedule_shift_seed"]) + replicate
        )
        values = []
        for group, selected_anchors in shifted.items():
            cube, labels, weights, pair_losses = contexts[group]
            pair_schedule = _oracle_pairs_for_anchors(pair_losses, selected_anchors, api)
            loss = _cell_losses(cube, labels, {"shifted": pair_schedule}, classes, weights, api)
            values.extend(loss[target]["shifted"] for target in range(NODE_COUNT))
        shift_gains.append(_relative(reference, float(np.mean(values))))
        shift_hashes.append(_schedule_sha256(shifted))
    shift_p95 = float(np.percentile(shift_gains, 95, method="linear"))
    run_wins = sum(row["causal_global_dynamic_anchor"] < row[reference_arm] for row in run_metrics.values())
    fold_wins = sum(row["causal_global_dynamic_anchor"] < row[reference_arm] for row in fold_metrics.values())
    cell_wins = sum(
        cell["losses"]["causal_global_dynamic_anchor"] < cell["losses"][reference_arm]
        for cell in cells
    )
    gate = parsed["gate"]
    checks = {
        "unrestricted_oracle_gain_ge_5pct": oracle_gain >= gate["minimum_unrestricted_oracle_relative_gain"],
        "candidate_gain_ge_5pct": candidate_gain >= gate["minimum_candidate_relative_gain"],
        "run_wins_ge_9of12": run_wins >= gate["minimum_run_wins"],
        "fold_wins_ge_5of6": fold_wins >= gate["minimum_fold_wins"],
        "cell_wins_ge_36of60": cell_wins >= gate["minimum_cell_wins"],
        "oracle_headroom_recovery_ge_20pct": recovery >= gate["minimum_oracle_headroom_recovery"],
        "anchor_change_ge_10pct": changes / total >= gate["minimum_anchor_change_fraction"],
        "gain_over_shift_p95_ge_1pct": candidate_gain - shift_p95 >= gate["minimum_gain_over_shift_p95"],
    }
    return {
        "schema": "autorole.opportunity_causal_global_dynamic_anchor_result.v1",
        "task_id": parsed["task_id"],
        "decision": parsed["decision"]["pass" if all(checks.values()) else "fail"],
        "checks": checks, "metrics_by_arm": metrics, "reference_arm": reference_arm,
        "metrics": {
            "candidate_relative_gain": candidate_gain,
            "unrestricted_oracle_relative_gain": oracle_gain,
            "oracle_headroom_recovery": recovery,
            "recurrent_removed_gain": removed,
            "anchor_change_from_train_fixed_fraction": changes / total,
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
        "cell_metrics": cells, "run_metrics": run_metrics, "fold_metrics": fold_metrics,
        "fold_train_audit": fold_audit,
        "anchor_indices": {
            name: {group: values.tolist() for group, values in groups.items()}
            for name, groups in anchor_schedules.items()
        },
        "pair_indices": {
            name: {group: values.tolist() for group, values in groups.items()}
            for name, groups in schedules.items()
        },
        "anchor_schedule_sha256": {
            name: _schedule_sha256(groups) for name, groups in anchor_schedules.items()
        },
        "pair_schedule_sha256": {
            name: _schedule_sha256(groups) for name, groups in schedules.items()
        },
        "schedule_shift": {"gains": shift_gains, "anchor_schedule_sha256": shift_hashes},
        "hashes": {
            "input_trace_sha256": api.input_sha(records),
            "outer_decoders": decoder_hashes, "inner_decoders": inner_hashes,
            "risk_models": model_hashes,
        },
        "training": {"final_weighted_mse": train_losses},
        "information_boundary": {
            "first_action_input": parsed["method"]["input"],
            "first_action_forbidden_input": parsed["method"]["forbidden_input"],
            "causal_global_union": True, "telemetry_accounted": False,
            "privileged_partner_oracle": True, "admission_eligible": False,
            "s3_or_s4_opened": False, "network_latency_admitted": False,
            "hardware": False,
        },
    }


__all__ = [
    "FIXED_ARMS", "GLOBAL_FEATURE_DIM", "candidate_anchors", "global_prior_features",
    "load_dynamic_anchor_config", "run_dynamic_anchor", "validate_dynamic_anchor_config",
]
