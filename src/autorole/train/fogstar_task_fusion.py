"""Fit-only outer-subject task-fusion headroom for FoG-STAR."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)
from autorole.train.fogstar_event_opportunity import _threshold
from autorole.train.fogstar_expert_correctness import fit_subject_windows
from autorole.train.fogstar_expert_correctness_metrics import (
    fit_stable_ridge_logistic, macro_error, paired_subject_interval,
)
from autorole.train.fogstar_paid_router import _round_robin_actions


SCHEMA = "autorole.fogstar-direct-task-fusion-headroom-pilot.v1"
PARENT_SHA256 = "bdebb338cb0f60ac1baa5a6acee035070dce17e19acc080a989eb7adf98561e5"
PRIOR_RAW_SHA256 = "522f4bea3731779e2795f536c48bc7e17740aea5b38241e4bb68016c52d39548"


def validate_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        "schema", "task_id", "purpose", "source", "parent", "prior_evidence",
        "evaluation", "arms", "controls", "work", "gate", "boundaries", "output_json",
    }:
        raise ValueError("FoG-STAR task-fusion document changed")
    if value["schema"] != SCHEMA or value["task_id"] != (
        "fogstar-fit-only-direct-task-fusion-headroom-v1"
    ) or not isinstance(value["purpose"], str):
        raise ValueError("FoG-STAR task-fusion identity changed")
    if value["source"] != {
        "dataset_id": "fog_star", "sensor_file": "_downloads/sensor_data.csv",
        "sensor_sha256": "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477",
        "expected_rows": 329027, "nodes": list(NODE_NAMES),
    }:
        raise ValueError("FoG-STAR task-fusion source changed")
    if value["parent"] != {
        "config_path": "configs/tasks/fogstar_paid_router_pilot.yaml",
        "config_sha256": PARENT_SHA256,
        "unchanged_window_feature_and_availability_recipe": True,
        "solver": {
            "family": "damped_newton_armijo_backtracking",
            "objective": "equal_subject_weighted_ridge_logistic", "ridge": 1.0,
            "armijo": 1e-4, "minimum_step": 2.0 ** -30,
            "maximum_iterations": 40, "convergence_tolerance": 1e-8,
            "probability_clip": [1e-6, 0.999999],
        },
    }:
        raise ValueError("FoG-STAR task-fusion parent changed")
    if value["prior_evidence"] != {
        "evidence_id": "autorole-p1r-fogstar-outer-subject-ova-router-20260902",
        "raw_result": "outputs/p1r_fogstar/fogstar_outer_subject_ova_router_pilot_v1.json",
        "raw_sha256": PRIOR_RAW_SHA256,
        "rejected_family": "expert_specific_correctness_routing_of_frozen_single_node_detector",
    }:
        raise ValueError("FoG-STAR task-fusion prior evidence changed")
    if value["evaluation"] != {
        "subjects": list(FIT_SUBJECTS), "method": "strict_outer_subject_loso",
        "outer_folds": 11, "tune_subjects_used": False, "test_subjects_used": False,
        "threshold_fit": "outer_train_subject_balanced_macro_error_on_fitted_predictions",
        "threshold_grid": [0.05, 0.95, 0.01],
        "primary_metric": "subject_balanced_macro_error_all_11_subjects",
        "paired_interval": "subject_level_student_t_95_df10",
        "onset_denominator": "all_and_only_8_predeclared_event_bearing_fit_subjects",
        "zero_positive_subjects_retained_for_primary_metrics": [8, 6, 18],
    }:
        raise ValueError("FoG-STAR task-fusion evaluation changed")
    expected_arms = {
        "fixed_single_node_rich": {
            "count": 4, "input": "own_rich_features_plus_own_availability",
            "model": "node_specific_ridge_logistic",
        },
        "round_robin_single_node_rich": {"input": "current_public_segment_position"},
        "train_ranked_availability_single_node_rich": {
            "input": "current_availability_and_outer_train_fixed_node_ranking",
        },
        "train_selected_whole_control": {
            "selection": "lowest_outer_train_macro_error_whole_control",
        },
        "available_probability_mean": {
            "input": "four_node_specific_rich_probabilities_and_availability",
            "admission_eligible": False,
        },
        "all_node_low_rate_direct": {
            "input": "concatenated_four_node_low_rate_features_and_availability",
            "model": "ridge_logistic_linear_probe",
            "admission_eligible": False,
        },
        "all_node_rich_direct": {
            "input": "concatenated_four_node_rich_features_and_availability",
            "model": "ridge_logistic_linear_probe",
            "admission_eligible": False,
        },
    }
    if value["arms"] != expected_arms or value["controls"] != {
        "conservative_reference": (
            "lowest_outer_oof_macro_error_whole_single_node_or_schedule_arm"
        ),
        "no_per_subject_or_metric_stitching": True,
        "all_models_use_same_labels_weighting_solver_and_threshold_grid": True,
        "all_node_sensing_identical": True,
    }:
        raise ValueError("FoG-STAR task-fusion arms or controls changed")
    if value["work"] != {
        "low_rate_scalar_encoding_bytes": 4, "rich_scalar_encoding_bytes": 4,
        "probability_encoding_bytes": 2, "availability_encoding_bytes_per_node": 1,
        "accounting": "analytic_scalars_bytes_and_macs_not_energy_or_measured_latency",
    }:
        raise ValueError("FoG-STAR task-fusion work recipe changed")
    if value["gate"] != {
        "minimum_relative_macro_error_gain": 0.10, "minimum_subject_wins": 8,
        "require_paired_macro_error_interval_lower_above_zero": True,
        "maximum_brier_increase": 0.02,
        "maximum_event_bearing_onset_delay_increase_seconds": 0.50,
        "maximum_false_alarms_per_non_fog_minute_increase": 0.10,
        "if_low_rate_passes": "open_task_aware_quantized_distributed_code_pilot",
        "if_only_rich_or_mean_passes": "open_rich_to_tiny_complementary_code_pilot",
        "if_all_fail": "close_linear_task_fusion_and_research_nonlinear_or_source_pivot",
    }:
        raise ValueError("FoG-STAR task-fusion gate changed")
    if value["boundaries"] != {
        "fit_subjects_only": True, "nonfit_outcomes_decoded_by_runner": False,
        "all_fogstar_nonfit_outcomes_already_consumed": True,
        "no_fresh_fogstar_confirmation_claim": True,
        "fusion_arms_admission_eligible": False,
        "communication_bytes_are_analytic_not_measured": True,
        "measured_energy_or_latency": False, "clinical_claim": False,
        "role_claim": False, "spatial_deployment_claim": False,
        "simulator_firmware_or_hardware_used": False,
    } or value["output_json"] != (
        "outputs/p1r_fogstar/fogstar_direct_task_fusion_pilot_v1.json"
    ):
        raise ValueError("FoG-STAR task-fusion boundary or output changed")
    return value


def load_config_text(text: str) -> dict[str, Any]:
    return validate_config(yaml.safe_load(text))


def load_config(path: str | Path) -> dict[str, Any]:
    return load_config_text(Path(path).read_text(encoding="utf-8"))


def _features(windows: FogStarWindows) -> dict[str, np.ndarray]:
    availability = windows.available.astype(np.float32)
    result = {
        f"fixed_rich_{NODE_NAMES[node]}": np.concatenate((
            windows.features[:, node], availability[:, node, None],
        ), axis=1)
        for node in range(len(NODE_NAMES))
    }
    result["all_node_low_rate_direct"] = np.concatenate((
        windows.router_features.reshape(len(windows.labels), -1), availability,
    ), axis=1)
    result["all_node_rich_direct"] = np.concatenate((
        windows.features.reshape(len(windows.labels), -1), availability,
    ), axis=1)
    return result


def _fit(
    features: np.ndarray, windows: FogStarWindows, rows: np.ndarray,
    config: Mapping[str, Any],
) -> Any:
    solver = config["parent"]["solver"]
    return fit_stable_ridge_logistic(
        features[rows], windows.labels[rows], windows.subjects[rows],
        ridge=float(solver["ridge"]), maximum_iterations=int(solver["maximum_iterations"]),
        tolerance=float(solver["convergence_tolerance"]), armijo=float(solver["armijo"]),
        minimum_step=float(solver["minimum_step"]),
    )


def _predict(model: Any, features: np.ndarray, config: Mapping[str, Any]) -> np.ndarray:
    return model.predict(
        features, tuple(float(value) for value in config["parent"]["solver"]["probability_clip"]),
    )


def _model_sha256(model: Any) -> str:
    digest = hashlib.sha256()
    for value in (model.mean, model.scale, model.coefficients):
        digest.update(np.asarray(value, dtype="<f8").tobytes())
    return digest.hexdigest()


def _available_mean(
    probabilities: np.ndarray, available: np.ndarray, ranking: tuple[int, ...],
) -> np.ndarray:
    values = np.empty(len(probabilities), dtype=np.float64)
    for row in range(len(values)):
        nodes = np.flatnonzero(available[row])
        values[row] = (
            float(np.mean(probabilities[row, nodes]))
            if len(nodes) else float(probabilities[row, ranking[0]])
        )
    return values


def _transition(
    labels: np.ndarray, decisions: np.ndarray, segments: np.ndarray,
) -> dict[str, Any]:
    false_alarm_starts = 0
    prior_segment: int | None = None
    prior_prediction = False
    prior_label = 0
    for label, decision, segment in zip(labels, decisions, segments, strict=True):
        if int(segment) != prior_segment:
            prior_prediction, prior_label = False, 0
        if label == 0 and decision and (not prior_prediction or prior_label != 0):
            false_alarm_starts += 1
        prior_prediction, prior_label, prior_segment = bool(decision), int(label), int(segment)
    delays: list[float] = []
    censored = 0
    for segment in np.unique(segments):
        indices = np.flatnonzero(segments == segment)
        segment_labels = labels[indices]
        onsets = np.flatnonzero(
            (segment_labels == 1)
            & np.concatenate((np.asarray([True]), segment_labels[:-1] == 0))
        )
        for onset in onsets:
            stop = int(onset)
            while stop < len(indices) and segment_labels[stop] == 1:
                stop += 1
            detected = np.flatnonzero(decisions[indices[int(onset):stop]])
            delays.append(float(detected[0] if len(detected) else stop - int(onset) + 1) * 0.5)
            censored += int(not len(detected))
    negative_minutes = float(np.count_nonzero(labels == 0) * 0.5 / 60.0)
    return {
        "fog_onsets": len(delays), "censored_onsets": censored,
        "mean_onset_delay_seconds_censored": float(np.mean(delays)) if delays else None,
        "false_alarm_starts": false_alarm_starts,
        "false_alarms_per_non_fog_minute": (
            false_alarm_starts / negative_minutes if negative_minutes else None
        ),
    }


def _score(
    name: str, windows: FogStarWindows, probabilities: np.ndarray,
    thresholds: np.ndarray, work: Mapping[str, Any], actions: np.ndarray | None = None,
) -> dict[str, Any]:
    if probabilities.shape != thresholds.shape or probabilities.shape != windows.labels.shape:
        raise ValueError("FoG-STAR task-fusion prediction roster changed")
    decisions = probabilities >= thresholds
    per_subject = []
    for subject in FIT_SUBJECTS:
        chosen = windows.subjects == subject
        transition = _transition(
            windows.labels[chosen], decisions[chosen], windows.segment_ids[chosen],
        )
        per_subject.append({
            "subject": subject, "windows": int(np.count_nonzero(chosen)),
            "positive_windows": int(np.count_nonzero(windows.labels[chosen])),
            "macro_error": macro_error(
                windows.labels[chosen], probabilities[chosen], windows.subjects[chosen],
                thresholds[chosen],
            ),
            "brier": float(np.mean(np.square(
                probabilities[chosen] - windows.labels[chosen]
            ))),
            "prediction_sha256": hashlib.sha256(
                np.asarray(probabilities[chosen], dtype="<f8").tobytes()
            ).hexdigest(),
            "threshold_sha256": hashlib.sha256(
                np.asarray(thresholds[chosen], dtype="<f8").tobytes()
            ).hexdigest(),
            **transition,
        })
    event_rows = [
        row["mean_onset_delay_seconds_censored"] for row in per_subject
        if row["positive_windows"] > 0
    ]
    false_alarm_rows = [row["false_alarms_per_non_fog_minute"] for row in per_subject]
    strata: dict[str, list[dict[str, Any]]] = {}
    for key, values in (("activity", windows.activities), ("severity", windows.severity)):
        strata[key] = []
        for value in np.unique(values):
            chosen = values == value
            strata[key].append({
                "value": int(value), "windows": int(np.count_nonzero(chosen)),
                "positive_windows": int(np.count_nonzero(windows.labels[chosen])),
                "macro_error": macro_error(
                    windows.labels[chosen], probabilities[chosen], windows.subjects[chosen],
                    thresholds[chosen],
                ),
                "brier": float(np.mean(np.square(
                    probabilities[chosen] - windows.labels[chosen]
                ))),
            })
    result = {
        "arm": name, "windows": len(probabilities),
        "subject_balanced_macro_error": float(np.mean([
            row["macro_error"] for row in per_subject
        ])),
        "subject_balanced_brier": float(np.mean([row["brier"] for row in per_subject])),
        "positive_miss_rate": float(np.mean(~decisions[windows.labels == 1])),
        "negative_false_positive_rate": float(np.mean(decisions[windows.labels == 0])),
        "event_bearing_subjects": [
            row["subject"] for row in per_subject if row["positive_windows"] > 0
        ],
        "event_bearing_subject_count": len(event_rows),
        "mean_onset_delay_seconds_censored": float(np.mean(event_rows)),
        "false_alarms_per_non_fog_minute": float(np.mean(false_alarm_rows)),
        "full_primary_subject_denominator": len(per_subject) == len(FIT_SUBJECTS),
        "prediction_sha256": hashlib.sha256(
            np.asarray(probabilities, dtype="<f8").tobytes()
        ).hexdigest(),
        "per_subject": per_subject, "strata": strata, "work": dict(work),
        "admission_eligible": False if name in {
            "available_probability_mean", "all_node_low_rate_direct",
            "all_node_rich_direct",
        } else True,
    }
    if actions is not None:
        adjacent = windows.segment_ids[1:] == windows.segment_ids[:-1]
        changed = (actions[1:] != actions[:-1]) & adjacent
        result.update({
            "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
            "action_changes": int(np.count_nonzero(changed)),
            "action_change_rate": float(np.mean(changed[adjacent])) if np.any(adjacent) else 0.0,
            "selected_unavailable_windows": int(np.count_nonzero(
                ~windows.available[np.arange(len(actions)), actions]
            )),
        })
    return result


def _work(count: int, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    nodes = len(NODE_NAMES)
    low, rich = len(ROUTER_FEATURE_NAMES), len(FEATURE_NAMES)
    encoding = config["work"]
    common = {
        "accounting": encoding["accounting"], "all_node_sensing_identical": True,
        "raw_sensor_values": count * nodes * 120 * 6,
    }
    single = {
        **common, "computed_feature_scalars": count * rich,
        "classifier_macs": count * (rich + 2), "cross_node_payload_bytes": 0,
    }
    return {
        "single": single,
        "mean": {
            **common, "computed_feature_scalars": count * nodes * rich,
            "classifier_macs": count * nodes * (rich + 2),
            "cross_node_payload_bytes": count * nodes * (
                int(encoding["probability_encoding_bytes"])
                + int(encoding["availability_encoding_bytes_per_node"])
            ),
        },
        "low": {
            **common, "computed_feature_scalars": count * nodes * low,
            "classifier_macs": count * (nodes * (low + 1) + 1),
            "cross_node_payload_bytes": count * nodes * (
                low * int(encoding["low_rate_scalar_encoding_bytes"])
                + int(encoding["availability_encoding_bytes_per_node"])
            ),
        },
        "rich": {
            **common, "computed_feature_scalars": count * nodes * rich,
            "classifier_macs": count * (nodes * (rich + 1) + 1),
            "cross_node_payload_bytes": count * nodes * (
                rich * int(encoding["rich_scalar_encoding_bytes"])
                + int(encoding["availability_encoding_bytes_per_node"])
            ),
        },
    }


def run_outer_subject_task_fusion(
    source_windows: FogStarWindows, config: Mapping[str, Any],
) -> dict[str, Any]:
    validate_config(dict(config))
    windows = fit_subject_windows(source_windows)
    feature_sets = _features(windows)
    count, nodes = len(windows.labels), len(NODE_NAMES)
    names = [
        *(f"fixed_rich_{name}" for name in NODE_NAMES),
        "round_robin_single_rich", "train_ranked_availability_single_rich",
        "train_selected_whole_control", "available_probability_mean",
        "all_node_low_rate_direct", "all_node_rich_direct",
    ]
    predictions = {name: np.full(count, np.nan) for name in names}
    thresholds = {name: np.full(count, np.nan) for name in names}
    action_names = names[:7]
    actions = {name: np.full(count, -1, dtype=np.int8) for name in action_names}
    grid = tuple(float(value) for value in config["evaluation"]["threshold_grid"])
    folds = []
    for held_subject in FIT_SUBJECTS:
        held = np.flatnonzero(windows.subjects == held_subject)
        train = np.flatnonzero(windows.subjects != held_subject)
        train_node = np.empty((len(train), nodes))
        held_node = np.empty((len(held), nodes))
        node_thresholds = np.empty(nodes)
        model_hashes: dict[str, str] = {}
        for node, node_name in enumerate(NODE_NAMES):
            name = f"fixed_rich_{node_name}"
            model = _fit(feature_sets[name], windows, train, config)
            train_node[:, node] = _predict(model, feature_sets[name][train], config)
            held_node[:, node] = _predict(model, feature_sets[name][held], config)
            node_thresholds[node], _ = _threshold(
                windows.labels[train], train_node[:, node], windows.subjects[train], grid,
            )
            predictions[name][held] = held_node[:, node]
            thresholds[name][held] = node_thresholds[node]
            actions[name][held] = node
            model_hashes[name] = _model_sha256(model)
        train_macro = {
            f"fixed_rich_{NODE_NAMES[node]}": macro_error(
                windows.labels[train], train_node[:, node], windows.subjects[train],
                np.full(len(train), node_thresholds[node]),
            ) for node in range(nodes)
        }
        ranking = tuple(sorted(
            range(nodes), key=lambda node: (train_macro[f"fixed_rich_{NODE_NAMES[node]}"], node)
        ))
        train_actions = {
            "round_robin_single_rich": _round_robin_actions(windows, train),
            "train_ranked_availability_single_rich": np.asarray([
                next((node for node in ranking if windows.available[row, node]), ranking[0])
                for row in train
            ], dtype=np.int8),
        }
        held_actions = {
            "round_robin_single_rich": _round_robin_actions(windows, held),
            "train_ranked_availability_single_rich": np.asarray([
                next((node for node in ranking if windows.available[row, node]), ranking[0])
                for row in held
            ], dtype=np.int8),
        }
        for name in train_actions:
            train_selected = train_node[np.arange(len(train)), train_actions[name]]
            train_selected_thresholds = node_thresholds[train_actions[name]]
            held_selected = held_node[np.arange(len(held)), held_actions[name]]
            held_selected_thresholds = node_thresholds[held_actions[name]]
            predictions[name][held], thresholds[name][held] = (
                held_selected, held_selected_thresholds
            )
            actions[name][held] = held_actions[name]
            train_macro[name] = macro_error(
                windows.labels[train], train_selected, windows.subjects[train],
                train_selected_thresholds,
            )
        selected_control = min(train_macro, key=lambda name: (train_macro[name], name))
        if selected_control.startswith("fixed_rich_"):
            selected_node = NODE_NAMES.index(selected_control.removeprefix("fixed_rich_"))
            selected_actions = np.full(len(held), selected_node, dtype=np.int8)
        else:
            selected_actions = held_actions[selected_control]
        actions["train_selected_whole_control"][held] = selected_actions
        predictions["train_selected_whole_control"][held] = held_node[
            np.arange(len(held)), selected_actions
        ]
        thresholds["train_selected_whole_control"][held] = node_thresholds[selected_actions]

        train_mean = _available_mean(train_node, windows.available[train], ranking)
        held_mean = _available_mean(held_node, windows.available[held], ranking)
        mean_threshold, _ = _threshold(
            windows.labels[train], train_mean, windows.subjects[train], grid,
        )
        predictions["available_probability_mean"][held] = held_mean
        thresholds["available_probability_mean"][held] = mean_threshold
        for name in ("all_node_low_rate_direct", "all_node_rich_direct"):
            model = _fit(feature_sets[name], windows, train, config)
            train_values = _predict(model, feature_sets[name][train], config)
            held_values = _predict(model, feature_sets[name][held], config)
            threshold, _ = _threshold(
                windows.labels[train], train_values, windows.subjects[train], grid,
            )
            predictions[name][held], thresholds[name][held] = held_values, threshold
            model_hashes[name] = _model_sha256(model)
        folds.append({
            "held_subject": held_subject, "train_subjects": [
                subject for subject in FIT_SUBJECTS if subject != held_subject
            ],
            "train_windows": len(train), "held_windows": len(held),
            "single_node_thresholds": {
                NODE_NAMES[node]: float(node_thresholds[node]) for node in range(nodes)
            },
            "train_control_macro_error": train_macro,
            "selected_whole_control": selected_control,
            "fit_node_ranking": [NODE_NAMES[node] for node in ranking],
            "available_mean_threshold": float(mean_threshold),
            "model_sha256": model_hashes,
        })
    if any(not np.all(np.isfinite(value)) for value in (*predictions.values(), *thresholds.values())):
        raise RuntimeError("FoG-STAR task-fusion outer predictions are incomplete")
    if any(np.any(value < 0) for value in actions.values()):
        raise RuntimeError("FoG-STAR task-fusion control actions are incomplete")
    work = _work(count, config)
    rows = []
    for name in names:
        kind = (
            "mean" if name == "available_probability_mean"
            else "low" if name == "all_node_low_rate_direct"
            else "rich" if name == "all_node_rich_direct" else "single"
        )
        rows.append(_score(
            name, windows, predictions[name], thresholds[name], work[kind],
            actions.get(name),
        ))
    by_name = {row["arm"]: row for row in rows}
    control_names = names[:7]
    reference_name = min(
        control_names,
        key=lambda name: (by_name[name]["subject_balanced_macro_error"], name),
    )
    reference = by_name[reference_name]

    def gate(name: str) -> dict[str, Any]:
        row = by_name[name]
        baseline = float(reference["subject_balanced_macro_error"])
        gain = (
            (baseline - float(row["subject_balanced_macro_error"])) / baseline
            if baseline > 0 else None
        )
        ref_subjects = {value["subject"]: value for value in reference["per_subject"]}
        wins = sum(
            value["macro_error"] < ref_subjects[value["subject"]]["macro_error"]
            for value in row["per_subject"]
        )
        interval = paired_subject_interval(reference, row, "macro_error", FIT_SUBJECTS)
        checks = {
            "minimum_macro_gain": gain is not None and gain >= (
                config["gate"]["minimum_relative_macro_error_gain"]
            ),
            "minimum_subject_wins": wins >= config["gate"]["minimum_subject_wins"],
            "paired_macro_interval_lower_above_zero": (
                interval["absolute_reduction_interval_95"][0] > 0
            ),
            "full_primary_denominator": (
                row["full_primary_subject_denominator"]
                and reference["full_primary_subject_denominator"]
            ),
            "exact_event_bearing_onset_denominator": (
                row["event_bearing_subject_count"] == 8
                and reference["event_bearing_subject_count"] == 8
            ),
            "brier_nonregression": row["subject_balanced_brier"] <= (
                reference["subject_balanced_brier"] + config["gate"]["maximum_brier_increase"]
            ),
            "onset_nonregression": row["mean_onset_delay_seconds_censored"] <= (
                reference["mean_onset_delay_seconds_censored"]
                + config["gate"]["maximum_event_bearing_onset_delay_increase_seconds"]
            ),
            "false_alarm_nonregression": row["false_alarms_per_non_fog_minute"] <= (
                reference["false_alarms_per_non_fog_minute"]
                + config["gate"]["maximum_false_alarms_per_non_fog_minute_increase"]
            ),
        }
        return {
            "passed": all(checks.values()), "relative_macro_gain": gain,
            "subject_wins": wins, "macro_interval": interval,
            "brier_interval": paired_subject_interval(reference, row, "brier", FIT_SUBJECTS),
            "checks": checks,
        }

    gates = {
        name: gate(name) for name in (
            "available_probability_mean", "all_node_low_rate_direct",
            "all_node_rich_direct",
        )
    }
    if gates["all_node_low_rate_direct"]["passed"]:
        decision = "OPEN_TASK_AWARE_QUANTIZED_DISTRIBUTED_CODE_PILOT"
    elif gates["all_node_rich_direct"]["passed"] or gates[
        "available_probability_mean"
    ]["passed"]:
        decision = "OPEN_RICH_TO_TINY_COMPLEMENTARY_CODE_PILOT"
    else:
        decision = "CLOSE_LINEAR_TASK_FUSION_AND_RESEARCH_NONLINEAR_OR_SOURCE_PIVOT"
    return {
        "schema": "autorole.fogstar-direct-task-fusion-headroom-result.v1",
        "decision": decision, "reference": {
            "arm": reference_name, "no_per_subject_or_metric_stitching": True,
        },
        "gates": gates, "outer_folds": folds, "arms": rows,
        "window_counts": {
            "fit": count, "positive": int(np.count_nonzero(windows.labels)),
            "subjects": len(FIT_SUBJECTS),
        },
        "boundaries": dict(config["boundaries"]),
    }


__all__ = [
    "load_config", "load_config_text", "run_outer_subject_task_fusion", "validate_config",
]
