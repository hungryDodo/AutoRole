"""Fit-only outer-subject expert-correctness routing for FoG-STAR."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES
from autorole.train.fogstar_event_features import FogStarWindows, ROUTER_FEATURE_NAMES
from autorole.train.fogstar_event_opportunity import _threshold
from autorole.train.fogstar_expert_correctness_metrics import (
    choose_highest, expert_models_sha256, fit_expert_models,
    fit_stable_ridge_logistic, fit_weighted_logistic, macro_error,
    paired_subject_interval, predict_expert_models, score_arm, task_balanced_weights,
)
from autorole.train.fogstar_paid_router import (
    _global_work, _local_work, _placement_design, _quantize_risk,
    _rich_predictions, _round_robin_actions, _subject_weights, fit_ridge_risk,
)


SCHEMA = "autorole.fogstar-outer-subject-ova-router-pilot.v1"
PARENT_CONFIG_SHA256 = "bdebb338cb0f60ac1baa5a6acee035070dce17e19acc080a989eb7adf98561e5"


def validate_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        "schema", "task_id", "purpose", "source", "parent", "evaluation", "routers",
        "controls", "gate", "boundaries", "output_json",
    }:
        raise ValueError("FoG-STAR OvA document changed")
    if value.get("schema") != SCHEMA or value.get("task_id") != (
        "fogstar-fit-only-event-balanced-expert-routing-v1"
    ) or not isinstance(value.get("purpose"), str):
        raise ValueError("FoG-STAR OvA identity changed")
    if value.get("source") != {
        "dataset_id": "fog_star", "sensor_file": "_downloads/sensor_data.csv",
        "sensor_sha256": "888875133fef386affddd0a5864f122d527d8d7bc588a69905cc0871bef53477",
        "expected_rows": 329027, "nodes": list(NODE_NAMES),
    } or value.get("parent") != {
        "config_path": "configs/tasks/fogstar_paid_router_pilot.yaml",
        "config_sha256": PARENT_CONFIG_SHA256,
        "unchanged_rich_objective_features_and_window_recipe": True,
        "nested_rich_solver": {
            "family": "damped_newton_armijo_backtracking",
            "objective": "parent_equal_subject_weighted_ridge_logistic",
            "armijo": 1e-4, "minimum_step": 2.0 ** -30,
            "maximum_iterations": 40, "convergence_tolerance": 1e-8,
        },
    }:
        raise ValueError("FoG-STAR OvA source or parent changed")
    if value.get("evaluation") != {
        "subjects": list(FIT_SUBJECTS),
        "method": "strict_outer_subject_loso_with_inner_subject_loso_rich_targets",
        "outer_folds": 11, "inner_folds_per_outer": 10,
        "tune_subjects_used": False, "test_subjects_used": False,
        "threshold_fit": "inner_oof_subject_balanced_macro_error",
        "primary_metric": "subject_balanced_macro_error",
        "paired_interval": "subject_level_student_t_95_df10",
        "secondary_metrics": [
            "subject_balanced_brier", "onset_delay_censored",
            "false_alarms_per_non_fog_minute",
        ],
    }:
        raise ValueError("FoG-STAR OvA evaluation changed")
    routers = value.get("routers")
    expected_routers = {
        "frozen_squared_loss_local": {
            "target": "inner_oof_rich_squared_error", "weighting": "equal_subject",
            "bid": "fit_min_max_uint8",
        },
        "ova_subject_local": {
            "target": "thresholded_inner_oof_expert_correctness",
            "input": "own_low_rate_features_with_expert_specific_head",
            "weighting": "equal_subject", "bid": "uint8_correctness_probability",
        },
        "ova_event_balanced_local": {
            "target": "thresholded_inner_oof_expert_correctness",
            "input": "own_low_rate_features_with_expert_specific_head",
            "weighting": "equal_subject_then_equal_present_task_class",
            "bid": "uint8_correctness_probability",
        },
        "ova_event_balanced_global": {
            "target": "thresholded_inner_oof_expert_correctness",
            "input": "all_four_low_rate_features_plus_availability_with_expert_specific_head",
            "weighting": "equal_subject_then_equal_present_task_class",
            "admission_eligible": False,
        },
        "ridge": 1.0, "maximum_iterations": 40,
        "convergence_tolerance": 1e-8, "bid_levels": 255,
    }
    if routers != expected_routers:
        raise ValueError("FoG-STAR OvA router recipe changed")
    if value.get("controls") != {
        "whole_arms": ["each_fixed_node", "round_robin", "fit_ranked_availability_fallback"],
        "prospective_reference": "nested_training_selected_whole_control",
        "conservative_gate_reference": (
            "lowest_outer_oof_macro_error_among_prospective_controls_and_"
            "frozen_squared_loss_local"
        ),
        "no_per_subject_or_metric_stitching": True,
        "all_arms_assign_exactly_one_rich_node_per_window": True,
        "matched_analytic_work_padding": True,
        "outcome_correctness_oracle_admission_eligible": False,
    } or value.get("gate") != {
        "minimum_relative_macro_error_gain": 0.10, "minimum_subject_wins": 8,
        "require_paired_macro_error_interval_lower_above_zero": True,
        "maximum_brier_increase": 0.02,
        "maximum_onset_delay_increase_seconds": 0.50,
        "maximum_false_alarms_per_non_fog_minute_increase": 0.10,
        "require_exact_local_work_match": True,
        "if_local_passes": "open_cross_dataset_validation_and_fit_only_safe_fallback",
        "if_only_global_passes": "open_task_aware_distributed_code_fusion",
        "if_global_fails": "close_fogstar_current_causal_routing_information_family",
    }:
        raise ValueError("FoG-STAR OvA controls or gate changed")
    if value.get("boundaries") != {
        "fit_subjects_only": True, "nonfit_outcomes_decoded_by_runner": False,
        "consumed_tune_or_test_used_for_method_choice": False,
        "all_fogstar_nonfit_outcomes_already_consumed": True,
        "no_fresh_fogstar_confirmation_claim": True,
        "all_nodes_sense_identically": True,
        "global_causal_diagnostic_admission_eligible": False,
        "outcome_oracle_admission_eligible": False,
        "measured_energy_or_latency": False, "clinical_claim": False,
        "role_claim": False, "spatial_deployment_claim": False,
        "simulator_firmware_or_hardware_used": False,
    } or value.get("output_json") != (
        "outputs/p1r_fogstar/fogstar_outer_subject_ova_router_pilot_v1.json"
    ):
        raise ValueError("FoG-STAR OvA boundary or output changed")
    return value


def load_config_text(text: str) -> dict[str, Any]:
    return validate_config(yaml.safe_load(text))


def load_config(path: str | Path) -> dict[str, Any]:
    return load_config_text(Path(path).read_text(encoding="utf-8"))


def _subset(windows: FogStarWindows, rows: np.ndarray) -> FogStarWindows:
    values: dict[str, Any] = {}
    for field in fields(FogStarWindows):
        value = getattr(windows, field.name)
        values[field.name] = value if field.name == "discarded_short_segments" else value[rows]
    return FogStarWindows(**values)


def fit_subject_windows(windows: FogStarWindows) -> FogStarWindows:
    rows = np.flatnonzero(np.isin(windows.subjects, FIT_SUBJECTS))
    result = _subset(windows, rows)
    if set(np.unique(result.subjects)) != set(FIT_SUBJECTS):
        raise ValueError("FoG-STAR OvA fit roster is incomplete")
    return result


def _flat_rows(rows: np.ndarray) -> np.ndarray:
    return (rows[:, None] * len(NODE_NAMES) + np.arange(len(NODE_NAMES))).reshape(-1)


def _fit_rich(
    windows: FogStarWindows, rows: np.ndarray, rich: Mapping[str, Any],
    solver: Mapping[str, Any],
) -> Any:
    return fit_stable_ridge_logistic(
        _placement_design(windows.features[rows]),
        np.repeat(windows.labels[rows], len(NODE_NAMES)),
        np.repeat(windows.subjects[rows], len(NODE_NAMES)),
        ridge=float(rich["ridge"]),
        maximum_iterations=int(solver["maximum_iterations"]),
        tolerance=float(solver["convergence_tolerance"]),
        armijo=float(solver["armijo"]), minimum_step=float(solver["minimum_step"]),
    )


def run_outer_subject_ova(
    windows: FogStarWindows, parent_config: Mapping[str, Any], config: Mapping[str, Any],
) -> dict[str, Any]:
    validate_config(dict(config))
    windows = fit_subject_windows(windows)
    if set(np.unique(windows.subjects)) != set(FIT_SUBJECTS):
        raise ValueError("FoG-STAR OvA received a non-fit subject")
    count, nodes = len(windows.labels), len(NODE_NAMES)
    local_design = _placement_design(windows.router_features)
    node_predictions = np.full((count, nodes), np.nan, dtype=np.float64)
    thresholds = np.full(count, np.nan, dtype=np.float64)
    names = [
        *(f"padded_fixed_{name}" for name in NODE_NAMES),
        "padded_round_robin", "padded_availability_fallback",
        "nested_train_selected_control", "frozen_squared_loss_local",
        "ova_subject_local", "ova_event_balanced_local",
        "ova_event_balanced_global", "outcome_correctness_oracle",
    ]
    actions = {name: np.full(count, -1, dtype=np.int8) for name in names}
    folds = []
    router_config = config["routers"]
    rich_config = parent_config["rich_model"]
    rich_solver = config["parent"]["nested_rich_solver"]
    clip = tuple(float(value) for value in rich_config["probability_clip"])
    for held_subject in FIT_SUBJECTS:
        held = np.flatnonzero(windows.subjects == held_subject)
        train = np.flatnonzero(windows.subjects != held_subject)
        train_subjects = tuple(subject for subject in FIT_SUBJECTS if subject != held_subject)
        inner_predictions = np.full((count, nodes), np.nan, dtype=np.float64)
        for inner_subject in train_subjects:
            inner_held = train[windows.subjects[train] == inner_subject]
            inner_train = train[windows.subjects[train] != inner_subject]
            model = _fit_rich(windows, inner_train, rich_config, rich_solver)
            inner_predictions[inner_held] = _rich_predictions(
                model, windows, inner_held, clip
            )
        if not np.all(np.isfinite(inner_predictions[train])):
            raise RuntimeError("FoG-STAR nested rich targets are incomplete")
        outer_model = _fit_rich(windows, train, rich_config, rich_solver)
        node_predictions[held] = _rich_predictions(outer_model, windows, held, clip)
        threshold, _ = _threshold(
            np.repeat(windows.labels[train], nodes), inner_predictions[train].reshape(-1),
            np.repeat(windows.subjects[train], nodes),
            tuple(float(value) for value in rich_config["threshold_grid"]),
        )
        thresholds[held] = threshold
        train_thresholds = np.full(len(train), threshold)
        fixed_scores = {
            f"padded_fixed_{NODE_NAMES[node]}": macro_error(
                windows.labels[train], inner_predictions[train, node],
                windows.subjects[train], train_thresholds,
            ) for node in range(nodes)
        }
        ranking = tuple(sorted(
            range(nodes), key=lambda node: (fixed_scores[f"padded_fixed_{NODE_NAMES[node]}"], node)
        ))
        training_actions = {
            **{
                f"padded_fixed_{NODE_NAMES[node]}": np.full(len(train), node, dtype=np.int8)
                for node in range(nodes)
            },
            "padded_round_robin": _round_robin_actions(windows, train),
            "padded_availability_fallback": choose_highest(
                np.broadcast_to(
                    np.asarray([-ranking.index(node) for node in range(nodes)]),
                    (len(train), nodes),
                ),
                windows.available[train], ranking,
            ),
        }
        train_control_scores = {
            name: macro_error(
                windows.labels[train],
                inner_predictions[train, choice],
                windows.subjects[train], train_thresholds,
            ) for name, choice in training_actions.items()
        }
        selected_control = min(
            train_control_scores, key=lambda name: (train_control_scores[name], name)
        )
        held_controls = {
            **{
                f"padded_fixed_{NODE_NAMES[node]}": np.full(len(held), node, dtype=np.int8)
                for node in range(nodes)
            },
            "padded_round_robin": _round_robin_actions(windows, held),
            "padded_availability_fallback": choose_highest(
                np.broadcast_to(
                    np.asarray([-ranking.index(node) for node in range(nodes)]),
                    (len(held), nodes),
                ),
                windows.available[held], ranking,
            ),
        }
        for name, choice in held_controls.items():
            actions[name][held] = choice
        actions["nested_train_selected_control"][held] = held_controls[selected_control]

        train_flat, held_flat = _flat_rows(train), _flat_rows(held)
        squared_targets = np.square(
            inner_predictions[train] - windows.labels[train, None]
        ).reshape(-1)
        squared_model = fit_ridge_risk(
            local_design[train_flat], squared_targets,
            np.repeat(windows.subjects[train], nodes),
            ridge=float(router_config["ridge"]),
        )
        train_risk = squared_model.predict(local_design[train_flat])
        held_risk = squared_model.predict(local_design[held_flat]).reshape(len(held), nodes)
        quantized_risk, _ = _quantize_risk(
            train_risk, held_risk, levels=int(router_config["bid_levels"])
        )
        actions["frozen_squared_loss_local"][held] = choose_highest(
            -quantized_risk.astype(np.float64), windows.available[held], ranking
        )

        correctness = (
            (inner_predictions[train] >= threshold)
            == windows.labels[train, None]
        ).astype(np.int8)
        subject_weights = _subject_weights(windows.subjects[train])
        task_weights = task_balanced_weights(
            windows.labels[train], windows.subjects[train]
        )
        models: dict[str, tuple[Any, ...]] = {}
        for name, weights in (
            ("ova_subject_local", subject_weights),
            ("ova_event_balanced_local", task_weights),
        ):
            model = fit_expert_models(
                windows.router_features[train], correctness, weights,
                ridge=float(router_config["ridge"]),
                maximum_iterations=int(router_config["maximum_iterations"]),
                tolerance=float(router_config["convergence_tolerance"]),
            )
            scores = predict_expert_models(model, windows.router_features[held])
            quantized = np.rint(scores * (int(router_config["bid_levels"]) - 1)).astype(np.uint8)
            actions[name][held] = choose_highest(quantized, windows.available[held], ranking)
            models[name] = model
        global_features = np.concatenate((
            windows.router_features.reshape(count, -1),
            windows.available.astype(np.float32),
        ), axis=1)
        global_model = fit_expert_models(
            global_features[train], correctness, task_weights,
            ridge=float(router_config["ridge"]),
            maximum_iterations=int(router_config["maximum_iterations"]),
            tolerance=float(router_config["convergence_tolerance"]),
        )
        global_scores = predict_expert_models(global_model, global_features[held])
        actions["ova_event_balanced_global"][held] = choose_highest(
            global_scores, windows.available[held], ranking
        )
        oracle = np.empty(len(held), dtype=np.int8)
        for row, source_row in enumerate(held):
            choices = [node for node in ranking if windows.available[source_row, node]] or [ranking[0]]
            oracle[row] = min(choices, key=lambda node: (
                int((node_predictions[source_row, node] >= threshold) != windows.labels[source_row]),
                float((node_predictions[source_row, node] - windows.labels[source_row]) ** 2),
                ranking.index(node),
            ))
        actions["outcome_correctness_oracle"][held] = oracle
        folds.append({
            "held_subject": held_subject, "train_subjects": list(train_subjects),
            "train_windows": len(train), "held_windows": len(held),
            "threshold": threshold, "fit_node_ranking": [NODE_NAMES[node] for node in ranking],
            "train_control_macro_error": train_control_scores,
            "selected_whole_control": selected_control,
            "ova_subject_local_sha256": expert_models_sha256(models["ova_subject_local"]),
            "ova_event_balanced_local_sha256": expert_models_sha256(
                models["ova_event_balanced_local"]
            ),
            "ova_event_balanced_global_sha256": expert_models_sha256(global_model),
        })
    if not np.all(np.isfinite(node_predictions)) or not np.all(np.isfinite(thresholds)):
        raise RuntimeError("FoG-STAR outer predictions are incomplete")
    if any(np.any(value < 0) for value in actions.values()):
        raise RuntimeError("FoG-STAR outer actions are incomplete")
    local_work = _local_work(count, parent_config)
    local_work["router_macs_per_node_window_actual"] = len(ROUTER_FEATURE_NAMES) + 1
    local_work["router_macs_per_node_window_padded"] = (
        len(ROUTER_FEATURE_NAMES) + nodes + 1
    )
    local_work["router_parameter_count"] = nodes * (len(ROUTER_FEATURE_NAMES) + 1)
    local_work["router_model"] = "four_expert_specific_logistic_heads"
    global_work = _global_work(count, parent_config)
    global_inputs = nodes * (len(ROUTER_FEATURE_NAMES) + 1)
    global_work["global_router_parameter_count"] = nodes * (global_inputs + 1)
    global_work["router_model"] = "four_global_context_expert_specific_logistic_heads"
    arms = []
    for name in names:
        work = None if name == "outcome_correctness_oracle" else (
            global_work if name == "ova_event_balanced_global" else local_work
        )
        row = score_arm(
            name, windows, node_predictions, thresholds, actions[name], work, FIT_SUBJECTS,
        )
        row["admission_eligible"] = name != "ova_event_balanced_global" and name != (
            "outcome_correctness_oracle"
        )
        arms.append(row)
    by_name = {row["arm"]: row for row in arms}
    control_names = [
        *(f"padded_fixed_{name}" for name in NODE_NAMES),
        "padded_round_robin", "padded_availability_fallback",
    ]
    conservative_control = min(
        control_names,
        key=lambda name: (by_name[name]["subject_balanced_macro_error"], name),
    )
    reference_name = min(
        ("nested_train_selected_control", conservative_control, "frozen_squared_loss_local"),
        key=lambda name: (by_name[name]["subject_balanced_macro_error"], name),
    )
    reference = by_name[reference_name]

    def gate(name: str, *, require_work: bool) -> dict[str, Any]:
        row = by_name[name]
        baseline = float(reference["subject_balanced_macro_error"])
        gain: float | None = (
            (baseline - float(row["subject_balanced_macro_error"])) / baseline
            if baseline > 0 else None
        )
        ref_subjects = {v["subject"]: v for v in reference["per_subject"]}
        wins = sum(
            value["macro_error"] < ref_subjects[value["subject"]]["macro_error"]
            for value in row["per_subject"]
        )
        macro_interval = paired_subject_interval(
            reference, row, "macro_error", FIT_SUBJECTS,
        )
        brier_interval = paired_subject_interval(
            reference, row, "brier", FIT_SUBJECTS,
        )
        checks = {
            "minimum_macro_gain": gain is not None and gain >= (
                config["gate"]["minimum_relative_macro_error_gain"]
            ),
            "minimum_subject_wins": wins >= config["gate"]["minimum_subject_wins"],
            "paired_macro_interval_lower_above_zero": (
                bool(macro_interval["absolute_reduction_interval_95"][0] > 0)
            ),
            "full_subject_transition_denominator": (
                row["full_subject_transition_denominator"]
                and reference["full_subject_transition_denominator"]
            ),
            "brier_nonregression": row["subject_balanced_brier"] <= (
                reference["subject_balanced_brier"] + config["gate"]["maximum_brier_increase"]
            ),
            "onset_nonregression": row["mean_onset_delay_seconds_censored"] is not None
            and reference["mean_onset_delay_seconds_censored"] is not None
            and row["mean_onset_delay_seconds_censored"] <= (
                reference["mean_onset_delay_seconds_censored"]
                + config["gate"]["maximum_onset_delay_increase_seconds"]
            ),
            "false_alarm_nonregression": row["false_alarms_per_non_fog_minute"] is not None
            and reference["false_alarms_per_non_fog_minute"] is not None
            and row["false_alarms_per_non_fog_minute"] <= (
                reference["false_alarms_per_non_fog_minute"]
                + config["gate"]["maximum_false_alarms_per_non_fog_minute_increase"]
            ),
            "work_match": not require_work or row["work"] == reference["work"],
        }
        return {
            "passed": all(checks.values()), "relative_macro_gain": gain,
            "absolute_macro_reduction": baseline - float(row["subject_balanced_macro_error"]),
            "subject_wins": wins, "macro_interval": macro_interval,
            "brier_interval": brier_interval, "checks": checks,
        }

    local_gate = gate("ova_event_balanced_local", require_work=True)
    global_gate = gate("ova_event_balanced_global", require_work=False)
    decision = (
        "OPEN_CROSS_DATASET_VALIDATION_AND_FIT_ONLY_SAFE_FALLBACK" if local_gate["passed"]
        else "OPEN_TASK_AWARE_DISTRIBUTED_CODE_FUSION" if global_gate["passed"]
        else "CLOSE_FOGSTAR_CURRENT_CAUSAL_ROUTING_INFORMATION_FAMILY"
    )
    return {
        "schema": "autorole.fogstar-outer-subject-ova-router-result.v1",
        "decision": decision, "local_gate": local_gate, "global_gate": global_gate,
        "references": {
            "prospective": "nested_train_selected_control",
            "conservative_outer_oof_control": conservative_control,
            "gate_reference": reference_name,
            "no_per_subject_or_metric_stitching": True,
        },
        "gain_retention_local_over_global": (
            local_gate["relative_macro_gain"] / global_gate["relative_macro_gain"]
            if (
                local_gate["relative_macro_gain"] is not None
                and global_gate["relative_macro_gain"] is not None
                and global_gate["relative_macro_gain"] > 0
            ) else None
        ),
        "outer_folds": folds, "arms": arms,
        "window_counts": {
            "fit": count, "positive": int(np.count_nonzero(windows.labels)),
            "subjects": len(FIT_SUBJECTS),
        },
        "boundaries": dict(config["boundaries"]),
    }


__all__ = [
    "fit_subject_windows", "fit_weighted_logistic", "load_config", "load_config_text",
    "run_outer_subject_ova", "validate_config",
]
