"""Paid causal routing of one FoG-STAR rich detector invocation."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES, TUNE_SUBJECTS
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)
from autorole.train.fogstar_event_opportunity import (
    RidgeLogisticModel, _paired_bootstrap, _schedule_metrics, _subject_brier,
    _subject_weights, _threshold, fit_ridge_logistic,
)


@dataclass(frozen=True)
class RidgeRiskModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        if features.ndim != 2 or features.shape[1] != len(self.mean):
            raise ValueError("FoG-STAR risk-model feature shape changed")
        design = np.concatenate((
            (features.astype(np.float64) - self.mean) / self.scale,
            np.ones((len(features), 1), dtype=np.float64),
        ), axis=1)
        result = design @ self.coefficients
        if not np.all(np.isfinite(result)):
            raise RuntimeError("FoG-STAR risk model produced nonfinite values")
        return result


def fit_ridge_risk(
    features: np.ndarray, targets: np.ndarray, subjects: np.ndarray, *, ridge: float,
) -> RidgeRiskModel:
    if targets.ndim == 1:
        targets = targets[:, None]
    if (
        features.ndim != 2 or targets.ndim != 2 or len(features) != len(targets)
        or subjects.shape != (len(features),) or len(features) < 2 or ridge <= 0.0
        or not np.all(np.isfinite(features)) or not np.all(np.isfinite(targets))
    ):
        raise ValueError("FoG-STAR ridge-risk fit inputs are invalid")
    values = features.astype(np.float64)
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.concatenate(((values - mean) / scale, np.ones((len(values), 1))), axis=1)
    weights = _subject_weights(subjects)
    weighted = design * weights[:, None]
    normal = design.T @ weighted
    penalty = np.full(design.shape[1], ridge, dtype=np.float64)
    penalty[-1] = 0.0
    normal[np.diag_indices_from(normal)] += penalty
    coefficients = np.linalg.solve(normal, weighted.T @ targets.astype(np.float64))
    return RidgeRiskModel(mean=mean, scale=scale, coefficients=coefficients)


def _placement_design(features: np.ndarray) -> np.ndarray:
    if features.ndim != 3 or features.shape[1] != len(NODE_NAMES):
        raise ValueError("FoG-STAR node feature tensor changed")
    node_count = len(NODE_NAMES)
    placements = np.tile(np.eye(node_count, dtype=np.float32), (len(features), 1))
    return np.concatenate((features.reshape(-1, features.shape[2]), placements), axis=1)


def _fit_shared_rich(
    windows: FogStarWindows, rows: np.ndarray, config: Mapping[str, Any],
) -> RidgeLogisticModel:
    model = fit_ridge_logistic(
        _placement_design(windows.features[rows]),
        np.repeat(windows.labels[rows], len(NODE_NAMES)),
        np.repeat(windows.subjects[rows], len(NODE_NAMES)),
        ridge=float(config["ridge"]),
        maximum_iterations=int(config["maximum_iterations"]),
        tolerance=float(config["convergence_tolerance"]),
    )
    if not model.converged:
        raise RuntimeError("FoG-STAR shared rich model did not converge")
    return model


def _rich_predictions(
    model: RidgeLogisticModel, windows: FogStarWindows, rows: np.ndarray,
    clip: tuple[float, float],
) -> np.ndarray:
    flat = model.predict(_placement_design(windows.features[rows]), clip)
    return flat.reshape(len(rows), len(NODE_NAMES))


def _rich_loso_targets(
    windows: FogStarWindows, fit_rows: np.ndarray, config: Mapping[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    clip = tuple(float(value) for value in config["probability_clip"])
    predictions = np.full((len(windows.labels), len(NODE_NAMES)), np.nan, dtype=np.float64)
    folds = []
    for subject in FIT_SUBJECTS:
        held = fit_rows[windows.subjects[fit_rows] == subject]
        train = fit_rows[windows.subjects[fit_rows] != subject]
        if not len(held):
            raise ValueError(f"FoG-STAR fit subject {subject} has no windows")
        model = _fit_shared_rich(windows, train, config)
        predictions[held] = _rich_predictions(model, windows, held, clip)
        folds.append({"held_subject": subject, "train_windows": len(train), "held_windows": len(held)})
    if not np.all(np.isfinite(predictions[fit_rows])):
        raise RuntimeError("FoG-STAR LOSO rich predictions are incomplete")
    return predictions, folds


def _model_sha(*models: RidgeLogisticModel | RidgeRiskModel) -> str:
    digest = hashlib.sha256()
    for model in models:
        digest.update(np.asarray(model.mean, dtype="<f8").tobytes())
        digest.update(np.asarray(model.scale, dtype="<f8").tobytes())
        digest.update(np.asarray(model.coefficients, dtype="<f8").tobytes())
    return digest.hexdigest()


def _quantize_risk(
    fit_values: np.ndarray, values: np.ndarray, *, levels: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    low = float(np.min(fit_values))
    high = float(np.max(fit_values))
    if not np.isfinite(low + high) or levels < 2:
        raise ValueError("FoG-STAR bid quantizer is invalid")
    span = high - low
    if span < 1e-12:
        quantized = np.zeros(values.shape, dtype=np.uint8)
    else:
        quantized = np.rint(np.clip((values - low) / span, 0.0, 1.0) * (levels - 1)).astype(np.uint8)
    return quantized, {"fit_min": low, "fit_max": high, "levels": levels}


def _lowest_actions(
    values: np.ndarray, available: np.ndarray, ranking: tuple[int, ...],
) -> np.ndarray:
    if values.shape != available.shape or values.shape[1] != len(NODE_NAMES):
        raise ValueError("FoG-STAR router scores changed shape")
    actions = np.empty(len(values), dtype=np.int8)
    for row in range(len(values)):
        choices = [node for node in ranking if available[row, node]] or [ranking[0]]
        actions[row] = min(choices, key=lambda node: (values[row, node], ranking.index(node)))
    return actions


def _fixed_actions(count: int, node: int) -> np.ndarray:
    return np.full(count, node, dtype=np.int8)


def _round_robin_actions(windows: FogStarWindows, rows: np.ndarray) -> np.ndarray:
    return np.mod(windows.window_in_segment[rows], len(NODE_NAMES)).astype(np.int8)


def _availability_actions(
    available: np.ndarray, ranking: tuple[int, ...],
) -> np.ndarray:
    ranks = np.empty(len(NODE_NAMES), dtype=np.int8)
    for position, node in enumerate(ranking):
        ranks[node] = position
    return _lowest_actions(
        np.broadcast_to(ranks, available.shape), available, ranking,
    )


def _mean_dwell(actions: np.ndarray, segments: np.ndarray) -> float:
    runs = []
    current = 0
    prior_action = -1
    prior_segment = -1
    for action, segment in zip(actions.tolist(), segments.tolist(), strict=True):
        if segment != prior_segment or action != prior_action:
            if current:
                runs.append(current)
            current = 1
        else:
            current += 1
        prior_action = action
        prior_segment = segment
    if current:
        runs.append(current)
    return float(np.mean(runs))


def _local_work(windows: int, config: Mapping[str, Any]) -> dict[str, int | bool | str]:
    protocol = config["protocol"]
    node_count = len(NODE_NAMES)
    router_count = len(ROUTER_FEATURE_NAMES)
    return {
        "accounting": "analytic_operation_and_payload_proxy_not_energy_or_measured_latency",
        "all_node_sensing_identical": True,
        "raw_sensor_values": windows * node_count * int(protocol["history_samples"]) * 6,
        "low_rate_sample_values": windows * node_count * int(protocol["low_rate_samples"]) * 6,
        "low_rate_feature_scalars": windows * node_count * router_count,
        "local_risk_model_macs": windows * node_count * (router_count + node_count + 1),
        "bid_payload_bytes": windows * node_count * int(protocol["local_bid_bytes"]),
        "availability_payload_bits": windows * node_count,
        "rich_feature_scalars": windows * len(FEATURE_NAMES),
        "rich_model_macs": windows * (len(FEATURE_NAMES) + node_count + 1),
        "rich_reports": windows,
        "rich_report_payload_bytes": windows * int(protocol["rich_report_bytes"]),
    }


def _global_work(windows: int, config: Mapping[str, Any]) -> dict[str, int | bool | str]:
    result = _local_work(windows, config)
    node_count = len(NODE_NAMES)
    inputs = node_count * (len(ROUTER_FEATURE_NAMES) + 1)
    result["local_risk_model_macs"] = 0
    result["bid_payload_bytes"] = 0
    result["global_feature_payload_bytes"] = windows * node_count * (
        len(ROUTER_FEATURE_NAMES) * 4 + 1
    )
    result["global_risk_model_macs"] = windows * (inputs + 1) * node_count
    return result


def _per_subject(metrics: Mapping[str, Any]) -> dict[int, float]:
    return {int(row["subject"]): float(row["brier"]) for row in metrics["per_subject"]}


def _relative_gain(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> float:
    baseline = float(reference["subject_balanced_brier"])
    return (baseline - float(candidate["subject_balanced_brier"])) / baseline


def _secondary_nonregression(
    reference: Mapping[str, Any], candidate: Mapping[str, Any], config: Mapping[str, Any],
) -> dict[str, bool]:
    gate = config["gate"]
    onset_reference = reference["mean_onset_delay_seconds_censored"]
    onset_candidate = candidate["mean_onset_delay_seconds_censored"]
    return {
        "macro_error": float(candidate["subject_balanced_macro_error"])
        <= float(reference["subject_balanced_macro_error"]) + float(gate["maximum_macro_error_increase"]),
        "onset_delay": onset_reference is not None and onset_candidate is not None
        and float(onset_candidate) <= float(onset_reference) + float(gate["maximum_onset_delay_increase_seconds"]),
        "false_alarm_rate": float(candidate["false_alarms_per_non_fog_minute"])
        <= float(reference["false_alarms_per_non_fog_minute"])
        + float(gate["maximum_false_alarm_rate_increase"]),
    }


def run_fogstar_paid_router(
    windows: FogStarWindows, config: Mapping[str, Any], *,
    evaluation_subjects: tuple[int, ...] = TUNE_SUBJECTS,
    evaluation_name: str = "tune",
    minimum_subject_wins: int | None = None,
    test_outcomes_opened: bool = False,
) -> dict[str, Any]:
    fit_rows = np.flatnonzero(np.isin(windows.subjects, FIT_SUBJECTS))
    evaluation_rows = np.flatnonzero(np.isin(windows.subjects, evaluation_subjects))
    if (
        not evaluation_subjects or len(set(evaluation_subjects)) != len(evaluation_subjects)
        or set(evaluation_subjects) & set(FIT_SUBJECTS)
        or evaluation_name not in {"tune", "test"}
        or test_outcomes_opened != (evaluation_name == "test")
        or len(fit_rows) + len(evaluation_rows) != len(windows.labels)
    ):
        raise ValueError("FoG-STAR router crossed its frozen evaluation roster")
    rich_config = config["rich_model"]
    clip = tuple(float(value) for value in rich_config["probability_clip"])
    oof_predictions, folds = _rich_loso_targets(windows, fit_rows, rich_config)
    final_rich = _fit_shared_rich(windows, fit_rows, rich_config)
    evaluation_predictions = _rich_predictions(
        final_rich, windows, evaluation_rows, clip
    )
    oof_loss = np.square(oof_predictions[fit_rows] - windows.labels[fit_rows, None])

    fit_brier = [
        _subject_brier(windows.labels[fit_rows], oof_predictions[fit_rows, node],
                       windows.subjects[fit_rows])[0]
        for node in range(len(NODE_NAMES))
    ]
    ranking = tuple(sorted(range(len(NODE_NAMES)), key=lambda node: (fit_brier[node], node)))
    threshold, threshold_error = _threshold(
        np.repeat(windows.labels[fit_rows], len(NODE_NAMES)),
        oof_predictions[fit_rows].reshape(-1),
        np.repeat(windows.subjects[fit_rows], len(NODE_NAMES)),
        tuple(float(value) for value in rich_config["threshold_grid"]),
    )

    local_design = _placement_design(windows.router_features)
    fit_flat_rows = np.concatenate([
        np.arange(row * len(NODE_NAMES), (row + 1) * len(NODE_NAMES)) for row in fit_rows
    ])
    local_model = fit_ridge_risk(
        local_design[fit_flat_rows],
        oof_loss.reshape(-1), np.repeat(windows.subjects[fit_rows], len(NODE_NAMES)),
        ridge=float(config["risk_model"]["ridge"]),
    )
    local_risk = local_model.predict(local_design).reshape(len(windows.labels), len(NODE_NAMES))
    quantized, quantizer = _quantize_risk(
        local_risk[fit_rows], local_risk, levels=int(config["risk_model"]["bid_levels"]),
    )
    local_actions = _lowest_actions(
        quantized[evaluation_rows], windows.available[evaluation_rows], ranking
    )

    global_features = np.concatenate((
        windows.router_features.reshape(len(windows.labels), -1), windows.available.astype(np.float32),
    ), axis=1)
    global_model = fit_ridge_risk(
        global_features[fit_rows], oof_loss, windows.subjects[fit_rows],
        ridge=float(config["global_direct_diagnostic"]["ridge"]),
    )
    global_risk = global_model.predict(global_features)
    global_actions = _lowest_actions(
        global_risk[evaluation_rows], windows.available[evaluation_rows], ranking
    )

    control_actions = {
        f"padded_fixed_{name}": _fixed_actions(len(evaluation_rows), node)
        for node, name in enumerate(NODE_NAMES)
    }
    control_actions["padded_round_robin"] = _round_robin_actions(windows, evaluation_rows)
    control_actions["padded_availability_fallback"] = _availability_actions(
        windows.available[evaluation_rows], ranking,
    )
    all_actions = {
        **control_actions,
        "paid_local_bid_router": local_actions,
        "paid_global_direct_diagnostic": global_actions,
    }
    oracle_actions = _lowest_actions(
        np.square(evaluation_predictions - windows.labels[evaluation_rows, None]),
        windows.available[evaluation_rows], ranking,
    )
    all_actions["outcome_oracle"] = oracle_actions

    arms = []
    local_work = _local_work(len(evaluation_rows), config)
    global_work = _global_work(len(evaluation_rows), config)
    for name, actions in all_actions.items():
        metrics = _schedule_metrics(
            name, windows, evaluation_rows, evaluation_predictions, actions, threshold,
            subject_roster=evaluation_subjects,
        )
        metrics["action_sha256"] = hashlib.sha256(actions.tobytes()).hexdigest()
        metrics["mean_dwell_windows"] = _mean_dwell(
            actions, windows.segment_ids[evaluation_rows]
        )
        metrics["work"] = (
            global_work if name == "paid_global_direct_diagnostic"
            else None if name == "outcome_oracle" else local_work
        )
        metrics["admission_eligible"] = name == "paid_local_bid_router" or name in control_actions
        arms.append(metrics)
    by_name = {row["arm"]: row for row in arms}

    fit_control_scores: dict[str, float] = {}
    for name in control_actions:
        if name.startswith("padded_fixed_"):
            node = NODE_NAMES.index(name.removeprefix("padded_fixed_"))
            actions = _fixed_actions(len(fit_rows), node)
        elif name == "padded_round_robin":
            actions = _round_robin_actions(windows, fit_rows)
        else:
            actions = _availability_actions(windows.available[fit_rows], ranking)
        selected = oof_predictions[fit_rows, actions]
        fit_control_scores[name] = _subject_brier(
            windows.labels[fit_rows], selected, windows.subjects[fit_rows],
        )[0]
    fit_selected_control = min(control_actions, key=lambda name: (fit_control_scores[name], name))
    whole_reference_arm = min(
        control_actions,
        key=lambda name: (float(by_name[name]["subject_balanced_brier"]), name),
    )
    reference = by_name[whole_reference_arm]
    candidate = by_name["paid_local_bid_router"]
    diagnostic = by_name["paid_global_direct_diagnostic"]
    candidate_gain = _relative_gain(reference, candidate)
    diagnostic_gain = _relative_gain(reference, diagnostic)
    candidate_subject = _per_subject(candidate)
    reference_subject = _per_subject(reference)
    diagnostic_subject = _per_subject(diagnostic)
    candidate_wins = sum(
        candidate_subject[s] < reference_subject[s] for s in evaluation_subjects
    )
    diagnostic_wins = sum(
        diagnostic_subject[s] < reference_subject[s] for s in evaluation_subjects
    )
    secondary = _secondary_nonregression(reference, candidate, config)
    gate_config = config["gate"]
    required_wins = (
        int(gate_config["minimum_subject_wins"])
        if minimum_subject_wins is None else int(minimum_subject_wins)
    )
    if not 0 <= required_wins <= len(evaluation_subjects):
        raise ValueError("FoG-STAR router subject-win requirement is invalid")
    passed = (
        candidate_gain >= float(gate_config["minimum_relative_brier_gain"])
        and candidate_wins >= required_wins
        and all(secondary.values()) and candidate["work"] == reference["work"]
    )
    global_signal = (
        diagnostic_gain >= float(gate_config["minimum_relative_brier_gain"])
        and diagnostic_wins >= required_wins
    )
    decision = (
        "GO_PERSISTENT_ROUTING_STATE_PILOT" if passed
        else "PIVOT_CROSS_NODE_CONTEXT_COMPRESSION" if global_signal
        else "PIVOT_ORACLE_SLICE_AND_SPATIAL_TASK_RESEARCH"
    )
    return {
        "schema": "autorole.fogstar-paid-router-result.v1",
        "decision": decision,
        "gate": {
            "passed": passed, "relative_brier_gain": candidate_gain,
            "absolute_brier_reduction": float(reference["subject_balanced_brier"])
            - float(candidate["subject_balanced_brier"]),
            "subject_wins": candidate_wins,
            "minimum_relative_brier_gain": float(gate_config["minimum_relative_brier_gain"]),
            "minimum_subject_wins": required_wins,
            "whole_reference_arm": whole_reference_arm,
            "whole_reference_selected_post_outcome_for_conservative_gate": True,
            "work_exactly_matched": candidate["work"] == reference["work"],
            "secondary_nonregression": secondary,
            **_paired_bootstrap(
                reference_subject, candidate_subject,
                subject_roster=evaluation_subjects,
            ),
        },
        "global_direct_diagnostic": {
            "relative_brier_gain": diagnostic_gain, "subject_wins": diagnostic_wins,
            "signal_gate_passed": global_signal, "larger_work_than_local_bid": True,
        },
        "window_counts": {
            "fit": len(fit_rows), evaluation_name: len(evaluation_rows),
            "fit_positive": int(np.count_nonzero(windows.labels[fit_rows])),
            f"{evaluation_name}_positive": int(
                np.count_nonzero(windows.labels[evaluation_rows])
            ),
            f"{evaluation_name}_no_available_node": int(np.count_nonzero(
                ~np.any(windows.available[evaluation_rows], axis=1)
            )),
        },
        "models": {
            "rich_fit_loso_folds": folds, "rich_deployed_artifact_count": 1,
            "rich_parameter_sha256": _model_sha(final_rich),
            "local_risk_parameter_sha256": _model_sha(local_model),
            "global_direct_parameter_sha256": _model_sha(global_model),
            "fit_selected_fixed_node": NODE_NAMES[ranking[0]],
            "fit_node_ranking": [NODE_NAMES[node] for node in ranking],
            "fit_oof_node_brier": {NODE_NAMES[node]: fit_brier[node] for node in range(len(NODE_NAMES))},
            "fit_control_brier": fit_control_scores,
            "fit_selected_whole_control": fit_selected_control,
            "threshold": threshold, "fit_oof_macro_error": threshold_error,
            "bid_quantizer": quantizer,
        },
        "arms": arms,
        "boundaries": {
            "development_only": not test_outcomes_opened,
            "test_outcomes_opened": test_outcomes_opened,
            "all_node_sensing_identical": True, "sensing_savings_claim": False,
            "outcome_oracle_admission_eligible": False,
            "global_direct_admission_eligible": False,
            "measured_energy_or_latency": False, "role_claim": False,
            "clinical_claim": False, "spatial_deployment_claim": False,
        },
    }


__all__ = ["RidgeRiskModel", "fit_ridge_risk", "run_fogstar_paid_router"]
