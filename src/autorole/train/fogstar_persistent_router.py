"""Fit-selected held reporter responsibility for the FoG-STAR paid bidder."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES, TUNE_SUBJECTS
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)
from autorole.train.fogstar_event_opportunity import (
    RidgeLogisticModel, _paired_bootstrap, _schedule_metrics, _subject_brier,
    _subject_weights, _threshold,
)
from autorole.train.fogstar_paid_router import (
    _fit_shared_rich, _lowest_actions, _model_sha, _placement_design,
    _quantize_risk, _rich_loso_targets, _rich_predictions, fit_ridge_risk,
)


def _fit_nested_rich(
    windows: FogStarWindows, rows: np.ndarray, config: Mapping[str, Any],
    cadence_config: Mapping[str, Any],
) -> RidgeLogisticModel:
    features = _placement_design(windows.features[rows]).astype(np.float64)
    labels = np.repeat(windows.labels[rows], len(NODE_NAMES)).astype(np.float64)
    subjects = np.repeat(windows.subjects[rows], len(NODE_NAMES))
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.concatenate((
        (features - mean) / scale, np.ones((len(features), 1), dtype=np.float64),
    ), axis=1)
    weights = _subject_weights(subjects)
    ridge = float(config["ridge"])
    penalty = np.full(design.shape[1], ridge, dtype=np.float64)
    penalty[-1] = 0.0
    coefficients = np.zeros(design.shape[1], dtype=np.float64)
    prevalence = float(np.average(labels, weights=weights))
    coefficients[-1] = np.log(prevalence / (1.0 - prevalence))
    maximum_iterations = int(cadence_config["nested_rich_maximum_iterations"])
    tolerance = float(cadence_config["nested_rich_convergence_tolerance"])

    def objective(candidate: np.ndarray) -> float:
        logits = design @ candidate
        likelihood = np.logaddexp(0.0, logits) - labels * logits
        return float(weights @ likelihood + 0.5 * np.sum(penalty * np.square(candidate)))

    converged = False
    iteration = 0
    for iteration in range(1, maximum_iterations + 1):
        logits = design @ coefficients
        probabilities = np.empty_like(logits)
        positive = logits >= 0.0
        probabilities[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        exponential = np.exp(logits[~positive])
        probabilities[~positive] = exponential / (1.0 + exponential)
        gradient = design.T @ (weights * (probabilities - labels)) + penalty * coefficients
        curvature = weights * np.maximum(probabilities * (1.0 - probabilities), 1e-8)
        hessian = design.T @ (curvature[:, None] * design)
        hessian[np.diag_indices_from(hessian)] += penalty
        step = np.linalg.solve(hessian, gradient)
        slope = float(gradient @ step)
        current = objective(coefficients)
        step_scale = 1.0
        while step_scale >= 2.0 ** -30:
            candidate = coefficients - step_scale * step
            if objective(candidate) <= current - 1e-4 * step_scale * slope:
                break
            step_scale *= 0.5
        else:
            raise RuntimeError("FoG-STAR nested rich line search failed")
        coefficients = candidate
        if float(np.max(np.abs(step_scale * step))) <= tolerance:
            converged = True
            break
    if not converged or not np.all(np.isfinite(coefficients)):
        raise RuntimeError("FoG-STAR nested rich model did not converge")
    return RidgeLogisticModel(mean, scale, coefficients, iteration, True)


def _fit_risk(
    windows: FogStarWindows, rows: np.ndarray, rich_loss: np.ndarray,
    config: Mapping[str, Any],
):
    return fit_ridge_risk(
        _placement_design(windows.router_features[rows]), rich_loss[rows].reshape(-1),
        np.repeat(windows.subjects[rows], len(NODE_NAMES)),
        ridge=float(config["ridge"]),
    )


def _risk_loso_codes(
    windows: FogStarWindows, fit_rows: np.ndarray, rich_config: Mapping[str, Any],
    risk_config: Mapping[str, Any], cadence_config: Mapping[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    codes = np.full((len(windows.labels), len(NODE_NAMES)), 255, dtype=np.uint8)
    folds = []
    clip = tuple(float(value) for value in rich_config["probability_clip"])
    for outer_subject in FIT_SUBJECTS:
        held = fit_rows[windows.subjects[fit_rows] == outer_subject]
        train = fit_rows[windows.subjects[fit_rows] != outer_subject]
        nested_loss = np.full((len(windows.labels), len(NODE_NAMES)), np.nan)
        inner_folds = []
        for inner_subject in FIT_SUBJECTS:
            if inner_subject == outer_subject:
                continue
            inner_held = train[windows.subjects[train] == inner_subject]
            inner_train = train[windows.subjects[train] != inner_subject]
            rich_model = _fit_nested_rich(
                windows, inner_train, rich_config, cadence_config,
            )
            rich_predictions = _rich_predictions(rich_model, windows, inner_held, clip)
            nested_loss[inner_held] = np.square(
                rich_predictions - windows.labels[inner_held, None]
            )
            inner_folds.append({
                "held_subject": inner_subject,
                "train_windows": len(inner_train),
                "held_windows": len(inner_held),
                "solver_iterations": rich_model.iterations,
            })
        if not np.all(np.isfinite(nested_loss[train])):
            raise RuntimeError("FoG-STAR nested rich-loss targets are incomplete")
        model = _fit_risk(windows, train, nested_loss, risk_config)
        train_risk = model.predict(_placement_design(windows.router_features[train])).reshape(
            len(train), len(NODE_NAMES)
        )
        held_risk = model.predict(_placement_design(windows.router_features[held])).reshape(
            len(held), len(NODE_NAMES)
        )
        held_codes, _ = _quantize_risk(
            train_risk, held_risk, levels=int(risk_config["bid_levels"]),
        )
        codes[held] = held_codes
        folds.append({
            "held_subject": outer_subject,
            "train_windows": len(train),
            "held_windows": len(held),
            "inner_rich_folds": inner_folds,
        })
    if np.any(codes[fit_rows] == 255):
        raise RuntimeError("FoG-STAR outer-LOSO risk codes are incomplete")
    return codes, folds


def _cadence_actions(
    scores: np.ndarray, available: np.ndarray, segments: np.ndarray, steps: np.ndarray,
    cadence: int, ranking: tuple[int, ...], *, hold_state: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if cadence < 1 or scores.shape != available.shape or len(scores) != len(segments):
        raise ValueError("FoG-STAR cadence inputs changed")
    actions = np.empty(len(scores), dtype=np.int8)
    updates = np.zeros(len(scores), dtype=bool)
    prior_segment = -1
    held = ranking[0]
    for row in range(len(scores)):
        new_segment = int(segments[row]) != prior_segment
        update = new_segment or int(steps[row]) % cadence == 0
        if update:
            held = int(_lowest_actions(scores[row:row + 1], available[row:row + 1], ranking)[0])
            updates[row] = True
        actions[row] = held if hold_state or update else ranking[0]
        prior_segment = int(segments[row])
    return actions, updates


def _mean_dwell(actions: np.ndarray, segments: np.ndarray) -> float:
    lengths = []
    length = 0
    previous = (-1, -1)
    for action, segment in zip(actions.tolist(), segments.tolist(), strict=True):
        current = (segment, action)
        if current != previous:
            if length:
                lengths.append(length)
            length = 1
        else:
            length += 1
        previous = current
    if length:
        lengths.append(length)
    return float(np.mean(lengths))


def _action_sha(actions: np.ndarray) -> str:
    return hashlib.sha256(actions.tobytes()).hexdigest()


def _work(total: int, updates: int) -> dict[str, int | bool | str]:
    nodes = len(NODE_NAMES)
    return {
        "accounting": "analytic_operation_and_payload_proxy_not_energy_or_measured_latency",
        "all_node_sensing_identical": True,
        "raw_sensor_values": total * nodes * 120 * 6,
        "low_rate_sample_values": updates * nodes * 15 * 6,
        "low_rate_feature_scalars": updates * nodes * len(ROUTER_FEATURE_NAMES),
        "local_risk_model_macs": updates * nodes * (len(ROUTER_FEATURE_NAMES) + nodes + 1),
        "bid_payload_bytes": updates * nodes,
        "availability_payload_bits": updates * nodes,
        "rich_feature_scalars": total * len(FEATURE_NAMES),
        "rich_model_macs": total * (len(FEATURE_NAMES) + nodes + 1),
        "rich_reports": total,
        "rich_report_payload_bytes": total * 2,
    }


def _metrics(
    name: str, windows: FogStarWindows, rows: np.ndarray, predictions: np.ndarray,
    actions: np.ndarray, threshold: float, updates: np.ndarray,
) -> dict[str, Any]:
    result = _schedule_metrics(name, windows, rows, predictions, actions, threshold)
    result["action_sha256"] = _action_sha(actions)
    result["mean_dwell_windows"] = _mean_dwell(actions, windows.segment_ids[rows])
    result["bid_update_windows"] = int(np.count_nonzero(updates))
    result["work"] = _work(len(rows), int(np.count_nonzero(updates)))
    return result


def _subject_losses(metrics: Mapping[str, Any]) -> dict[int, float]:
    return {int(row["subject"]): float(row["brier"]) for row in metrics["per_subject"]}


def _verify_parent(parent: Mapping[str, Any], direct: Mapping[str, Any], config: Mapping[str, Any]) -> None:
    if parent.get("decision") != config["parent"]["expected_decision"]:
        raise ValueError("FoG-STAR parent decision changed")
    parent_arm = next(
        (row for row in parent.get("arms", ())
         if row.get("arm") == config["parent"]["expected_direct_arm"]), None,
    )
    if parent_arm is None:
        raise ValueError("FoG-STAR parent direct arm is missing")
    for field in (
        "subject_balanced_brier", "subject_balanced_macro_error",
        "mean_onset_delay_seconds_censored", "false_alarms_per_non_fog_minute",
        "action_sha256", "selected_node_counts",
    ):
        if direct[field] != parent_arm[field]:
            raise RuntimeError(f"FoG-STAR parent direct reproduction changed: {field}")


def _relative_gain(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> float:
    baseline = float(reference["subject_balanced_brier"])
    return (baseline - float(candidate["subject_balanced_brier"])) / baseline


def run_fogstar_persistent_router(
    windows: FogStarWindows, config: Mapping[str, Any], parent: Mapping[str, Any],
) -> dict[str, Any]:
    fit_rows = np.flatnonzero(np.isin(windows.subjects, FIT_SUBJECTS))
    tune_rows = np.flatnonzero(np.isin(windows.subjects, TUNE_SUBJECTS))
    if len(fit_rows) + len(tune_rows) != len(windows.labels):
        raise ValueError("FoG-STAR persistent router crossed the development roster")
    rich_config = config["models"]["rich"]
    risk_config = config["models"]["risk"]
    clip = tuple(float(value) for value in rich_config["probability_clip"])
    oof_rich, rich_folds = _rich_loso_targets(windows, fit_rows, rich_config)
    rich_loss = np.full((len(windows.labels), len(NODE_NAMES)), np.nan, dtype=np.float64)
    rich_loss[fit_rows] = np.square(oof_rich[fit_rows] - windows.labels[fit_rows, None])
    fit_codes, risk_folds = _risk_loso_codes(
        windows, fit_rows, rich_config, risk_config, config["cadence_selection"],
    )

    fit_brier = [
        _subject_brier(windows.labels[fit_rows], oof_rich[fit_rows, node],
                       windows.subjects[fit_rows])[0]
        for node in range(len(NODE_NAMES))
    ]
    ranking = tuple(sorted(range(len(NODE_NAMES)), key=lambda node: (fit_brier[node], node)))
    cadence_rows = []
    for cadence in tuple(int(value) for value in config["cadence_selection"]["candidates_windows"]):
        actions, updates = _cadence_actions(
            fit_codes[fit_rows], windows.available[fit_rows], windows.segment_ids[fit_rows],
            windows.window_in_segment[fit_rows], cadence, ranking, hold_state=True,
        )
        selected = oof_rich[fit_rows, actions]
        brier = _subject_brier(windows.labels[fit_rows], selected, windows.subjects[fit_rows])[0]
        adjacent = windows.segment_ids[fit_rows][1:] == windows.segment_ids[fit_rows][:-1]
        changes = int(np.count_nonzero(adjacent & (actions[1:] != actions[:-1])))
        cadence_rows.append({
            "cadence_windows": cadence, "fit_subject_balanced_brier": brier,
            "bid_update_windows": int(np.count_nonzero(updates)), "action_changes": changes,
        })
    direct_fit = next(row for row in cadence_rows if row["cadence_windows"] == 1)
    tolerance = float(config["cadence_selection"]["maximum_relative_fit_brier_increase_vs_cadence_1"])
    qualified = [
        row for row in cadence_rows
        if row["fit_subject_balanced_brier"] <= direct_fit["fit_subject_balanced_brier"] * (1.0 + tolerance)
    ]
    selected_cadence = max(int(row["cadence_windows"]) for row in qualified)

    final_rich = _fit_shared_rich(windows, fit_rows, rich_config)
    tune_predictions = _rich_predictions(final_rich, windows, tune_rows, clip)
    final_risk = _fit_risk(windows, fit_rows, rich_loss, risk_config)
    fit_risk = final_risk.predict(_placement_design(windows.router_features[fit_rows])).reshape(
        len(fit_rows), len(NODE_NAMES)
    )
    tune_risk = final_risk.predict(_placement_design(windows.router_features[tune_rows])).reshape(
        len(tune_rows), len(NODE_NAMES)
    )
    tune_codes, quantizer = _quantize_risk(
        fit_risk, tune_risk, levels=int(risk_config["bid_levels"]),
    )
    threshold, threshold_error = _threshold(
        np.repeat(windows.labels[fit_rows], len(NODE_NAMES)), oof_rich[fit_rows].reshape(-1),
        np.repeat(windows.subjects[fit_rows], len(NODE_NAMES)),
        tuple(float(value) for value in rich_config["threshold_grid"]),
    )

    direct_actions, direct_updates = _cadence_actions(
        tune_codes, windows.available[tune_rows], windows.segment_ids[tune_rows],
        windows.window_in_segment[tune_rows], 1, ranking, hold_state=True,
    )
    held_actions, held_updates = _cadence_actions(
        tune_codes, windows.available[tune_rows], windows.segment_ids[tune_rows],
        windows.window_in_segment[tune_rows], selected_cadence, ranking, hold_state=True,
    )
    reset_actions, reset_updates = _cadence_actions(
        tune_codes, windows.available[tune_rows], windows.segment_ids[tune_rows],
        windows.window_in_segment[tune_rows], selected_cadence, ranking, hold_state=False,
    )
    metrics = [
        _metrics("direct_bid_every_window", windows, tune_rows, tune_predictions,
                 direct_actions, threshold, direct_updates),
        _metrics("persistent_held_reporter", windows, tune_rows, tune_predictions,
                 held_actions, threshold, held_updates),
        _metrics("reset_state_between_updates", windows, tune_rows, tune_predictions,
                 reset_actions, threshold, reset_updates),
    ]
    no_updates = np.zeros(len(tune_rows), dtype=bool)
    for node, name in enumerate(NODE_NAMES):
        metrics.append(_metrics(
            f"unpadded_fixed_{name}", windows, tune_rows, tune_predictions,
            np.full(len(tune_rows), node, dtype=np.int8), threshold, no_updates,
        ))
    by_name = {row["arm"]: row for row in metrics}
    direct = by_name["direct_bid_every_window"]
    held = by_name["persistent_held_reporter"]
    reset = by_name["reset_state_between_updates"]
    reference_name = min(
        (f"unpadded_fixed_{name}" for name in NODE_NAMES),
        key=lambda name: (float(by_name[name]["subject_balanced_brier"]), name),
    )
    reference = by_name[reference_name]
    _verify_parent(parent, direct, config)

    reference_subject = _subject_losses(reference)
    direct_subject = _subject_losses(direct)
    held_subject = _subject_losses(held)
    reset_subject = _subject_losses(reset)
    direct_gain = float(reference["subject_balanced_brier"]) - float(direct["subject_balanced_brier"])
    held_gain = float(reference["subject_balanced_brier"]) - float(held["subject_balanced_brier"])
    retained_fraction = held_gain / direct_gain if direct_gain > 0.0 else -np.inf
    held_wins = sum(held_subject[subject] < reference_subject[subject] for subject in TUNE_SUBJECTS)
    state_gain = _relative_gain(reset, held)
    state_wins = sum(held_subject[subject] < reset_subject[subject] for subject in TUNE_SUBJECTS)
    bid_reduction = 1.0 - int(held["work"]["bid_payload_bytes"]) / int(direct["work"]["bid_payload_bytes"])
    direct_changes = int(direct["action_changes"])
    change_reduction = 1.0 - int(held["action_changes"]) / direct_changes if direct_changes else 0.0
    gate_config = config["gate"]
    checks = {
        "direct_gain_retained": retained_fraction >= float(gate_config["minimum_direct_gain_retained_fraction"]),
        "subject_wins": held_wins >= int(gate_config["minimum_subject_wins_vs_static"]),
        "bid_work_reduction": bid_reduction >= float(gate_config["minimum_bid_work_reduction"]),
        "action_change_reduction": change_reduction >= float(gate_config["minimum_action_change_reduction"]),
        "state_ablation_gain": state_gain >= float(gate_config["minimum_state_ablation_relative_brier_gain"]),
        "state_ablation_wins": state_wins >= int(gate_config["minimum_state_ablation_subject_wins"]),
        "onset_delay": float(held["mean_onset_delay_seconds_censored"])
        <= float(direct["mean_onset_delay_seconds_censored"])
        + float(gate_config["maximum_onset_delay_increase_vs_direct_seconds"]),
        "false_alarm_rate": float(held["false_alarms_per_non_fog_minute"])
        <= float(direct["false_alarms_per_non_fog_minute"])
        + float(gate_config["maximum_false_alarm_rate_increase_vs_direct"]),
    }
    passed = all(checks.values())
    task_resource_pass = all(checks[name] for name in (
        "direct_gain_retained", "subject_wins", "bid_work_reduction",
        "action_change_reduction", "onset_delay", "false_alarm_rate",
    ))
    decision = (
        "GO_SPATIAL_ROLE_TRANSLATION_AND_FROZEN_TEST_DESIGN" if passed
        else "RETAIN_DIRECT_GATE_WITHOUT_PERSISTENT_ROLE" if task_resource_pass
        else "REJECT_PERSISTENT_CADENCE_TRANSLATE_DIRECT_MECHANISM"
    )
    return {
        "schema": "autorole.fogstar-persistent-router-result.v1",
        "decision": decision,
        "gate": {
            "passed": passed, "checks": checks, "whole_static_reference_arm": reference_name,
            "selected_cadence_windows": selected_cadence,
            "direct_brier_gain": _relative_gain(reference, direct),
            "held_brier_gain": _relative_gain(reference, held),
            "direct_gain_retained_fraction": retained_fraction,
            "held_subject_wins_vs_static": held_wins,
            "state_ablation_relative_brier_gain": state_gain,
            "state_ablation_subject_wins": state_wins,
            "bid_work_reduction": bid_reduction, "action_change_reduction": change_reduction,
            **_paired_bootstrap(reference_subject, held_subject),
        },
        "fit_cadence_selection": cadence_rows,
        "window_counts": {
            "fit": len(fit_rows), "tune": len(tune_rows),
            "fit_positive": int(np.count_nonzero(windows.labels[fit_rows])),
            "tune_positive": int(np.count_nonzero(windows.labels[tune_rows])),
        },
        "models": {
            "rich_loso_folds": rich_folds, "risk_loso_folds": risk_folds,
            "rich_parameter_sha256": _model_sha(final_rich),
            "risk_parameter_sha256": _model_sha(final_risk),
            "fit_selected_fixed_node": NODE_NAMES[ranking[0]],
            "fit_node_ranking": [NODE_NAMES[node] for node in ranking],
            "threshold": threshold, "fit_oof_macro_error": threshold_error,
            "bid_quantizer": quantizer,
        },
        "arms": metrics,
        "parent_reproduction": {
            "verified": True, "direct_action_sha256": direct["action_sha256"],
            "direct_subject_balanced_brier": direct["subject_balanced_brier"],
        },
        "boundaries": {
            "development_only": True, "test_outcomes_opened": False,
            "all_node_sensing_identical": True, "sensing_savings_claim": False,
            "costs_are_analytic_proxies": True, "measured_energy_or_latency": False,
            "persistent_role_claim": False, "clinical_claim": False,
            "spatial_deployment_claim": False, "simulator_or_hardware_used": False,
        },
    }


__all__ = ["run_fogstar_persistent_router"]
