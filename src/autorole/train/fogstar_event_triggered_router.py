"""Fit-selected local risk-change messaging with a persistent coordinator cache."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import numpy as np

from autorole.data.fog_star import FIT_SUBJECTS, NODE_NAMES, TUNE_SUBJECTS
from autorole.train.fogstar_event_features import (
    FEATURE_NAMES, ROUTER_FEATURE_NAMES, FogStarWindows,
)
from autorole.train.fogstar_event_opportunity import (
    _paired_bootstrap, _schedule_metrics, _subject_brier, _threshold,
)
from autorole.train.fogstar_paid_router import (
    _fit_shared_rich, _lowest_actions, _model_sha, _placement_design,
    _quantize_risk, _rich_loso_targets, _rich_predictions,
)
from autorole.train.fogstar_persistent_router import (
    _action_sha, _cadence_actions, _fit_risk, _mean_dwell, _risk_loso_codes,
)


def _event_trigger_schedule(
    codes: np.ndarray, available: np.ndarray, segments: np.ndarray,
    delta_code: int, maximum_age: int, ranking: tuple[int, ...], *, use_cache: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if (
        codes.shape != available.shape or codes.ndim != 2
        or codes.shape[1] != len(NODE_NAMES) or len(segments) != len(codes)
        or delta_code < 1 or maximum_age < 1 or sorted(ranking) != list(range(len(NODE_NAMES)))
        or np.any(codes[available] >= 255)
    ):
        raise ValueError("FoG-STAR event-trigger inputs changed")
    unavailable_code = 255
    transmissions = np.zeros_like(available, dtype=bool)
    actions = np.empty(len(codes), dtype=np.int8)
    last_sent = np.full(len(NODE_NAMES), unavailable_code, dtype=np.int16)
    cached = np.full(len(NODE_NAMES), unavailable_code, dtype=np.int16)
    ages = np.zeros(len(NODE_NAMES), dtype=np.int32)
    prior_segment: int | None = None
    rank_position = {node: position for position, node in enumerate(ranking)}
    for row in range(len(codes)):
        segment = int(segments[row])
        reset = segment != prior_segment
        if reset:
            last_sent.fill(unavailable_code)
            cached.fill(unavailable_code)
            ages.fill(0)
        else:
            ages += 1
        current = np.where(available[row], codes[row].astype(np.int16), unavailable_code)
        for node in range(len(NODE_NAMES)):
            changed_availability = (current[node] == unavailable_code) != (
                last_sent[node] == unavailable_code
            )
            changed_risk = (
                current[node] != unavailable_code
                and last_sent[node] != unavailable_code
                and abs(int(current[node]) - int(last_sent[node])) >= delta_code
            )
            send = reset or changed_availability or changed_risk or ages[node] >= maximum_age
            if send:
                transmissions[row, node] = True
                last_sent[node] = current[node]
                cached[node] = current[node]
                ages[node] = 0
        visible = cached if use_cache else np.where(transmissions[row], current, unavailable_code)
        choices = [node for node in ranking if visible[node] != unavailable_code]
        actions[row] = (
            min(choices, key=lambda node: (int(visible[node]), rank_position[node]))
            if choices else ranking[0]
        )
        prior_segment = segment
    return actions, transmissions


def _work(total: int, risk_windows: int, messages: int) -> dict[str, int | bool | str]:
    nodes = len(NODE_NAMES)
    return {
        "accounting": "analytic_operation_and_payload_proxy_not_energy_or_measured_latency",
        "all_node_sensing_identical": True,
        "raw_sensor_values": total * nodes * 120 * 6,
        "low_rate_sample_values": risk_windows * nodes * 15 * 6,
        "low_rate_feature_scalars": risk_windows * nodes * len(ROUTER_FEATURE_NAMES),
        "local_risk_model_macs": risk_windows * nodes * (len(ROUTER_FEATURE_NAMES) + nodes + 1),
        "bid_payload_bytes": messages,
        "availability_payload_bits": messages,
        "rich_feature_scalars": total * len(FEATURE_NAMES),
        "rich_model_macs": total * (len(FEATURE_NAMES) + nodes + 1),
        "rich_reports": total,
        "rich_report_payload_bytes": total * 2,
    }


def _metrics(
    name: str, windows: FogStarWindows, rows: np.ndarray, predictions: np.ndarray,
    actions: np.ndarray, threshold: float, transmissions: np.ndarray, risk_windows: int,
) -> dict[str, Any]:
    if transmissions.shape != (len(rows), len(NODE_NAMES)):
        raise ValueError("FoG-STAR transmission mask changed shape")
    result = _schedule_metrics(name, windows, rows, predictions, actions, threshold)
    result["action_sha256"] = _action_sha(actions)
    result["transmission_sha256"] = hashlib.sha256(transmissions.tobytes()).hexdigest()
    result["mean_dwell_windows"] = _mean_dwell(actions, windows.segment_ids[rows])
    result["bid_transmissions"] = int(np.count_nonzero(transmissions))
    result["bid_message_windows"] = int(np.count_nonzero(np.any(transmissions, axis=1)))
    result["work"] = _work(len(rows), risk_windows, result["bid_transmissions"])
    return result


def _subject_losses(metrics: Mapping[str, Any]) -> dict[int, float]:
    return {int(row["subject"]): float(row["brier"]) for row in metrics["per_subject"]}


def _relative_gain(reference: Mapping[str, Any], candidate: Mapping[str, Any]) -> float:
    baseline = float(reference["subject_balanced_brier"])
    if baseline <= 0.0:
        raise ValueError("FoG-STAR relative-gain baseline is nonpositive")
    return (baseline - float(candidate["subject_balanced_brier"])) / baseline


def _fit_grid(
    windows: FogStarWindows, rows: np.ndarray, codes: np.ndarray,
    predictions: np.ndarray, ranking: tuple[int, ...], config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    direct_actions = _lowest_actions(codes, windows.available[rows], ranking)
    direct_brier = _subject_brier(
        windows.labels[rows], predictions[np.arange(len(rows)), direct_actions],
        windows.subjects[rows],
    )[0]
    tolerance = float(config["maximum_relative_fit_brier_increase_vs_direct"])
    grid = []
    for delta in tuple(int(value) for value in config["delta_code_candidates"]):
        for maximum_age in tuple(int(value) for value in config["maximum_age_candidates_windows"]):
            actions, transmissions = _event_trigger_schedule(
                codes, windows.available[rows], windows.segment_ids[rows],
                delta, maximum_age, ranking, use_cache=True,
            )
            brier = _subject_brier(
                windows.labels[rows], predictions[np.arange(len(rows)), actions],
                windows.subjects[rows],
            )[0]
            adjacent = windows.segment_ids[rows][1:] == windows.segment_ids[rows][:-1]
            grid.append({
                "delta_code": delta,
                "maximum_age_windows": maximum_age,
                "fit_subject_balanced_brier": brier,
                "bid_transmissions": int(np.count_nonzero(transmissions)),
                "action_changes": int(np.count_nonzero(adjacent & (actions[1:] != actions[:-1]))),
                "qualifies_task_tolerance": brier <= direct_brier * (1.0 + tolerance),
            })
    qualified = [row for row in grid if row["qualifies_task_tolerance"]]
    if not qualified:
        raise RuntimeError("FoG-STAR event-trigger grid has no task-qualified candidate")
    selected = min(qualified, key=lambda row: (
        row["bid_transmissions"], row["action_changes"], row["fit_subject_balanced_brier"],
        row["delta_code"], row["maximum_age_windows"],
    ))
    return selected, grid


def _verify_parent(
    parent: Mapping[str, Any], direct: Mapping[str, Any], fixed: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    if parent.get("decision") != config["parent"]["expected_decision"]:
        raise ValueError("FoG-STAR event-trigger parent decision changed")
    parent_arms = {row["arm"]: row for row in parent.get("arms", ())}
    pairs = (
        (config["parent"]["expected_direct_arm"], direct),
        (config["parent"]["expected_fixed_cadence_arm"], fixed),
    )
    fields = (
        "subject_balanced_brier", "subject_balanced_macro_error",
        "mean_onset_delay_seconds_censored", "false_alarms_per_non_fog_minute",
        "action_sha256", "selected_node_counts",
    )
    for parent_name, reproduced in pairs:
        if parent_name not in parent_arms:
            raise ValueError(f"FoG-STAR parent arm is missing: {parent_name}")
        for field in fields:
            if reproduced[field] != parent_arms[parent_name][field]:
                raise RuntimeError(f"FoG-STAR event-trigger parent reproduction changed: {field}")


def run_fogstar_event_triggered_router(
    windows: FogStarWindows, config: Mapping[str, Any], parent: Mapping[str, Any],
) -> dict[str, Any]:
    fit_rows = np.flatnonzero(np.isin(windows.subjects, FIT_SUBJECTS))
    tune_rows = np.flatnonzero(np.isin(windows.subjects, TUNE_SUBJECTS))
    if len(fit_rows) + len(tune_rows) != len(windows.labels):
        raise ValueError("FoG-STAR event-trigger router crossed the development roster")
    rich_config, risk_config = config["models"]["rich"], config["models"]["risk"]
    clip = tuple(float(value) for value in rich_config["probability_clip"])
    oof_rich, rich_folds = _rich_loso_targets(windows, fit_rows, rich_config)
    rich_loss = np.full((len(windows.labels), len(NODE_NAMES)), np.nan, dtype=np.float64)
    rich_loss[fit_rows] = np.square(oof_rich[fit_rows] - windows.labels[fit_rows, None])
    nested_config = {
        "nested_rich_maximum_iterations": config["fit_selection"]["nested_rich_maximum_iterations"],
        "nested_rich_convergence_tolerance": config["fit_selection"]["nested_rich_convergence_tolerance"],
    }
    fit_codes, risk_folds = _risk_loso_codes(
        windows, fit_rows, rich_config, risk_config, nested_config,
    )
    fit_brier = [
        _subject_brier(windows.labels[fit_rows], oof_rich[fit_rows, node],
                       windows.subjects[fit_rows])[0]
        for node in range(len(NODE_NAMES))
    ]
    ranking = tuple(sorted(range(len(NODE_NAMES)), key=lambda node: (fit_brier[node], node)))
    selected, fit_grid = _fit_grid(
        windows, fit_rows, fit_codes[fit_rows], oof_rich[fit_rows], ranking,
        config["fit_selection"],
    )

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
    total = len(tune_rows)
    full_transmissions = np.ones((total, len(NODE_NAMES)), dtype=bool)
    direct_actions = _lowest_actions(tune_codes, windows.available[tune_rows], ranking)
    candidate_actions, candidate_transmissions = _event_trigger_schedule(
        tune_codes, windows.available[tune_rows], windows.segment_ids[tune_rows],
        int(selected["delta_code"]), int(selected["maximum_age_windows"]), ranking,
        use_cache=True,
    )
    no_cache_actions, no_cache_transmissions = _event_trigger_schedule(
        tune_codes, windows.available[tune_rows], windows.segment_ids[tune_rows],
        int(selected["delta_code"]), int(selected["maximum_age_windows"]), ranking,
        use_cache=False,
    )
    if not np.array_equal(candidate_transmissions, no_cache_transmissions):
        raise RuntimeError("FoG-STAR cache ablation changed transmissions")
    fixed_actions, fixed_update_rows = _fixed_cadence_schedule(
        tune_codes, windows.available[tune_rows], windows.segment_ids[tune_rows],
        windows.window_in_segment[tune_rows], ranking,
    )
    fixed_transmissions = np.repeat(fixed_update_rows[:, None], len(NODE_NAMES), axis=1)
    arms = [
        _metrics("direct_bid_every_window", windows, tune_rows, tune_predictions,
                 direct_actions, threshold, full_transmissions, total),
        _metrics("event_triggered_persistent_cache", windows, tune_rows, tune_predictions,
                 candidate_actions, threshold, candidate_transmissions, total),
        _metrics("same_transmissions_no_cache", windows, tune_rows, tune_predictions,
                 no_cache_actions, threshold, no_cache_transmissions, total),
        _metrics("fixed_cadence_8", windows, tune_rows, tune_predictions,
                 fixed_actions, threshold, fixed_transmissions,
                 int(np.count_nonzero(fixed_update_rows))),
    ]
    empty_transmissions = np.zeros((total, len(NODE_NAMES)), dtype=bool)
    for node, name in enumerate(NODE_NAMES):
        arms.append(_metrics(
            f"unpadded_fixed_{name}", windows, tune_rows, tune_predictions,
            np.full(total, node, dtype=np.int8), threshold, empty_transmissions, 0,
        ))
    by_name = {row["arm"]: row for row in arms}
    direct = by_name["direct_bid_every_window"]
    candidate = by_name["event_triggered_persistent_cache"]
    no_cache = by_name["same_transmissions_no_cache"]
    fixed = by_name["fixed_cadence_8"]
    reference_name = min(
        (f"unpadded_fixed_{name}" for name in NODE_NAMES),
        key=lambda name: (float(by_name[name]["subject_balanced_brier"]), name),
    )
    reference = by_name[reference_name]
    _verify_parent(parent, direct, fixed, config)
    if candidate["work"] != no_cache["work"]:
        raise RuntimeError("FoG-STAR cache ablation changed work")

    reference_subject = _subject_losses(reference)
    candidate_subject = _subject_losses(candidate)
    no_cache_subject = _subject_losses(no_cache)
    direct_gain = float(reference["subject_balanced_brier"]) - float(direct["subject_balanced_brier"])
    candidate_gain = float(reference["subject_balanced_brier"]) - float(candidate["subject_balanced_brier"])
    retained_fraction = candidate_gain / direct_gain if direct_gain > 0.0 else -1.0
    subject_wins = sum(candidate_subject[s] < reference_subject[s] for s in TUNE_SUBJECTS)
    cache_gain = _relative_gain(no_cache, candidate)
    cache_wins = sum(candidate_subject[s] < no_cache_subject[s] for s in TUNE_SUBJECTS)
    bid_reduction = 1.0 - candidate["bid_transmissions"] / direct["bid_transmissions"]
    direct_changes = int(direct["action_changes"])
    change_reduction = (
        1.0 - int(candidate["action_changes"]) / direct_changes if direct_changes else 0.0
    )
    gate = config["gate"]
    checks = {
        "direct_gain_retained": retained_fraction >= float(gate["minimum_direct_gain_retained_fraction"]),
        "subject_wins": subject_wins >= int(gate["minimum_subject_wins_vs_static"]),
        "bid_work_reduction": bid_reduction >= float(gate["minimum_bid_work_reduction"]),
        "action_change_reduction": change_reduction >= float(gate["minimum_action_change_reduction"]),
        "cache_ablation_gain": cache_gain >= float(gate["minimum_cache_ablation_relative_brier_gain"]),
        "cache_ablation_wins": cache_wins >= int(gate["minimum_cache_ablation_subject_wins"]),
        "onset_delay": float(candidate["mean_onset_delay_seconds_censored"])
        <= float(direct["mean_onset_delay_seconds_censored"])
        + float(gate["maximum_onset_delay_increase_vs_direct_seconds"]),
        "false_alarm_rate": float(candidate["false_alarms_per_non_fog_minute"])
        <= float(direct["false_alarms_per_non_fog_minute"])
        + float(gate["maximum_false_alarm_rate_increase_vs_direct"]),
    }
    task_resource_pass = all(checks[name] for name in (
        "direct_gain_retained", "subject_wins", "bid_work_reduction",
        "action_change_reduction", "onset_delay", "false_alarm_rate",
    ))
    decision = (
        "GO_SPATIAL_EVENT_TRIGGER_TRANSLATION_AND_FROZEN_TEST_DESIGN" if all(checks.values())
        else "RETAIN_EVENT_TRIGGER_WITHOUT_PERSISTENT_CACHE_CLAIM" if task_resource_pass
        else "REJECT_WEARABLE_PERSISTENCE_RETAIN_DIRECT_VALUE_GATE"
    )
    return {
        "schema": "autorole.fogstar-event-triggered-router-result.v1",
        "decision": decision,
        "gate": {
            "passed": all(checks.values()), "checks": checks,
            "whole_static_reference_arm": reference_name,
            "selected_delta_code": selected["delta_code"],
            "selected_maximum_age_windows": selected["maximum_age_windows"],
            "direct_brier_gain": _relative_gain(reference, direct),
            "candidate_brier_gain": _relative_gain(reference, candidate),
            "direct_gain_retained_fraction": retained_fraction,
            "candidate_subject_wins_vs_static": subject_wins,
            "cache_ablation_relative_brier_gain": cache_gain,
            "cache_ablation_subject_wins": cache_wins,
            "bid_work_reduction": bid_reduction,
            "action_change_reduction": change_reduction,
            **_paired_bootstrap(reference_subject, candidate_subject),
        },
        "fit_selection": selected,
        "fit_grid": fit_grid,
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
        "arms": arms,
        "parent_reproduction": {
            "verified": True,
            "direct_action_sha256": direct["action_sha256"],
            "fixed_cadence_action_sha256": fixed["action_sha256"],
        },
        "boundaries": {
            "development_only": True, "test_outcomes_opened": False,
            "all_node_sensing_identical": True, "communication_reduction_only": True,
            "sensing_or_compute_savings_claim": False, "costs_are_analytic_proxies": True,
            "measured_energy_or_latency": False, "persistent_role_claim": False,
            "clinical_claim": False, "spatial_deployment_claim": False,
            "simulator_or_hardware_used": False,
        },
    }


def _fixed_cadence_schedule(
    codes: np.ndarray, available: np.ndarray, segments: np.ndarray, steps: np.ndarray,
    ranking: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    return _cadence_actions(
        codes, available, segments, steps, 8, ranking, hold_state=True,
    )


__all__ = ["run_fogstar_event_triggered_router"]
