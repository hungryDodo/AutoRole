"""Paired selector/decoder opportunity audit on consumed Beijing PM2.5 data."""

from __future__ import annotations

from datetime import datetime
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.beijing_pm25 import BeijingPM25Trace, STATIONS
from autorole.data.beijing_pm25_state_space import (
    ForecastModel,
    complete_blocks as _blocks,
    fit_model as _fit_model,
    normalized as _normalized,
    predictions as _predictions,
    schedule as _schedule,
)


DEFAULT_CONFIG = Path("configs/tasks/beijing_pm25_consumed_opportunity_audit.yaml")
SELECTORS = (
    "periodic_k3",
    "static_cache_k3",
    "static_state_space_k3",
    "legacy_local_quota",
    "legacy_count_matched_rotation",
    "causal_local_cache_bid_topk",
    "causal_local_surprise_bid_topk",
    "causal_local_surprise_covariance_bid_topk",
    "causal_global_covariance_greedy_k3",
    "privileged_current_global_k3",
    "noncausal_future_oracle_k3",
)
DECODERS = ("cache_linear", "state_space_kalman")


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_opportunity_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Beijing opportunity config is not a mapping")
    if (
        value.get("schema") != "autorole.beijing_pm25_consumed_opportunity_audit"
        or value.get("schema_version") != 1
        or value.get("id") != "beijing_pm25_consumed_opportunity_audit_v1"
    ):
        raise ValueError("Beijing opportunity identity changed")
    matrix = value.get("matrix", {})
    if (
        tuple(matrix.get("selectors", ())) != SELECTORS
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows", -1)) != len(SELECTORS) * len(DECODERS)
        or tuple(float(row) for row in matrix.get("hybrid_covariance_weights", ()))
        != (0.1, 0.25, 0.5, 0.75)
    ):
        raise ValueError("Beijing opportunity matrix changed")
    source = value.get("source", {})
    expected_ranges = {
        "model_fit": ("2013-03-01T00:00:00", "2014-03-01T00:00:00"),
        "mechanism_fit": ("2014-03-01T00:00:00", "2014-09-01T00:00:00"),
        "mechanism_select": ("2014-09-01T00:00:00", "2015-03-01T00:00:00"),
        "consumed_audit": ("2015-03-01T00:00:00", "2016-03-01T00:00:00"),
        "reserved_evaluation": ("2016-03-01T00:00:00", "2017-03-01T00:00:00"),
    }
    if any(tuple(source.get(key, ())) != item for key, item in expected_ranges.items()):
        raise ValueError("Beijing opportunity chronology changed")
    task = value.get("task", {})
    if (
        int(task.get("block_hours", -1)) != 24
        or int(task.get("decision_steps_per_block", -1)) != 22
        or int(task.get("reporters_per_step", -1)) != 3
        or float(task.get("pm25_quantum_ug_m3", -1)) != 0.1
        or task.get("all_nodes_sense_each_hour") is not True
    ):
        raise ValueError("Beijing opportunity task changed")
    legacy = value.get("legacy_reproduction", {})
    if legacy != {
        "threshold": 0.1,
        "maximum_silent_age": 8,
        "per_node_block_quota": 5,
        "expected_consumed_local_mse": 0.1341244262721621,
        "expected_consumed_periodic_mse": 0.14405827258364212,
        "absolute_tolerance": 1.0e-12,
    }:
        raise ValueError("Beijing legacy reproduction boundary changed")
    if (
        source.get("reserved_evaluation_opened") is not False
        or value.get("limits", {}).get("no_reserved_year_access") is not True
        or float(value.get("decision", {}).get("material_relative_mse_gain", -1)) != 0.15
    ):
        raise ValueError("Beijing held boundary or decision changed")
    return value


def _block_metrics(
    block: np.ndarray, actions: Sequence[Sequence[int]], predictions: np.ndarray,
    model: ForecastModel, change_threshold: float, pollution_threshold: float,
) -> dict[str, float | int]:
    targets, current = block[2:], block[1:-1]
    squared = (predictions - targets) ** 2
    selected = np.zeros_like(squared, dtype=bool)
    for step, nodes in enumerate(actions):
        selected[step, list(nodes)] = True
    changed = np.mean(np.abs(targets - current), axis=1) >= change_threshold
    raw_target = targets * model.scale + model.mean
    polluted = np.mean(raw_target, axis=1) >= pollution_threshold
    changes = sum(left != right for left, right in zip(actions, actions[1:]))
    membership = sum(len(set(left) ^ set(right)) for left, right in zip(actions, actions[1:]))
    starts = sum(
        node in actions[step] and (step == 0 or node not in actions[step - 1])
        for step in range(len(actions)) for node in range(12)
    )
    return {
        "full_sse": float(squared.sum()), "full_n": int(squared.size),
        "unreported_sse": float(squared[~selected].sum()), "unreported_n": int((~selected).sum()),
        "reported_sse": float(squared[selected].sum()), "reported_n": int(selected.sum()),
        "change_sse": float(squared[changed].sum()), "change_n": int(changed.sum() * 12),
        "pollution_sse": float(squared[polluted].sum()), "pollution_n": int(polluted.sum() * 12),
        "reports": int(selected.sum()), "set_changes": changes,
        "set_comparisons": max(0, len(actions) - 1), "membership_switches": membership,
        "membership_comparisons": max(0, len(actions) - 1) * 12,
        "selected_node_steps": int(selected.sum()), "dwell_runs": starts,
    }


def _merge(total: dict[str, float | int], row: Mapping[str, float | int]) -> None:
    for key, value in row.items():
        total[key] = total.get(key, 0) + value


def _public(total: Mapping[str, float | int]) -> dict:
    def ratio(prefix: str) -> float | None:
        count = int(total.get(f"{prefix}_n", 0))
        return None if count == 0 else float(total[f"{prefix}_sse"]) / count

    return {
        "full_field_mse": ratio("full"),
        "unreported_cell_mse": ratio("unreported"),
        "reported_cell_mse": ratio("reported"),
        "change_step_mse": ratio("change"),
        "pollution_episode_mse": ratio("pollution"),
        "reports": int(total.get("reports", 0)),
        "selection_change_rate": float(total.get("set_changes", 0))
        / max(int(total.get("set_comparisons", 0)), 1),
        "membership_switch_rate": float(total.get("membership_switches", 0))
        / max(int(total.get("membership_comparisons", 0)), 1),
        "mean_selected_dwell_steps": float(total.get("selected_node_steps", 0))
        / max(int(total.get("dwell_runs", 0)), 1),
        "denominators": {
            key: int(total.get(f"{key}_n", 0))
            for key in ("full", "unreported", "reported", "change", "pollution")
        },
    }


def _evaluate(
    blocks: Sequence[tuple[datetime, np.ndarray]], model: ForecastModel,
    static_sets: Mapping[str, tuple[int, ...]], hybrid_weight: float,
    change_threshold: float, pollution_threshold: float,
) -> tuple[dict, dict[str, list[float]]]:
    totals: dict[str, dict[str, float | int]] = {}
    months: dict[str, dict[int, dict[str, float | int]]] = {}
    losses: dict[str, list[float]] = {}
    hashes = {selector: hashlib.sha256() for selector in SELECTORS}
    for stamp, block in blocks:
        schedules = {
            selector: _schedule(block, selector, model, static_sets, hybrid_weight)
            for selector in SELECTORS if selector != "legacy_count_matched_rotation"
        }
        schedules["legacy_count_matched_rotation"] = [
            tuple((step * 3 + offset) % 12 for offset in range(len(nodes)))
            for step, nodes in enumerate(schedules["legacy_local_quota"], start=1)
        ]
        for selector, actions in schedules.items():
            hashes[selector].update(json.dumps(actions, separators=(",", ":")).encode())
            for decoder in DECODERS:
                arm = f"{selector}__{decoder}"
                metrics = _block_metrics(
                    block, actions, _predictions(block, actions, model, decoder),
                    model, change_threshold, pollution_threshold,
                )
                _merge(totals.setdefault(arm, {}), metrics)
                _merge(months.setdefault(arm, {}).setdefault(stamp.month, {}), metrics)
                losses.setdefault(arm, []).append(float(metrics["full_sse"]) / int(metrics["full_n"]))
    public = {
        "blocks": len(blocks),
        "arms": {arm: _public(total) for arm, total in sorted(totals.items())},
        "per_month": {
            arm: {str(month): _public(total) for month, total in sorted(rows.items())}
            for arm, rows in sorted(months.items())
        },
        "selector_action_sha256": {
            selector: digest.hexdigest() for selector, digest in sorted(hashes.items())
        },
    }
    return public, losses


def _mean_loss(
    blocks: Sequence[tuple[datetime, np.ndarray]], model: ForecastModel,
    nodes: tuple[int, ...], decoder: str,
) -> float:
    values = []
    actions = [nodes] * 22
    for _, block in blocks:
        prediction = _predictions(block, actions, model, decoder)
        values.append(float(np.mean((prediction - block[2:]) ** 2)))
    return float(np.mean(values))


def _selector_loss(
    blocks: Sequence[tuple[datetime, np.ndarray]], model: ForecastModel,
    selector: str, static_sets: Mapping[str, tuple[int, ...]], hybrid_weight: float,
    decoder: str = "state_space_kalman",
) -> float:
    values = []
    for _, block in blocks:
        actions = _schedule(block, selector, model, static_sets, hybrid_weight)
        values.append(float(np.mean((_predictions(block, actions, model, decoder) - block[2:]) ** 2)))
    return float(np.mean(values))


def _select_static(
    blocks: Sequence[tuple[datetime, np.ndarray]], model: ForecastModel, decoder: str
) -> tuple[tuple[int, ...], float]:
    rows = [(_mean_loss(blocks, model, nodes, decoder), nodes) for nodes in combinations(range(12), 3)]
    return min(rows, key=lambda row: (row[0], row[1]))[1], min(row[0] for row in rows)


def _change_threshold(
    trace: BeijingPM25Trace, start: datetime, stop: datetime, quantile: float
) -> float:
    values = []
    for left in range(len(trace.timestamps) - 1):
        right = left + 1
        if (
            start <= trace.timestamps[left] < trace.timestamps[right] < stop
            and (trace.timestamps[right] - trace.timestamps[left]).total_seconds() == 3600
            and bool(trace.observed[[left, right]].all())
        ):
            values.append(float(np.mean(np.abs(trace.values[right] - trace.values[left]))))
    return float(np.quantile(values, quantile))


def _gain(candidate: float, reference: float) -> float:
    if not math.isfinite(candidate) or not math.isfinite(reference) or reference <= 0:
        raise ValueError("Beijing opportunity gain denominator is invalid")
    return (reference - candidate) / reference


def _interval(candidate: Sequence[float], reference: Sequence[float], seed: int) -> list[float]:
    left, right = np.asarray(candidate), np.asarray(reference)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(left), size=(4000, len(left)))
    gains = 1.0 - left[indices].mean(axis=1) / right[indices].mean(axis=1)
    return [float(row) for row in np.quantile(gains, (0.025, 0.975))]


def _drift(
    model_fit: BeijingPM25Trace, fit_start: datetime, fit_stop: datetime,
    audit: BeijingPM25Trace,
) -> dict:
    fit_rows = np.array([fit_start <= stamp < fit_stop for stamp in model_fit.timestamps])
    left = model_fit.values[fit_rows & model_fit.observed.all(axis=1)]
    right = audit.values[audit.observed.all(axis=1)]
    left_cov, right_cov = np.cov(left, rowvar=False), np.cov(right, rowvar=False)
    return {
        "complete_hour_counts": [len(left), len(right)],
        "station_mean_shift_l2": float(np.linalg.norm(right.mean(axis=0) - left.mean(axis=0))),
        "station_scale_ratio_min_max": [
            float(np.min(right.std(axis=0) / left.std(axis=0))),
            float(np.max(right.std(axis=0) / left.std(axis=0))),
        ],
        "covariance_relative_frobenius_change": float(
            np.linalg.norm(right_cov - left_cov) / np.linalg.norm(left_cov)
        ),
        "correlation_relative_frobenius_change": float(
            np.linalg.norm(np.corrcoef(right, rowvar=False) - np.corrcoef(left, rowvar=False))
            / np.linalg.norm(np.corrcoef(left, rowvar=False))
        ),
    }


def run_opportunity_audit(
    design_trace: BeijingPM25Trace, audit_trace: BeijingPM25Trace,
    config: Mapping[str, object], parent: Mapping[str, object],
) -> dict:
    if parent.get("decision") != config["parent"]["decision"]:
        raise ValueError("Beijing parent decision changed")
    source, task = config["source"], config["task"]
    ranges = {key: tuple(datetime.fromisoformat(row) for row in source[key]) for key in (
        "model_fit", "mechanism_fit", "mechanism_select", "consumed_audit",
    )}
    model = _fit_model(design_trace, ranges["model_fit"][1], config)
    quantum = float(task["pm25_quantum_ug_m3"])
    design, audit = _normalized(design_trace, model, quantum), _normalized(audit_trace, model, quantum)
    fit_blocks = _blocks(design, *ranges["model_fit"])
    mechanism_blocks = _blocks(design, *ranges["mechanism_fit"])
    selection_blocks = _blocks(design, *ranges["mechanism_select"])
    audit_blocks = _blocks(audit, *ranges["consumed_audit"])
    if [len(fit_blocks), len(mechanism_blocks), len(selection_blocks), len(audit_blocks)] != [229, 86, 66, 163]:
        raise ValueError("Beijing complete-block roster changed")
    static_cache, _ = _select_static(mechanism_blocks, model, "cache_linear")
    static_state, _ = _select_static(mechanism_blocks, model, "state_space_kalman")
    static_sets = {"static_cache_k3": static_cache, "static_state_space_k3": static_state}
    change = _change_threshold(
        design, ranges["model_fit"][0], ranges["model_fit"][1],
        float(task["change_threshold_quantile_fit_only"]),
    )
    hybrid_rows = []
    for weight in config["matrix"]["hybrid_covariance_weights"]:
        hybrid_rows.append((
            _selector_loss(
                mechanism_blocks, model,
                "causal_local_surprise_covariance_bid_topk", static_sets, float(weight),
            ),
            float(weight),
        ))
    hybrid_weight = min(hybrid_rows)[1]
    selection, _ = _evaluate(
        selection_blocks, model, static_sets, hybrid_weight, change,
        float(task["pollution_episode_threshold_ug_m3"]),
    )
    audit_result, losses = _evaluate(
        audit_blocks, model, static_sets, hybrid_weight, change,
        float(task["pollution_episode_threshold_ug_m3"]),
    )
    candidate_selector = min(
        config["matrix"]["candidate_selection_pool"],
        key=lambda name: (selection["arms"][f"{name}__state_space_kalman"]["full_field_mse"], name),
    )
    reference_selector = min(
        config["matrix"]["reference_selection_pool"],
        key=lambda name: (selection["arms"][f"{name}__state_space_kalman"]["full_field_mse"], name),
    )
    candidate_arm = f"{candidate_selector}__state_space_kalman"
    reference_arm = f"{reference_selector}__state_space_kalman"
    current_arm = "privileged_current_global_k3__state_space_kalman"
    future_arm = "noncausal_future_oracle_k3__state_space_kalman"
    candidate, reference = audit_result["arms"][candidate_arm], audit_result["arms"][reference_arm]
    interval = _interval(losses[candidate_arm], losses[reference_arm], 20260904)
    monthly = {
        month: _gain(
            audit_result["per_month"][candidate_arm][month]["full_field_mse"],
            audit_result["per_month"][reference_arm][month]["full_field_mse"],
        )
        for month in sorted(audit_result["per_month"][candidate_arm], key=int)
    }
    positive_months = sum(value > 0 for value in monthly.values())
    exact_reports = candidate["reports"] == reference["reports"] == len(audit_blocks) * 22 * 3
    legacy = config["legacy_reproduction"]
    legacy_local = audit_result["arms"]["legacy_local_quota__cache_linear"]["full_field_mse"]
    legacy_periodic = audit_result["arms"]["periodic_k3__cache_linear"]["full_field_mse"]
    tolerance = float(legacy["absolute_tolerance"])
    reproduced = (
        abs(legacy_local - float(legacy["expected_consumed_local_mse"])) <= tolerance
        and abs(legacy_periodic - float(legacy["expected_consumed_periodic_mse"])) <= tolerance
    )
    if not reproduced:
        raise RuntimeError("Beijing retained result did not reproduce")
    opportunity = {
        "selected_candidate": candidate_arm,
        "selected_reference": reference_arm,
        "relative_full_field_mse_gain": _gain(candidate["full_field_mse"], reference["full_field_mse"]),
        "relative_unreported_cell_mse_gain": _gain(candidate["unreported_cell_mse"], reference["unreported_cell_mse"]),
        "paired_block_relative_gain_interval_95": interval,
        "positive_months": positive_months,
        "monthly_relative_full_field_mse_gain": monthly,
        "exact_K3_report_match": exact_reports,
        "privileged_current_relative_gain": _gain(
            audit_result["arms"][current_arm]["full_field_mse"], reference["full_field_mse"]
        ),
        "noncausal_future_relative_gain": _gain(
            audit_result["arms"][future_arm]["full_field_mse"], reference["full_field_mse"]
        ),
        "candidate_capture_of_current_global_gap": (
            reference["full_field_mse"] - candidate["full_field_mse"]
        ) / max(reference["full_field_mse"] - audit_result["arms"][current_arm]["full_field_mse"], 1e-12),
    }
    decision_config = config["decision"]
    checks = {
        "material_full_field_gain": opportunity["relative_full_field_mse_gain"]
        >= float(decision_config["material_relative_mse_gain"]),
        "material_unreported_gain": opportunity["relative_unreported_cell_mse_gain"]
        >= float(decision_config["material_relative_mse_gain"]),
        "paired_interval_positive": interval[0] > 0,
        "positive_months": positive_months >= int(decision_config["minimum_positive_months"]),
        "exact_reports": exact_reports,
        "future_opportunity": opportunity["noncausal_future_relative_gain"]
        >= float(decision_config["minimum_future_oracle_gain"]),
    }
    decision = (
        "CAUSAL_LOCAL_INFORMATION_HEADROOM_PRESENT__DESIGN_PAID_COORDINATION"
        if all(checks.values())
        else "BEIJING_CONSUMED_AUDIT_REQUIRES_ROUTE_REWORK"
    )
    illegal_static, illegal_static_loss = _select_static(audit_blocks, model, "state_space_kalman")
    return {
        "schema": "autorole.beijing_pm25_consumed_opportunity_audit_result.v1",
        "decision": decision,
        "checks": checks,
        "legacy_reproduction": {
            "passed": reproduced, "local_mse": legacy_local, "periodic_mse": legacy_periodic,
        },
        "block_counts": {
            "model_fit": len(fit_blocks), "mechanism_fit": len(mechanism_blocks),
            "mechanism_select": len(selection_blocks), "consumed_audit": len(audit_blocks),
        },
        "model": {
            "fit_pairs": model.fit_pairs,
            "spectral_radius": float(max(abs(np.linalg.eigvals(model.weights)))),
            "change_threshold_normalized": change,
            "process_variance_min_max": [
                float(np.diag(model.process_covariance).min()),
                float(np.diag(model.process_covariance).max()),
            ],
        },
        "selection": {
            "hybrid_weight": hybrid_weight,
            "hybrid_fit_rows": [
                {"state_space_mse": loss, "covariance_weight": weight}
                for loss, weight in sorted(hybrid_rows, key=lambda row: row[1])
            ],
            "static_cache_nodes": [STATIONS[node] for node in static_cache],
            "static_state_space_nodes": [STATIONS[node] for node in static_state],
            "candidate_selector": candidate_selector,
            "reference_selector": reference_selector,
            "selection_period": selection,
        },
        "consumed_audit": audit_result,
        "opportunity": opportunity,
        "root_cause": {
            "same_legacy_actions_state_space_decoder_gain": _gain(
                audit_result["arms"]["legacy_local_quota__state_space_kalman"]["full_field_mse"],
                legacy_local,
            ),
            "candidate_same_actions_state_space_decoder_gain": _gain(
                candidate["full_field_mse"],
                audit_result["arms"][f"{candidate_selector}__cache_linear"]["full_field_mse"],
            ),
            "model_fit_to_consumed_drift": _drift(
                design, ranges["model_fit"][0], ranges["model_fit"][1], audit,
            ),
            "post_outcome_static_diagnostic": {
                "selectable": False,
                "nodes": [STATIONS[node] for node in illegal_static],
                "mse": illegal_static_loss,
                "gain_over_selected_reference": _gain(illegal_static_loss, reference["full_field_mse"]),
            },
        },
        "source_audit": {"design": design_trace.audit, "consumed_audit": audit_trace.audit},
        "boundaries": {
            "consumed_2015_only": True,
            "reserved_2016_03_to_2017_03_decoded": False,
            "all_nodes_sense_each_hour": True,
            "local_topk_uses_only_own_current_and_local_history_before_free_bid_ranking": True,
            "bid_coordination_and_network_cost_modeled": False,
            "privileged_current_and_future_oracles_are_nonselectable": True,
            "no_fresh_role_learner_radio_energy_firmware_hardware_or_deployment_claim": True,
        },
    }


__all__ = [
    "DECODERS", "DEFAULT_CONFIG", "SELECTORS", "load_opportunity_config",
    "run_opportunity_audit",
]
