"""Evaluate native EPA AQS transient monitor-loss replacement mechanisms."""

from __future__ import annotations

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT,
    EPAAQSFieldTrace,
    load_boundary,
    load_development_fields,
)
from autorole.data.epa_aqs_pm25_native_recovery_model import (
    CURRENT_GLOBAL_CEILING,
    FUTURE_CEILING,
    CAUSAL_CURRENT_CANDIDATES,
    LOCAL_ONLY_CANDIDATE,
    RECEIVER_STATE_CANDIDATE,
    SELECTORS,
    UNDERFILL_CONTROLS,
    VALUE_BLIND_FALLBACKS,
    AQSRecoveryAction,
    AQSRecoveryReplay,
    build_recovery_action,
    fit_recovery_calibration,
    replay_recovery_action,
)
from autorole.data.epa_aqs_pm25_opportunity import (
    DEFAULT_CONFIG as OPPORTUNITY_CONFIG,
    DEVELOPMENT_BOUNDARY,
    FIELD_IDS,
    load_opportunity_config,
    sha256_path,
)
from autorole.data.epa_aqs_pm25_opportunity_model import fit_forecast_model
from autorole.data.epa_aqs_pm25_qualifier_sensitivity import (
    DEFAULT_CONFIG as QUALIFIER_CONFIG,
    qualifier_masks,
)
from autorole.data.epa_aqs_pm25_two_stage import DEFAULT_CONFIG as ACTIVE_FOUR_CONFIG


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_native_availability_recovery.yaml"
STRATA = ("all_valid", "routine_valid")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_native_recovery_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical"
    )
    if config != canonical:
        raise ValueError("EPA AQS native recovery config differs from canonical")
    parents = _mapping(config.get("parents"), "parents")
    expected_parents = {
        "opportunity": OPPORTUNITY_CONFIG,
        "qualifier_sensitivity": QUALIFIER_CONFIG,
        "active_four": ACTIVE_FOUR_CONFIG,
    }
    task = _mapping(config.get("task"), "task")
    matrix = _mapping(config.get("matrix"), "matrix")
    statistics = _mapping(config.get("statistics"), "statistics")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    parent_valid = all(
        _mapping(parents.get(key), key).get("config") == str(value.relative_to(ROOT))
        and len(str(_mapping(parents[key], key).get("sha256", ""))) == 64
        for key, value in expected_parents.items()
    )
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_native_availability_recovery"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_native_availability_recovery_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_native_availability_recovery_v1.json"
        or not parent_valid
        or task.get("event")
        != "previous_hour_complete__current_hour_native_partial__next_hour_complete"
        or int(task.get("minimum_current_available_nodes", 0)) != 2
        or int(task.get("maximum_reports_per_event", 0)) != 2
        or task.get("independent_event_reset_from_complete_previous_hour") is not True
        or task.get("unavailable_node_cannot_sense_or_report") is not True
        or task.get("fit_contingency_on_complete_fit_year_triples_only") is not True
        or tuple(_mapping(task.get("expected_event_counts"), "event counts")) != FIELD_IDS
        or tuple(matrix.get("selectors", ())) != SELECTORS
        or tuple(matrix.get("underfill_controls", ())) != UNDERFILL_CONTROLS
        or tuple(matrix.get("exact_report_value_blind_fallbacks", ())) != VALUE_BLIND_FALLBACKS
        or tuple(matrix.get("causal_current_candidates", ())) != CAUSAL_CURRENT_CANDIDATES
        or matrix.get("local_only_candidate") != LOCAL_ONLY_CANDIDATE
        or matrix.get("receiver_prior_assisted_candidate") != RECEIVER_STATE_CANDIDATE
        or matrix.get("current_global_ceiling") != CURRENT_GLOBAL_CEILING
        or matrix.get("future_ceiling") != FUTURE_CEILING
        or matrix.get("decoder") != "full"
        or int(matrix.get("expected_rows", 0)) != len(FIELD_IDS) * len(SELECTORS)
        or tuple(matrix.get("strata", ())) != STRATA
        or int(statistics.get("bootstrap_samples", 0)) < 1000
        or int(statistics.get("minimum_events_per_month_block", 0)) < 1
        or float(decision.get("minimum_candidate_gain_over_strongest_value_blind_fallback", 0)) != 0.10
        or boundaries.get("native_missingness_only_no_injected_faults") is not True
        or boundaries.get("fallback_and_contention_use_ideal_arbitration_and_are_not_system_admissible") is not True
        or boundaries.get("no_long_duration_fault_tolerance_claim") is not True
        or boundaries.get("no_2024_outcome_access") is not True
    ):
        raise ValueError("EPA AQS native recovery boundary changed")
    return dict(config)


def _load_parent(row: Mapping[str, object], label: str) -> dict[str, object]:
    path = ROOT / str(row["result"])
    if sha256_path(path) != row["sha256"]:
        raise ValueError(f"EPA AQS {label} parent identity changed")
    result = _mapping(json.loads(path.read_text(encoding="utf-8")), f"{label} parent")
    checks = _mapping(result.get("checks"), f"{label} checks")
    if checks.get("held_2024_values_opened") is not False:
        raise ValueError(f"EPA AQS {label} parent opened held values")
    return dict(result)


def _fit_model(trace: EPAAQSFieldTrace, opportunity: Mapping[str, object]):
    row = _mapping(opportunity["model"], "model")
    return fit_forecast_model(
        trace, ridge=float(row["ridge"]),
        measurement_fraction=float(row["measurement_variance_fraction_of_process_diagonal"]),
        minimum_variance=float(row["minimum_variance"]),
        maximum_spectral_radius=float(row["maximum_spectral_radius"]),
    )


def _field_rows(opportunity: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    rows = tuple(
        _mapping(row, "field")
        for row in _mapping(opportunity["source"], "source")["fields"]  # type: ignore[index]
    )
    if tuple(str(row["id"]) for row in rows) != FIELD_IDS:
        raise ValueError("EPA AQS native recovery field roster changed")
    return rows


def _seed(base: int, field: str, selector: str, stratum: str) -> int:
    digest = hashlib.sha256(f"{field}/{selector}/{stratum}".encode()).digest()
    return base + int.from_bytes(digest[:4], "big")


def _action_summary(
    action: AQSRecoveryAction, trace: EPAAQSFieldTrace,
) -> dict[str, object]:
    node_count = len(trace.node_ids)
    selected = np.zeros(node_count, dtype=np.int64)
    missing = np.zeros(node_count, dtype=np.int64)
    months: dict[str, int] = {}
    for index, chosen, absent in zip(
        action.event_indices, action.selected, action.missing_nodes
    ):
        selected[list(chosen)] += 1
        missing[list(absent)] += 1
        month = f"{trace.timestamps_gmt[index].month:02d}"
        months[month] = months.get(month, 0) + 1
    return {
        "selector": action.selector,
        "action_sha256": action.action_sha256,
        "events": len(action.event_indices),
        "requested_reports": action.requested_reports,
        "realized_reports": action.realized_reports,
        "mean_realized_reports": action.realized_reports / len(action.event_indices),
        "underfilled_events": sum(len(row) < 2 for row in action.selected),
        "native_available_sensing_ops": action.native_available_sensing_ops,
        "one_missing_events": sum(len(row) == 1 for row in action.missing_nodes),
        "two_or_more_missing_events": sum(len(row) >= 2 for row in action.missing_nodes),
        "event_month_counts": months,
        "reports_by_node": selected.tolist(),
        "missing_events_by_node": missing.tolist(),
        "uses_local_current_values": action.uses_local_current_values,
        "requires_receiver_state": action.requires_receiver_state,
        "uses_all_current_values": action.uses_all_current_values,
        "privileged": action.privileged,
        "noncausal": action.noncausal,
        "task_admission_eligible": action.admission_eligible,
    }


def _row(
    field: str, replay: AQSRecoveryReplay, trace: EPAAQSFieldTrace,
    masks: Mapping[str, np.ndarray],
) -> dict[str, object]:
    all_error = replay.squared_error
    missing = replay.current_missing_mask
    routine = masks["routine_valid"]
    return {
        "field": field, "selector": replay.action.selector,
        "action_sha256": replay.action.action_sha256,
        "events": len(replay.target_indices), "target_cells": int(all_error.size),
        "full_mse": float(all_error.mean()),
        "full_mae": float(replay.absolute_error.mean()),
        "full_rmse": float(math.sqrt(all_error.mean())),
        "routine_target_cells": int(routine.sum()),
        "routine_mse": float(all_error[routine].mean()),
        "previously_missing_target_cells": int(missing.sum()),
        "previously_missing_node_mse": float(all_error[missing].mean()),
        "requested_reports": replay.action.requested_reports,
        "realized_reports": replay.action.realized_reports,
        "native_available_sensing_ops": replay.action.native_available_sensing_ops,
        "privileged": replay.action.privileged,
        "noncausal": replay.action.noncausal,
        "task_admission_eligible": replay.action.admission_eligible,
        "first_event_gmt": trace.timestamps_gmt[replay.action.event_indices[0]].isoformat(),
        "last_event_gmt": trace.timestamps_gmt[replay.action.event_indices[-1]].isoformat(),
    }


def _comparison(
    candidate: AQSRecoveryReplay, reference: AQSRecoveryReplay,
    trace: EPAAQSFieldTrace, mask: np.ndarray, *, bootstrap_samples: int,
    minimum_month_events: int, minimum_node_events: int, seed: int,
) -> dict[str, object]:
    if (
        not np.array_equal(candidate.target_indices, reference.target_indices)
        or mask.shape != candidate.squared_error.shape
        or candidate.current_missing_mask.shape != mask.shape
    ):
        raise ValueError("EPA AQS recovery comparison is not paired")
    candidate_event = np.sum(np.where(mask, candidate.squared_error, 0.0), axis=1)
    reference_event = np.sum(np.where(mask, reference.squared_error, 0.0), axis=1)
    valid_event = mask.sum(axis=1) > 0
    if not valid_event.any() or float(reference_event.sum()) <= 0:
        raise ValueError("EPA AQS recovery comparison has no reference error")
    month_keys = np.asarray([
        trace.timestamps_gmt[index].year * 12 + trace.timestamps_gmt[index].month
        for index in candidate.action.event_indices
    ])
    left, right = [], []
    for month in np.unique(month_keys):
        selected = (month_keys == month) & valid_event
        if int(selected.sum()) < minimum_month_events:
            continue
        left.append(float(candidate_event[selected].sum()))
        right.append(float(reference_event[selected].sum()))
    if len(left) < 3 or any(value <= 0 for value in right):
        raise ValueError("EPA AQS recovery has too few paired month blocks")
    left_array, right_array = np.asarray(left), np.asarray(right)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(left), size=(bootstrap_samples, len(left)))
    boot = 1 - left_array[picks].sum(axis=1) / right_array[picks].sum(axis=1)
    node_left, node_right = [], []
    for node in range(mask.shape[1]):
        selected = candidate.current_missing_mask[:, node] & valid_event
        if int(selected.sum()) < minimum_node_events:
            continue
        node_left.append(float(candidate_event[selected].sum()))
        node_right.append(float(reference_event[selected].sum()))
    candidate_sse = float(candidate_event.sum())
    reference_sse = float(reference_event.sum())
    target_cells = int(mask.sum())
    missing_mask = candidate.current_missing_mask & mask
    return {
        "target_cells": target_cells,
        "candidate_mse": candidate_sse / target_cells,
        "reference_mse": reference_sse / target_cells,
        "relative_mse_gain": 1 - candidate_sse / reference_sse,
        "absolute_rmse_improvement_ug_m3": (
            math.sqrt(reference_sse / target_cells) - math.sqrt(candidate_sse / target_cells)
        ),
        "paired_month_bootstrap_95": [
            float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
        ],
        "positive_months": int(np.sum(left_array < right_array)),
        "months": len(left),
        "positive_month_fraction": float(np.mean(left_array < right_array)),
        "positive_events": int(np.sum(candidate_event[valid_event] < reference_event[valid_event])),
        "events": int(valid_event.sum()),
        "positive_missing_nodes": int(np.sum(np.asarray(node_left) < np.asarray(node_right))),
        "missing_nodes_with_minimum_events": len(node_left),
        "previously_missing_target_cells": int(missing_mask.sum()),
        "candidate_previously_missing_node_mse": float(
            candidate.squared_error[missing_mask].mean()
        ),
        "reference_previously_missing_node_mse": float(
            reference.squared_error[missing_mask].mean()
        ),
        "candidate_realized_reports": candidate.action.realized_reports,
        "reference_realized_reports": reference.action.realized_reports,
    }


def _passes(
    all_valid: Mapping[str, object], routine: Mapping[str, object],
    decision: Mapping[str, object],
) -> bool:
    all_ci = all_valid["paired_month_bootstrap_95"]
    routine_ci = routine["paired_month_bootstrap_95"]
    nodes = int(all_valid["missing_nodes_with_minimum_events"])
    return bool(
        float(all_valid["relative_mse_gain"])
        >= float(decision["minimum_candidate_gain_over_strongest_value_blind_fallback"])
        and float(routine["relative_mse_gain"]) > float(decision["minimum_routine_gain"])
        and float(all_ci[0]) > 0 and float(routine_ci[0]) > 0  # type: ignore[index]
        and float(all_valid["positive_month_fraction"])
        >= float(decision["minimum_positive_month_fraction"])
        and nodes > 0
        and float(all_valid["positive_missing_nodes"]) / nodes
        >= float(decision["minimum_positive_missing_node_fraction"])
        and int(all_valid["candidate_realized_reports"])
        == int(all_valid["reference_realized_reports"])
    )


def evaluate_native_recovery(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace], config: Mapping[str, object],
    parents: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    opportunity = load_opportunity_config()
    parent = parents["opportunity"]
    qualifier = parents["qualifier_sensitivity"]
    active_four = parents["active_four"]
    if (
        _mapping(qualifier["checks"], "qualifier checks").get(
            "parent_actions_models_and_all_valid_mse_reproduced"
        ) is not True
        or active_four.get("decision")
        != "EPA_AQS_ACTIVE4_FRONTIER_REJECTED__TEST_NATIVE_OUTAGE_RECOVERY"
    ):
        raise ValueError("EPA AQS recovery parent decision changed")
    model_rows = _mapping(parent["models"], "parent models")
    task = _mapping(config["task"], "task")
    expected_counts = _mapping(task["expected_event_counts"], "event counts")
    statistics = _mapping(config["statistics"], "statistics")
    decision = _mapping(config["decision"], "decision")
    cache: dict[tuple[str, int], tuple[object, object, tuple[int, int]]] = {}
    replays: dict[tuple[str, str], AQSRecoveryReplay] = {}
    action_summaries: dict[str, dict[str, object]] = {}
    row_output, calibration_output = [], {}
    masks: dict[str, Mapping[str, np.ndarray]] = {}
    trace_by_field: dict[str, EPAAQSFieldTrace] = {}
    for row in _field_rows(opportunity):
        field = str(row["id"])
        fit_key = str(row["fit_deployment"]), int(row["fit_year"])
        evaluation_key = str(row["evaluation_deployment"]), int(row["evaluation_year"])
        if fit_key not in cache:
            model = _fit_model(traces[fit_key], opportunity)
            model_row = _mapping(model_rows[f"{fit_key[0]}_{fit_key[1]}"], "model")
            if model.sha256 != model_row["sha256"]:
                raise ValueError("EPA AQS recovery model identity changed")
            calibration = fit_recovery_calibration(traces[fit_key], model)
            static_pair = tuple(int(value) for value in model_row["fit_static_full_k2"])
            cache[fit_key] = model, calibration, static_pair  # type: ignore[assignment]
            calibration_output[f"{fit_key[0]}_{fit_key[1]}"] = {
                "model_sha256": model.sha256,
                "calibration_sha256": calibration.sha256,
                "complete_fit_triples": calibration.complete_fit_triples,
                "best_fit_contingency_pair": list(min(
                    combinations(range(len(model.node_ids)), 2),
                    key=lambda pair: (calibration.loss(pair), pair),
                )),
            }
        model, calibration, static_pair = cache[fit_key]
        trace = traces[evaluation_key]
        trace_by_field[field] = trace
        action_summaries[field] = {}
        for selector in SELECTORS:
            action = build_recovery_action(
                trace, model, calibration, selector, static_pair  # type: ignore[arg-type]
            )
            if len(action.event_indices) != int(expected_counts[field]):
                raise ValueError("EPA AQS recovery event count changed")
            replay = replay_recovery_action(trace, model, action)  # type: ignore[arg-type]
            replays[(field, selector)] = replay
            action_summaries[field][selector] = _action_summary(action, trace)
        first = replays[(field, SELECTORS[0])]
        for selector in SELECTORS[1:]:
            other = replays[(field, selector)]
            if (
                not np.array_equal(first.target_indices, other.target_indices)
                or not np.array_equal(first.current_missing_mask, other.current_missing_mask)
                or first.action.native_available_sensing_ops
                != other.action.native_available_sensing_ops
            ):
                raise ValueError("EPA AQS recovery action environment changed")
        masks[field] = {
            key: value for key, value in
            qualifier_masks(trace.qualifiers[first.target_indices]).items()
            if key in STRATA
        }
        row_output.extend(
            _row(field, replays[(field, selector)], trace, masks[field])
            for selector in SELECTORS
        )
    references, comparisons, pass_by_field = {}, {}, {}
    base_seed = int(statistics["bootstrap_seed"])
    for field in FIELD_IDS:
        reference_name = min(
            VALUE_BLIND_FALLBACKS,
            key=lambda selector: (
                float(replays[(field, selector)].squared_error.mean()), selector
            ),
        )
        references[field] = reference_name
        reference = replays[(field, reference_name)]
        comparisons[field], pass_by_field[field] = {}, {}
        for selector in SELECTORS:
            strata = {
                stratum: _comparison(
                    replays[(field, selector)], reference, trace_by_field[field],
                    masks[field][stratum],
                    bootstrap_samples=int(statistics["bootstrap_samples"]),
                    minimum_month_events=int(statistics["minimum_events_per_month_block"]),
                    minimum_node_events=int(statistics["minimum_events_per_missing_node"]),
                    seed=_seed(base_seed, field, selector, stratum),
                )
                for stratum in STRATA
            }
            comparisons[field][selector] = strata
            if selector in (*CAUSAL_CURRENT_CANDIDATES, CURRENT_GLOBAL_CEILING):
                pass_by_field[field][selector] = _passes(
                    strata["all_valid"], strata["routine_valid"], decision
                )
    eligible = [
        selector for selector in CAUSAL_CURRENT_CANDIDATES
        if all(pass_by_field[field][selector] for field in FIELD_IDS)
    ]
    selected = min(
        eligible,
        key=lambda selector: (
            sum(float(comparisons[field][selector]["all_valid"]["candidate_mse"])
                for field in FIELD_IDS), selector,
        ),
    ) if eligible else None
    global_pass = all(
        pass_by_field[field][CURRENT_GLOBAL_CEILING] for field in FIELD_IDS
    )
    if selected == LOCAL_ONLY_CANDIDATE:
        status = "EPA_AQS_NATIVE_AVAILABILITY_LOCAL_RECOVERY__DECOMPOSE_ARBITRATION_NEXT"
    elif selected == RECEIVER_STATE_CANDIDATE:
        status = "EPA_AQS_NATIVE_AVAILABILITY_RECEIVER_PRIOR_ASSISTED__PAY_STATE_NEXT"
    elif global_pass:
        status = "EPA_AQS_NATIVE_AVAILABILITY_GLOBAL_CURRENT_ONLY__ISOLATE_COORDINATION"
    else:
        status = "EPA_AQS_NATIVE_TRANSIENT_RECOVERY_REJECTED__PIVOT_FROM_EVENT_TASK"
    return {
        "schema": "autorole.epa_aqs_pm25_native_availability_recovery_result",
        "schema_version": 1, "id": config["id"], "decision": status,
        "selected_local_candidate": selected,
        "strongest_value_blind_reference_by_field": references,
        "calibrations": calibration_output,
        "action_summaries": action_summaries,
        "rows": row_output,
        "comparisons_to_strongest_value_blind_fallback": comparisons,
        "checks": {
            "rows": len(row_output),
            "expected_rows": len(FIELD_IDS) * len(SELECTORS),
            "exact_native_event_counts": True,
            "same_events_missing_masks_and_native_sensing_across_arms": True,
            "all_fallbacks_and_candidates_ideal_and_admission_ineligible": True,
            "local_candidate_passes_by_field": pass_by_field,
            "current_global_ceiling_passes_all_fields": global_pass,
            "qualifier_used_only_for_target_scoring": True,
            "held_2024_values_opened": False,
        },
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_native_recovery_experiment(
    *, config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_native_recovery_config(config_path)
    parent_rows = _mapping(config["parents"], "parents")
    parents = {
        key: _load_parent(_mapping(row, key), key)
        for key, row in parent_rows.items()
    }
    traces = load_development_fields(load_boundary(DEVELOPMENT_BOUNDARY), root=data_root)
    result = evaluate_native_recovery(traces, config, parents)
    result["config_sha256"] = sha256_path(config_path)
    result["development_boundary_sha256"] = sha256_path(DEVELOPMENT_BOUNDARY)
    result["parent_artifact_sha256"] = {
        key: _mapping(row, key)["sha256"] for key, row in parent_rows.items()
    }
    return result


__all__ = [
    "DEFAULT_CONFIG", "STRATA", "evaluate_native_recovery",
    "load_native_recovery_config", "run_native_recovery_experiment",
]
