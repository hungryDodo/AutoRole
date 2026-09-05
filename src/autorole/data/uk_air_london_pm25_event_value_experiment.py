"""Development-only UK-AIR matched-sensing root-cause experiment."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.uk_air_london_pm25 import load_uk_air_london_pm25
from autorole.data.uk_air_london_pm25_context import (
    UKAirDecode,
    build_event_trace,
    decode_trace,
)
from autorole.data.uk_air_london_pm25_context_fit import (
    calibrate_context_cutoff,
    calibrate_fixed_threshold,
    fit_context_model,
    fit_missing_field_model,
)
from autorole.data.uk_air_london_pm25_event_value import (
    build_fit_sensing_schedule,
    build_report_all_sensed,
    compare_event_value,
    daily_station_metrics,
    fit_sensing_budget,
)
from autorole.data.uk_air_london_pm25_source import DEFAULT_DATA_ROOT, SITE_IDS


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/uk_air_london_pm25_event_value.yaml"
BOUNDARY = ROOT / "configs/tasks/uk_air_london_pm25_transfer_boundary.yaml"
PARENT_RESULT = ROOT / "outputs/p1r_uk_air/uk_air_london_pm25_context_transfer_v1.json"
PARENT_CONFIG = ROOT / "configs/tasks/uk_air_london_pm25_context_transfer.yaml"
PARENT_RESULT_SHA256 = "423918e0e7442c2d7a2abfcbfa438ce19c89d26f9cc05618180a97d9825ad9cf"
PHASE_YEARS = {
    "mechanism_selection_2022": 2022,
    "development_replication_2023": 2023,
}
POLICIES = (
    "portable_local_state",
    "portable_report_all_sensed",
    "scheduled_fit_sensing_periodic",
    "scheduled_fit_sensing_covariance",
)
REFERENCES = POLICIES[2:]


def sha256_path(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_event_value_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical config"
    )
    if config != canonical:
        raise ValueError("UK-AIR event-value config differs from canonical")
    parent = _mapping(config.get("parent"), "parent")
    source = _mapping(config.get("source"), "source")
    fit = _mapping(config.get("fit"), "fit")
    matrix = _mapping(config.get("matrix"), "matrix")
    statistics = _mapping(config.get("statistics"), "statistics")
    decision = _mapping(config.get("decision"), "decision")
    interpretation = _mapping(config.get("interpretation"), "interpretation")
    if (
        config.get("schema") != "autorole.uk_air_london_pm25_event_value"
        or config.get("schema_version") != 1
        or config.get("id") != "uk_air_london_pm25_event_value_v1"
        or config.get("output_json")
        != "outputs/p1r_uk_air/uk_air_london_pm25_event_value_v1.json"
        or parent.get("result")
        != "outputs/p1r_uk_air/uk_air_london_pm25_context_transfer_v1.json"
        or parent.get("result_sha256") != PARENT_RESULT_SHA256
        or parent.get("config_sha256") != sha256_path(PARENT_CONFIG)
        or source.get("boundary_sha256") != sha256_path(BOUNDARY)
        or tuple(source.get("stations", ())) != SITE_IDS
        or tuple(source.get(key) for key in (
            "fit_year", "mechanism_selection_year",
            "development_replication_year", "held_year",
        )) != (2021, 2022, 2023, 2024)
        or source.get("held_values_opened") is not False
        or int(fit.get("expected_portable_requested_node_steps", 0)) != 14040
        or int(fit.get("expected_source_steps", 0)) != 8759
        or int(fit.get("expected_node_count", 0)) != 5
        or tuple(matrix.get("phases", ())) != tuple(PHASE_YEARS)
        or tuple(matrix.get("policies", ())) != POLICIES
        or matrix.get("decoder") != "full"
        or int(matrix.get("expected_rows", 0)) != 8
        or matrix.get("report_all_sensed_preserves_candidate_sensing_mask") is not True
        or tuple(statistics.get("metrics", ())) != ("post", "pre")
        or tuple(statistics.get("losses", ())) != ("mse", "mae")
        or int(statistics.get("day_block_steps", 0)) != 24
        or float(statistics.get("health_threshold_ug_m3", 0)) != 15.0
        or decision.get("candidate") != "portable_report_all_sensed"
        or tuple(decision.get("references", ())) != REFERENCES
        or interpretation.get("2024_remains_unopened_for_both_outcomes_in_this_run")
        is not True
    ):
        raise ValueError("UK-AIR event-value config changed")
    return dict(config)


def _load_parent(config: Mapping[str, object]) -> dict[str, object]:
    parent_config = _mapping(config["parent"], "parent")
    if sha256_path(PARENT_RESULT) != parent_config["result_sha256"]:
        raise ValueError("UK-AIR parent result identity changed")
    parent = json.loads(PARENT_RESULT.read_text(encoding="utf-8"))
    if (
        parent.get("schema") != "autorole.uk_air_london_pm25_context_transfer_result"
        or parent.get("decision")
        != "UK_AIR_PORTABLE_CONTEXT_NOT_REPLICATED__KEEP_2024_UNOPENED"
        or parent.get("held_values_opened") is not False
        or parent.get("config_sha256") != parent_config["config_sha256"]
        or parent.get("source_boundary_sha256")
        != _mapping(config["source"], "source")["boundary_sha256"]
    ):
        raise ValueError("UK-AIR parent result is not the retained failed frontier")
    return parent


def _fit_models(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps,
    fit: Mapping[str, object],
):
    field = fit_missing_field_model(
        values,
        observed,
        covariance_shrinkage=float(fit["covariance_shrinkage"]),
        measurement_fraction=float(fit["measurement_fraction"]),
        minimum_variance=float(fit["minimum_variance"]),
        minimum_pairs=int(fit["minimum_pairs"]),
    )
    threshold, achieved = calibrate_fixed_threshold(
        values,
        observed,
        timestamps,
        field,
        target_report_rate=float(fit["target_fixed_burst_report_rate"]),
    )
    model = fit_context_model(
        values,
        observed,
        timestamps,
        field,
        threshold,
        group="portable_local_state",
        ridge=float(fit["context_ridge"]),
    )
    calibration = calibrate_context_cutoff(
        values,
        observed,
        timestamps,
        field,
        threshold,
        model,
        overall_cap=float(fit["overall_sensing_ratio_cap"]),
        block_cap=float(fit["maximum_28_day_block_sensing_ratio"]),
        block_steps=int(fit["sensing_block_steps"]),
        quantile_count=int(fit["candidate_score_quantiles"]),
    )
    return field, threshold, achieved, model, calibration


def _assert_parent_fit(parent: Mapping[str, object], field, threshold, achieved, model, calibration) -> None:
    saved_field = _mapping(parent["field_model"], "parent field model")
    for key, actual in (
        ("mean", field.mean),
        ("alpha", field.alpha),
        ("initial_covariance", field.initial_covariance),
        ("process_covariance", field.process_covariance),
        ("measurement_variance", field.measurement_variance),
    ):
        if not np.array_equal(np.asarray(saved_field[key]), actual):
            raise ValueError(f"UK-AIR parent {key} does not reproduce")
    parent_model = _mapping(_mapping(parent["models"], "models")[model.group], "model")
    parent_calibration = _mapping(
        _mapping(parent["calibrations"], "calibrations")[model.group], "calibration"
    )
    if (
        float(parent["event_threshold"]) != threshold
        or float(parent["fit_fixed_burst_report_rate"]) != achieved
        or parent_model.get("sha256") != model.sha256
        or float(parent_calibration.get("cutoff", -1)) != calibration.cutoff
        or parent_calibration.get("action_sha256") != calibration.action_sha256
    ):
        raise ValueError("UK-AIR parent fit identity does not reproduce")


def _parent_row(parent: Mapping[str, object], phase: str) -> Mapping[str, object]:
    matches = [
        row for row in parent["rows"]
        if row["phase"] == phase
        and row["policy"] == "portable_local_state"
        and row["decoder"] == "full"
    ]
    if len(matches) != 1:
        raise ValueError("UK-AIR parent portable row is not unique")
    return matches[0]


def _assert_parent_row(parent: Mapping[str, object], phase: str, result: UKAirDecode) -> None:
    saved = _parent_row(parent, phase)
    for key in (
        "action_sha256", "post_mse", "pre_mse", "post_sse", "pre_sse", "n",
        "reports", "sensing_requested", "sensing_realized", "reported_n", "unreported_n",
    ):
        if result.summary[key] != saved[key]:
            raise ValueError(f"UK-AIR parent row does not reproduce: {phase}/{key}")


def _phase(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps,
    field,
    threshold: float,
    model,
    cutoff: float,
    budget,
    *,
    phase: str,
    statistics: Mapping[str, object],
    seed_offset: int,
) -> tuple[list[dict[str, object]], dict[str, UKAirDecode], dict, dict]:
    sparse = build_event_trace(
        values,
        observed,
        timestamps,
        field,
        threshold,
        policy="portable_local_state",
        model=model,
        cutoff=cutoff,
    )
    traces = {
        "portable_local_state": sparse,
        "portable_report_all_sensed": build_report_all_sensed(sparse, observed),
        **{
            policy: build_fit_sensing_schedule(observed, field, budget, policy=policy)
            for policy in REFERENCES
        },
    }
    if not np.array_equal(
        traces["portable_local_state"].sensing_requested,
        traces["portable_report_all_sensed"].sensing_requested,
    ):
        raise RuntimeError("UK-AIR information ceiling changed the sensing mask")
    for reference in REFERENCES:
        if int(traces[reference].sensing_requested[1:].sum()) != budget.requested_node_steps:
            raise RuntimeError("UK-AIR matched schedule missed the fit sensing budget")
    decoded = {
        policy: decode_trace(values, observed, field, trace, decoder="full", block_steps=24)
        for policy, trace in traces.items()
    }
    rows = [{"phase": phase, **dict(decoded[policy].summary)} for policy in POLICIES]
    comparisons: dict[str, object] = {}
    seed = int(statistics["paired_day_bootstrap_seed"]) + seed_offset
    for candidate_index, candidate in enumerate(POLICIES[:2]):
        comparisons[candidate] = {}
        for reference_index, reference in enumerate(REFERENCES):
            comparisons[candidate][reference] = {}
            for metric_index, metric in enumerate(statistics["metrics"]):
                comparisons[candidate][reference][metric] = {}
                for loss_index, loss in enumerate(statistics["losses"]):
                    comparisons[candidate][reference][metric][loss] = compare_event_value(
                        decoded[candidate],
                        decoded[reference],
                        values,
                        observed,
                        metric=str(metric),
                        loss=str(loss),
                        block_steps=int(statistics["day_block_steps"]),
                        bootstrap_samples=int(statistics["paired_day_bootstrap_samples"]),
                        bootstrap_seed=(
                            seed + candidate_index * 100 + reference_index * 20
                            + metric_index * 2 + loss_index
                        ),
                        health_threshold_ug_m3=float(statistics["health_threshold_ug_m3"]),
                        trim_fraction=float(statistics["trim_fraction_by_reference_day_loss"]),
                    )
    daily = {
        policy: {
            metric: daily_station_metrics(
                result,
                values,
                observed,
                metric=str(metric),
                health_threshold_ug_m3=float(statistics["health_threshold_ug_m3"]),
                minimum_observed_hours=int(
                    statistics["minimum_observed_hours_per_station_day"]
                ),
            )
            for metric in statistics["metrics"]
        }
        for policy, result in decoded.items()
    }
    return rows, decoded, comparisons, daily


def _decision_checks(
    config: Mapping[str, object],
    decoded: Mapping[str, Mapping[str, UKAirDecode]],
    comparisons: Mapping[str, object],
    daily: Mapping[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]], bool]:
    decision = _mapping(config["decision"], "decision")
    candidate = str(decision["candidate"])
    metric_checks: list[dict[str, object]] = []
    daily_checks: list[dict[str, object]] = []
    for phase in PHASE_YEARS:
        candidate_summary = decoded[phase][candidate].summary
        for reference in REFERENCES:
            reference_summary = decoded[phase][reference].summary
            work_ok = (
                int(candidate_summary["sensing_requested"])
                <= int(reference_summary["sensing_requested"])
                and int(candidate_summary["reports"]) <= int(reference_summary["reports"])
            )
            for metric in config["statistics"]["metrics"]:
                for loss in config["statistics"]["losses"]:
                    row = comparisons[phase][candidate][reference][metric][loss]
                    checks = {
                        "relative_gain": float(row["relative_loss_gain"])
                        > float(decision["minimum_relative_loss_gain"]),
                        "bootstrap": float(row["paired_block_bootstrap_95"][0]) > 0,
                        "positive_days": float(row["positive_block_fraction"])
                        >= float(decision["minimum_positive_day_fraction"]),
                        "positive_nodes": int(row["positive_nodes"])
                        >= int(decision["minimum_positive_nodes"]),
                        "high_regime": float(
                            row["at_or_above_threshold"]["relative_loss_gain"]
                        ) > 0,
                        "low_regime": float(row["below_threshold"]["relative_loss_gain"]) > 0,
                        "trimmed": float(row["trimmed_relative_loss_gain"]) > 0,
                        "work": work_ok,
                    }
                    metric_checks.append({
                        "phase": phase,
                        "reference": reference,
                        "metric": metric,
                        "loss": loss,
                        "checks": checks,
                        "passed": all(checks.values()),
                    })
                candidate_daily = daily[phase][candidate][metric]
                reference_daily = daily[phase][reference][metric]
                checks = {
                    "mse_nonincrease": candidate_daily["mse"] <= reference_daily["mse"],
                    "mae_nonincrease": candidate_daily["mae"] <= reference_daily["mae"],
                    "recall_nondecrease": candidate_daily["recall"] >= reference_daily["recall"],
                }
                daily_checks.append({
                    "phase": phase,
                    "reference": reference,
                    "metric": metric,
                    "checks": checks,
                    "passed": all(checks.values()),
                })
    passed = all(row["passed"] for row in (*metric_checks, *daily_checks))
    return metric_checks, daily_checks, passed


def run_event_value_experiment(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_event_value_config(config_path)
    parent = _load_parent(config)
    boundary = yaml.safe_load(BOUNDARY.read_text(encoding="utf-8"))
    source = load_uk_air_london_pm25(boundary, root=data_root, years=(2021, 2022, 2023))
    arrays = {
        year: (
            source.values[source.year_slices[year]],
            source.observed[source.year_slices[year]],
            source.timestamps[source.year_slices[year]],
        )
        for year in (2021, 2022, 2023)
    }
    field, threshold, achieved, model, calibration = _fit_models(
        *arrays[2021], _mapping(config["fit"], "fit")
    )
    _assert_parent_fit(parent, field, threshold, achieved, model, calibration)
    fit_trace = build_event_trace(
        *arrays[2021],
        field,
        threshold,
        policy="portable_local_state",
        model=model,
        cutoff=calibration.cutoff,
    )
    budget = fit_sensing_budget(fit_trace)
    fit = _mapping(config["fit"], "fit")
    if (
        budget.requested_node_steps != int(fit["expected_portable_requested_node_steps"])
        or budget.source_steps != int(fit["expected_source_steps"])
        or budget.node_count != int(fit["expected_node_count"])
        or budget.source_action_sha256 != calibration.action_sha256
    ):
        raise ValueError("UK-AIR portable fit sensing budget changed")
    rows: list[dict[str, object]] = []
    decoded: dict[str, dict[str, UKAirDecode]] = {}
    comparisons: dict[str, object] = {}
    daily: dict[str, object] = {}
    statistics = _mapping(config["statistics"], "statistics")
    for phase_index, (phase, year) in enumerate(PHASE_YEARS.items()):
        phase_rows, phase_decoded, phase_comparisons, phase_daily = _phase(
            *arrays[year],
            field,
            threshold,
            model,
            calibration.cutoff,
            budget,
            phase=phase,
            statistics=statistics,
            seed_offset=phase_index * 1000,
        )
        _assert_parent_row(parent, phase, phase_decoded["portable_local_state"])
        rows.extend(phase_rows)
        decoded[phase] = phase_decoded
        comparisons[phase] = phase_comparisons
        daily[phase] = phase_daily
    if len(rows) != int(_mapping(config["matrix"], "matrix")["expected_rows"]):
        raise RuntimeError("UK-AIR event-value matrix is incomplete")
    metric_checks, daily_checks, passed = _decision_checks(
        config, decoded, comparisons, daily
    )
    decision = _mapping(config["decision"], "decision")
    return {
        "schema": "autorole.uk_air_london_pm25_event_value_result",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path)),
        "config_sha256": sha256_path(config_path),
        "parent_result": str(PARENT_RESULT.relative_to(ROOT)),
        "parent_result_sha256": sha256_path(PARENT_RESULT),
        "source_boundary_sha256": sha256_path(BOUNDARY),
        "source_audit": source.audit,
        "fit_year": 2021,
        "mechanism_selection_year": 2022,
        "development_replication_year": 2023,
        "held_year": 2024,
        "held_values_opened": False,
        "fit_identity": {
            "event_threshold": threshold,
            "fixed_burst_report_rate": achieved,
            "field_mean": field.mean.tolist(),
            "field_alpha": field.alpha.tolist(),
            "model_sha256": model.sha256,
            "model_cutoff": calibration.cutoff,
            "model_action_sha256": calibration.action_sha256,
            "sensing_budget": {
                "requested_node_steps": budget.requested_node_steps,
                "source_steps": budget.source_steps,
                "node_count": budget.node_count,
                "requested_per_step": budget.requested_per_step,
            },
        },
        "rows": rows,
        "comparisons": comparisons,
        "daily_station_metrics": daily,
        "checks": {
            "metric": metric_checks,
            "daily_station": daily_checks,
            "metric_passed": sum(row["passed"] for row in metric_checks),
            "metric_total": len(metric_checks),
            "daily_station_passed": sum(row["passed"] for row in daily_checks),
            "daily_station_total": len(daily_checks),
            "all_passed": passed,
            "system_admission_evaluated": False,
            "held_opened": False,
        },
        "decision": decision["on_pass"] if passed else decision["on_failure"],
        "claim_boundary": config["interpretation"],
    }


__all__ = [
    "DEFAULT_CONFIG",
    "load_event_value_config",
    "run_event_value_experiment",
    "sha256_path",
]
