"""Development-year UK-AIR context-transfer matrix and decision logic."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.indoor_spatial_patterns_context_transfer import CONTEXT_GROUPS
from autorole.data.uk_air_london_pm25 import load_uk_air_london_pm25
from autorole.data.uk_air_london_pm25_context import (
    DECODERS,
    POLICIES,
    UKAirDecode,
    build_event_trace,
    build_scheduled_trace,
    decode_trace,
)
from autorole.data.uk_air_london_pm25_context_fit import (
    UKAirContextCalibration,
    calibrate_context_cutoff,
    calibrate_fixed_threshold,
    fit_context_model,
    fit_missing_field_model,
)
from autorole.data.uk_air_london_pm25_source import DEFAULT_DATA_ROOT, SITE_IDS


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/uk_air_london_pm25_context_transfer.yaml"
BOUNDARY = ROOT / "configs/tasks/uk_air_london_pm25_transfer_boundary.yaml"
SCHEDULES = tuple(policy for policy in POLICIES if policy.startswith("scheduled_"))
METRICS = ("post", "pre")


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


def load_context_transfer_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical config"
    )
    if config != canonical:
        raise ValueError("UK-AIR context-transfer config differs from canonical")
    source = _mapping(config.get("source"), "source")
    fit = _mapping(config.get("fit"), "fit")
    matrix = _mapping(config.get("matrix"), "matrix")
    statistics = _mapping(config.get("statistics"), "statistics")
    decision = _mapping(config.get("decision"), "decision")
    interpretation = _mapping(config.get("interpretation"), "interpretation")
    if (
        config.get("schema") != "autorole.uk_air_london_pm25_context_transfer"
        or config.get("schema_version") != 1
        or config.get("id") != "uk_air_london_pm25_context_transfer_v1"
        or config.get("output_json")
        != "outputs/p1r_uk_air/uk_air_london_pm25_context_transfer_v1.json"
        or source.get("boundary")
        != "configs/tasks/uk_air_london_pm25_transfer_boundary.yaml"
        or source.get("boundary_sha256") != sha256_path(BOUNDARY)
        or tuple(source.get("stations", ())) != SITE_IDS
        or tuple(source.get(key) for key in (
            "fit_year", "mechanism_selection_year",
            "development_replication_year", "held_year",
        )) != (2021, 2022, 2023, 2024)
        or source.get("held_values_opened") is not False
        or float(fit.get("target_fixed_burst_report_rate", 0)) != 0.20
        or tuple(fit.get("context_groups", ())) != CONTEXT_GROUPS
        or float(fit.get("overall_sensing_ratio_cap", 0)) != 0.85
        or float(fit.get("maximum_28_day_block_sensing_ratio", 0)) != 0.90
        or int(fit.get("sensing_block_steps", 0)) != 672
        or int(fit.get("candidate_score_quantiles", 0)) != 100
        or tuple(matrix.get("phases", ()))
        != ("mechanism_selection_2022", "development_replication_2023")
        or tuple(matrix.get("policies", ())) != POLICIES
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows", 0)) != 28
        or matrix.get("action_trace_is_frozen_once_before_decoder_fork") is not True
        or int(statistics.get("paired_day_bootstrap_samples", 0)) != 4000
        or int(statistics.get("day_block_steps", 0)) != 24
        or decision.get("primary_candidate") != "portable_local_state"
        or float(decision.get("minimum_fraction_of_fixed_burst_gain", 0)) != 0.80
        or float(decision.get("maximum_sensing_ratio_to_fixed_burst", 0)) != 0.85
        or int(decision.get("minimum_positive_nodes", 0)) != 4
        or decision.get("require_pre_and_post_metrics") is not True
        or decision.get("require_both_decoders_and_both_development_years") is not True
        or interpretation.get("2024_may_be_opened_only_after_a_committed_pass_and_frozen_confirmation_config")
        is not True
    ):
        raise ValueError("UK-AIR context-transfer contract changed")
    return dict(config)


def _paired(
    candidate: UKAirDecode,
    reference: UKAirDecode,
    *,
    metric: str,
    samples: int,
    seed: int,
) -> dict[str, object]:
    if metric not in METRICS:
        raise ValueError("invalid UK-AIR paired metric")
    key = f"{metric}_sse"
    left = np.asarray([row[key] for row in candidate.summary["blocks"]], dtype=float)
    right = np.asarray([row[key] for row in reference.summary["blocks"]], dtype=float)
    left_n = np.asarray([row["n"] for row in candidate.summary["blocks"]], dtype=int)
    right_n = np.asarray([row["n"] for row in reference.summary["blocks"]], dtype=int)
    if (
        left.shape != right.shape
        or not len(left)
        or np.any(right <= 0)
        or not np.array_equal(left_n, right_n)
    ):
        raise ValueError("UK-AIR paired blocks or denominators differ")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(left), size=(samples, len(left)))
    gains = 1 - left[picks].sum(axis=1) / right[picks].sum(axis=1)
    candidate_mse = float(candidate.summary[f"{metric}_mse"])
    reference_mse = float(reference.summary[f"{metric}_mse"])
    node_left = np.asarray(candidate.summary[f"node_{metric}_sse"])
    node_right = np.asarray(reference.summary[f"node_{metric}_sse"])
    return {
        "metric": metric,
        "relative_mse_gain": 1 - candidate_mse / reference_mse,
        "absolute_rmse_improvement_ug_m3": (
            float(reference.summary[f"{metric}_rmse_ug_m3"])
            - float(candidate.summary[f"{metric}_rmse_ug_m3"])
        ),
        "positive_days": int(np.sum(left < right)),
        "days": len(left),
        "positive_day_fraction": float(np.mean(left < right)),
        "paired_day_bootstrap_95": [
            float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))
        ],
        "positive_nodes": int(np.sum(node_left < node_right)),
        "nodes": len(node_left),
    }


def _phase(
    values: np.ndarray,
    observed: np.ndarray,
    timestamps,
    field,
    threshold: float,
    models: Mapping[str, object],
    calibrations: Mapping[str, UKAirContextCalibration],
    *,
    phase: str,
    block_steps: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, object]], dict[str, dict[str, UKAirDecode]], dict]:
    traces = {
        "periodic_event_no_burst": build_event_trace(
            values, observed, timestamps, field, threshold,
            policy="periodic_event_no_burst",
        ),
        "fixed_burst1": build_event_trace(
            values, observed, timestamps, field, threshold, policy="fixed_burst1"
        ),
        **{
            group: build_event_trace(
                values, observed, timestamps, field, threshold, policy=group,
                model=models[group], cutoff=calibrations[group].cutoff,
            )
            for group in CONTEXT_GROUPS
        },
        **{
            policy: build_scheduled_trace(observed, field, policy=policy)
            for policy in SCHEDULES
        },
    }
    decoded = {
        decoder: {
            policy: decode_trace(
                values, observed, field, trace, decoder=decoder, block_steps=block_steps
            )
            for policy, trace in traces.items()
        }
        for decoder in DECODERS
    }
    rows = [
        {"phase": phase, **dict(decoded[decoder][policy].summary)}
        for decoder in DECODERS for policy in POLICIES
    ]
    comparisons: dict[str, object] = {}
    for decoder_index, decoder in enumerate(DECODERS):
        comparisons[decoder] = {}
        base = decoded[decoder]["periodic_event_no_burst"]
        fixed = decoded[decoder]["fixed_burst1"]
        for metric_index, metric in enumerate(METRICS):
            offset = decoder_index * 100 + metric_index * 10
            fixed_row = _paired(
                fixed, base, metric=metric, samples=bootstrap_samples,
                seed=bootstrap_seed + offset,
            )
            comparisons[decoder][metric] = {"fixed_burst1_vs_no_burst": fixed_row}
            for group_index, group in enumerate(CONTEXT_GROUPS, 1):
                row = _paired(
                    decoded[decoder][group], base, metric=metric,
                    samples=bootstrap_samples, seed=bootstrap_seed + offset + group_index,
                )
                fixed_gain = float(fixed_row["relative_mse_gain"])
                row.update({
                    "fraction_of_fixed_burst_gain": (
                        float(row["relative_mse_gain"]) / fixed_gain
                        if fixed_gain > 0 else -1.0
                    ),
                    "sensing_ratio_to_fixed_burst": (
                        int(decoded[decoder][group].summary["sensing_requested"])
                        / int(fixed.summary["sensing_requested"])
                    ),
                    "report_ratio_to_fixed_burst": (
                        int(decoded[decoder][group].summary["reports"])
                        / int(fixed.summary["reports"])
                    ),
                })
                comparisons[decoder][metric][f"{group}_vs_no_burst"] = row
    return rows, decoded, comparisons


def _model_summary(model) -> dict[str, object]:
    return {
        "group": model.group,
        "fit_examples": model.fit_examples,
        "fit_positive_fraction": model.fit_positive_fraction,
        "fit_auc": model.fit_auc,
        "fit_brier": model.fit_brier,
        "sha256": model.sha256,
    }


def run_context_transfer_experiment(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_context_transfer_config(config_path)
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
    fit_cfg = config["fit"]
    fit_values, fit_observed, fit_times = arrays[2021]
    field = fit_missing_field_model(
        fit_values,
        fit_observed,
        covariance_shrinkage=float(fit_cfg["covariance_shrinkage"]),
        measurement_fraction=float(fit_cfg["measurement_fraction"]),
        minimum_variance=float(fit_cfg["minimum_variance"]),
        minimum_pairs=int(fit_cfg["minimum_pairs"]),
    )
    threshold, achieved_rate = calibrate_fixed_threshold(
        fit_values, fit_observed, fit_times, field,
        target_report_rate=float(fit_cfg["target_fixed_burst_report_rate"]),
    )
    models = {
        group: fit_context_model(
            fit_values, fit_observed, fit_times, field, threshold, group=group,
            ridge=float(fit_cfg["context_ridge"]),
        )
        for group in CONTEXT_GROUPS
    }
    calibrations = {
        group: calibrate_context_cutoff(
            fit_values, fit_observed, fit_times, field, threshold, models[group],
            overall_cap=float(fit_cfg["overall_sensing_ratio_cap"]),
            block_cap=float(fit_cfg["maximum_28_day_block_sensing_ratio"]),
            block_steps=int(fit_cfg["sensing_block_steps"]),
            quantile_count=int(fit_cfg["candidate_score_quantiles"]),
        )
        for group in CONTEXT_GROUPS
    }
    phases = {
        "mechanism_selection_2022": arrays[2022],
        "development_replication_2023": arrays[2023],
    }
    statistics = config["statistics"]
    rows: list[dict[str, object]] = []
    decoded: dict[str, dict[str, dict[str, UKAirDecode]]] = {}
    comparisons: dict[str, object] = {}
    for phase_index, (phase, phase_arrays) in enumerate(phases.items()):
        phase_rows, phase_decoded, phase_comparisons = _phase(
            *phase_arrays, field, threshold, models, calibrations, phase=phase,
            block_steps=int(statistics["day_block_steps"]),
            bootstrap_samples=int(statistics["paired_day_bootstrap_samples"]),
            bootstrap_seed=int(statistics["paired_day_bootstrap_seed"]) + phase_index * 1000,
        )
        rows.extend(phase_rows)
        decoded[phase] = phase_decoded
        comparisons[phase] = phase_comparisons
    if len(rows) != int(config["matrix"]["expected_rows"]):
        raise RuntimeError("UK-AIR context-transfer matrix is incomplete")

    selected_schedules: dict[str, object] = {}
    schedule_checks: list[bool] = []
    selection = "mechanism_selection_2022"
    replication = "development_replication_2023"
    for decoder_index, decoder in enumerate(DECODERS):
        selected_schedules[decoder] = {}
        for metric_index, metric in enumerate(METRICS):
            selected = min(
                SCHEDULES,
                key=lambda policy: (
                    float(decoded[selection][decoder][policy].summary[f"{metric}_mse"]), policy
                ),
            )
            phase_rows = {}
            for phase_index, phase in enumerate(phases):
                row = _paired(
                    decoded[phase][decoder]["portable_local_state"],
                    decoded[phase][decoder][selected],
                    metric=metric,
                    samples=int(statistics["paired_day_bootstrap_samples"]),
                    seed=int(statistics["paired_day_bootstrap_seed"])
                    + 3000 + decoder_index * 100 + metric_index * 10 + phase_index,
                )
                phase_rows[phase] = row
                schedule_checks.append(
                    float(row["relative_mse_gain"]) > 0
                    and float(row["paired_day_bootstrap_95"][0]) > 0
                    and float(row["positive_day_fraction"])
                    >= float(config["decision"]["minimum_positive_day_fraction"])
                    and int(row["positive_nodes"]) >= int(config["decision"]["minimum_positive_nodes"])
                )
            selected_schedules[decoder][metric] = {
                "selected_on_2022": selected,
                "comparisons": phase_rows,
            }

    decision_cfg = config["decision"]
    mechanism_checks: list[dict[str, object]] = []
    for phase in phases:
        for decoder in DECODERS:
            for metric in METRICS:
                row = comparisons[phase][decoder][metric][
                    "portable_local_state_vs_no_burst"
                ]
                passed = (
                    float(row["fraction_of_fixed_burst_gain"])
                    >= float(decision_cfg["minimum_fraction_of_fixed_burst_gain"])
                    and float(row["sensing_ratio_to_fixed_burst"])
                    <= float(decision_cfg["maximum_sensing_ratio_to_fixed_burst"])
                    and float(row["positive_day_fraction"])
                    >= float(decision_cfg["minimum_positive_day_fraction"])
                    and float(row["paired_day_bootstrap_95"][0]) > 0
                    and int(row["positive_nodes"]) >= int(decision_cfg["minimum_positive_nodes"])
                )
                mechanism_checks.append({
                    "phase": phase, "decoder": decoder, "metric": metric,
                    "passed": passed,
                })
    passed = all(row["passed"] for row in mechanism_checks) and all(schedule_checks)
    return {
        "schema": "autorole.uk_air_london_pm25_context_transfer_result",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path)),
        "config_sha256": sha256_path(config_path),
        "source_boundary_sha256": sha256_path(BOUNDARY),
        "source_audit": source.audit,
        "fit_year": 2021,
        "mechanism_selection_year": 2022,
        "development_replication_year": 2023,
        "held_year": 2024,
        "held_values_opened": False,
        "field_model": {
            "mean": field.mean.tolist(),
            "alpha": field.alpha.tolist(),
            "initial_covariance": field.initial_covariance.tolist(),
            "process_covariance": field.process_covariance.tolist(),
            "measurement_variance": field.measurement_variance.tolist(),
        },
        "event_threshold": threshold,
        "fit_fixed_burst_report_rate": achieved_rate,
        "models": {group: _model_summary(model) for group, model in models.items()},
        "calibrations": {
            group: {
                "cutoff": row.cutoff,
                "overall_fit_sensing_ratio": row.overall_fit_sensing_ratio,
                "maximum_block_sensing_ratio": row.maximum_block_sensing_ratio,
                "minimum_block_sensing_ratio": row.minimum_block_sensing_ratio,
                "overall_cap": row.overall_cap,
                "block_cap": row.block_cap,
                "block_steps": row.block_steps,
                "candidate_cutoffs": row.candidate_cutoffs,
                "action_sha256": row.action_sha256,
            }
            for group, row in calibrations.items()
        },
        "rows": rows,
        "comparisons": comparisons,
        "selected_schedule_root_cause": selected_schedules,
        "checks": {
            "mechanism": mechanism_checks,
            "mechanism_all_pass": all(row["passed"] for row in mechanism_checks),
            "matched_schedule_all_pass": all(schedule_checks),
            "system_admission_evaluated": False,
            "held_opened": False,
        },
        "decision": decision_cfg["on_pass"] if passed else decision_cfg["on_failure"],
        "claim_boundary": config["interpretation"],
    }


__all__ = [
    "DEFAULT_CONFIG",
    "load_context_transfer_config",
    "run_context_transfer_experiment",
    "sha256_path",
]
