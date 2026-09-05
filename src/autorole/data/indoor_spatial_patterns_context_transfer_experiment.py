"""Consumed-LAB1 transfer test for station-free event persistence state."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.indoor_spatial_patterns_context_fit import (
    ContextCalibration,
    calibrate_context_cutoff,
    calibrate_event_threshold,
    fit_context_model,
)
from autorole.data.indoor_spatial_patterns_context_transfer import (
    ACTION_POLICIES,
    CONTEXT_GROUPS,
    DECODERS,
    ContextDecode,
    build_event_context_trace,
    build_scheduled_trace,
    decode_context_trace,
)
from autorole.data.indoor_spatial_patterns_loader import (
    DEFAULT_DATA_ROOT,
    IndoorSpatialCampaign,
    load_development_campaign,
)
from autorole.data.indoor_spatial_patterns_reporting import bin_field, fit_field_model


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/indoor_spatial_patterns_context_transfer.yaml"
BOUNDARY = ROOT / "configs/tasks/indoor_spatial_patterns_transfer_boundary.yaml"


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
    target = Path(path)
    config = _mapping(yaml.safe_load(target.read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical config"
    )
    if config != canonical:
        raise ValueError("Indoor context-transfer config differs from canonical")
    if (
        config.get("schema") != "autorole.indoor_spatial_patterns_context_transfer"
        or config.get("schema_version") != 1
        or config.get("id") != "indoor_spatial_patterns_context_transfer_v1"
        or config.get("output_json")
        != "outputs/p1r_indoor/indoor_spatial_patterns_context_transfer_v1.json"
    ):
        raise ValueError("Indoor context-transfer identity changed")
    source = _mapping(config.get("source"), "source")
    if (
        source.get("boundary")
        != "configs/tasks/indoor_spatial_patterns_transfer_boundary.yaml"
        or source.get("boundary_sha256") != sha256_path(BOUNDARY)
        or source.get("fit_campaign") != "Sample00"
        or source.get("consumed_replication_campaign") != "Sample01"
        or source.get("held_deployment")
        != ["Sample02", "Sample03", "Sample04", "Sample05"]
        or source.get("held_opened") is not False
        or source.get("channel") != "temperature_c"
        or source.get("view") != "five_minute"
        or int(source.get("native_rows_per_bin", 0)) != 30
    ):
        raise ValueError("Indoor context-transfer source boundary changed")
    parent = _mapping(config.get("parent_diagnostic"), "parent diagnostic")
    if (
        parent.get("result")
        != "outputs/p1r_indoor/indoor_spatial_patterns_information_access_development_v1.json"
        or parent.get("sha256")
        != "1948d348805dacdfd117f9d9c55222a4d3d820d07a1ec1c0af3df43cdc384c7e"
    ):
        raise ValueError("Indoor context-transfer parent changed")
    split = _mapping(config.get("split"), "split")
    if split != {
        "field_model": "Sample00_first_half",
        "trigger_and_context_fit": "Sample00_middle_quarter",
        "mechanism_selection": "Sample00_final_quarter",
        "consumed_replication": "Sample01_complete",
        "split_before_binning_fitting_or_labels": True,
    }:
        raise ValueError("Indoor context-transfer split changed")
    event = _mapping(config.get("event"), "event")
    features = _mapping(config.get("features"), "features")
    calibration = _mapping(config.get("calibration"), "calibration")
    matrix = _mapping(config.get("matrix"), "matrix")
    decision = _mapping(config.get("decision"), "decision")
    limits = _mapping(config.get("limits"), "limits")
    if (
        float(event.get("target_fixed_burst_report_rate", 0)) != 0.20
        or tuple(features.get("groups", ())) != CONTEXT_GROUPS
        or float(features.get("ridge", 0)) != 0.05
        or float(calibration.get(
            "maximum_sensing_ratio_to_fixed_burst_per_day_block", 0
        )) != 0.85
        or int(calibration.get("day_block_steps", 0)) != 288
        or int(calibration.get("candidate_score_quantiles", 0)) != 100
        or int(calibration.get("paired_block_bootstrap_samples", 0)) != 4000
        or int(calibration.get("paired_block_bootstrap_seed", 0)) != 2026090501
        or tuple(matrix.get("phases", ()))
        != ("mechanism_selection", "consumed_replication")
        or tuple(matrix.get("actions", ())) != ACTION_POLICIES
        or tuple(matrix.get("decoders", ())) != DECODERS
        or int(matrix.get("expected_rows", 0)) != 32
        or matrix.get("scheduled_controls_are_pre_current_and_sense_only_reported_nodes")
        is not True
        or float(decision.get("minimum_fraction_of_fixed_burst_gain", 0)) != 0.80
        or float(decision.get("maximum_sensing_ratio_to_fixed_burst", 0)) != 0.85
        or float(decision.get("minimum_positive_day_fraction_vs_no_burst", 0))
        != 2 / 3
        or decision.get("require_daily_bootstrap_lower_above_zero") is not True
        or decision.get("require_both_decoders_and_both_phases") is not True
        or decision.get("matched_schedule_selected_on")
        != "Sample00_final_quarter_separately_per_decoder"
        or decision.get("no_held_open_on_failure") is not True
        or limits.get("development_only_consumed_LAB1") is not True
        or limits.get("Sample01_is_consumed_not_fresh") is not True
        or limits.get("LAB2_values_must_remain_unopened") is not True
    ):
        raise ValueError("Indoor context-transfer matrix or decision changed")
    return dict(config)


def _segments(length: int) -> tuple[slice, slice, slice]:
    half = length // 2
    three_quarters = 3 * length // 4
    if half < 100 or three_quarters - half < 100 or length - three_quarters < 100:
        raise ValueError("Indoor context-transfer campaign is too short")
    return slice(0, half), slice(half, three_quarters), slice(three_quarters, length)


def _bin_timestamps(timestamp_us: np.ndarray, width: int) -> np.ndarray:
    source = np.asarray(timestamp_us, dtype=np.int64)
    complete = len(source) // width
    if complete < 4 or np.any(np.diff(source) <= 0):
        raise ValueError("invalid Indoor timestamps for context binning")
    grouped = source[: complete * width].reshape(complete, width)
    result = grouped[:, 0] + (grouped[:, -1] - grouped[:, 0]) // 2
    result.setflags(write=False)
    return result


def _paired_comparison(
    candidate: ContextDecode,
    reference: ContextDecode,
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    left = np.asarray(
        [float(row["sse"]) for row in candidate.summary["blocks"]], dtype=np.float64
    )
    right = np.asarray(
        [float(row["sse"]) for row in reference.summary["blocks"]], dtype=np.float64
    )
    if left.shape != right.shape or not len(left) or np.any(right <= 0):
        raise ValueError("invalid paired Indoor context blocks")
    rng = np.random.default_rng(bootstrap_seed)
    picks = rng.integers(0, len(left), size=(bootstrap_samples, len(left)))
    gains = 1 - left[picks].sum(axis=1) / right[picks].sum(axis=1)
    candidate_mse = float(candidate.summary["mse"])
    reference_mse = float(reference.summary["mse"])
    return {
        "relative_mse_gain": 1 - candidate_mse / reference_mse,
        "absolute_rmse_improvement_c": (
            float(reference.summary["rmse_c"]) - float(candidate.summary["rmse_c"])
        ),
        "positive_blocks": int(np.sum(left < right)),
        "blocks": len(left),
        "positive_block_fraction": float(np.mean(left < right)),
        "paired_block_bootstrap_95": [
            float(np.quantile(gains, 0.025)), float(np.quantile(gains, 0.975))
        ],
        "positive_nodes": int(np.sum(
            np.asarray(candidate.summary["node_sse"])
            < np.asarray(reference.summary["node_sse"])
        )),
        "nodes": len(candidate.summary["node_sse"]),
    }


def _phase(
    values: np.ndarray,
    timestamp_us: np.ndarray,
    field,
    threshold: float,
    models: Mapping[str, object],
    calibrations: Mapping[str, ContextCalibration],
    *,
    phase: str,
    block_steps: int,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    traces = {
        "periodic_event_no_burst": build_event_context_trace(
            values, timestamp_us, field, threshold, policy="periodic_event_no_burst"
        ),
        "fixed_burst1": build_event_context_trace(
            values, timestamp_us, field, threshold, policy="fixed_burst1"
        ),
        **{
            group: build_event_context_trace(
                values, timestamp_us, field, threshold, policy=group,
                model=models[group], cutoff=calibrations[group].cutoff,
            )
            for group in CONTEXT_GROUPS
        },
        **{
            policy: build_scheduled_trace(values, policy=policy)
            for policy in ACTION_POLICIES[4:]
        },
    }
    decoded = {
        decoder: {
            policy: decode_context_trace(
                values, field, trace, decoder=decoder, block_steps=block_steps
            )
            for policy, trace in traces.items()
        }
        for decoder in DECODERS
    }
    rows = [
        {"phase": phase, **dict(decoded[decoder][policy].summary)}
        for decoder in DECODERS
        for policy in ACTION_POLICIES
    ]
    comparisons: dict[str, object] = {}
    for decoder in DECODERS:
        base = decoded[decoder]["periodic_event_no_burst"]
        fixed = decoded[decoder]["fixed_burst1"]
        fixed_comparison = _paired_comparison(
            fixed, base, bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + (0 if decoder == "full" else 100),
        )
        comparisons[decoder] = {"fixed_burst1_vs_no_burst": fixed_comparison}
        for index, group in enumerate(CONTEXT_GROUPS, 1):
            row = _paired_comparison(
                decoded[decoder][group], base,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + index + (0 if decoder == "full" else 100),
            )
            fixed_gain = float(fixed_comparison["relative_mse_gain"])
            row.update({
                "fraction_of_fixed_burst_gain": (
                    float(row["relative_mse_gain"]) / fixed_gain
                    if fixed_gain > 0 else 0.0
                ),
                "sensing_ratio_to_fixed_burst": (
                    int(decoded[decoder][group].summary["sensing_node_bins"])
                    / int(fixed.summary["sensing_node_bins"])
                ),
                "report_ratio_to_fixed_burst": (
                    int(decoded[decoder][group].summary["reports"])
                    / int(fixed.summary["reports"])
                ),
            })
            comparisons[decoder][f"{group}_vs_no_burst"] = row
    return rows, comparisons


def _model_summary(model) -> dict[str, object]:
    return {
        "group": model.group,
        "feature_names": list(model.group and (
            ("log_event_severity", "signed_sqrt_event_severity", "prior_report_run",
             "intervening_nonreport_age", "current_normalized_value",
             "last_reported_normalized_value")
            + (() if model.group == "portable_local_state" else (
                "hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos"
            ))
        )),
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
    parent = ROOT / str(config["parent_diagnostic"]["result"])
    if not parent.is_file() or sha256_path(parent) != config["parent_diagnostic"]["sha256"]:
        raise ValueError("Indoor context-transfer parent artifact is absent or changed")
    fit: IndoorSpatialCampaign = load_development_campaign("Sample00", root=data_root)
    replication = load_development_campaign("Sample01", root=data_root)
    width = int(config["source"]["native_rows_per_bin"])
    fit_values = bin_field(fit.temperature_c, width)
    fit_times = _bin_timestamps(fit.local_timestamp_us, width)
    replication_values = bin_field(replication.temperature_c, width)
    replication_times = _bin_timestamps(replication.local_timestamp_us, width)
    model_slice, trigger_slice, selection_slice = _segments(len(fit_values))
    field = fit_field_model(fit_values[model_slice])
    threshold, achieved_rate = calibrate_event_threshold(
        fit_values[trigger_slice], fit_times[trigger_slice], field,
        target_report_rate=float(config["event"]["target_fixed_burst_report_rate"]),
    )
    models = {
        group: fit_context_model(
            fit_values[trigger_slice], fit_times[trigger_slice], field, threshold,
            group=group, ridge=float(config["features"]["ridge"]),
        )
        for group in CONTEXT_GROUPS
    }
    calibrations = {
        group: calibrate_context_cutoff(
            fit_values[trigger_slice], fit_times[trigger_slice], field, threshold,
            models[group],
            sensing_ratio_cap=float(config["calibration"][
                "maximum_sensing_ratio_to_fixed_burst_per_day_block"
            ]),
            block_steps=int(config["calibration"]["day_block_steps"]),
            quantile_count=int(config["calibration"]["candidate_score_quantiles"]),
        )
        for group in CONTEXT_GROUPS
    }
    phase_inputs = {
        "mechanism_selection": (
            fit_values[selection_slice], fit_times[selection_slice]
        ),
        "consumed_replication": (replication_values, replication_times),
    }
    rows: list[dict[str, object]] = []
    comparisons: dict[str, object] = {}
    for phase_index, (phase, (values, times)) in enumerate(phase_inputs.items()):
        phase_rows, phase_comparisons = _phase(
            values, times, field, threshold, models, calibrations,
            phase=phase,
            block_steps=int(config["calibration"]["day_block_steps"]),
            bootstrap_samples=int(config["calibration"]["paired_block_bootstrap_samples"]),
            bootstrap_seed=int(config["calibration"]["paired_block_bootstrap_seed"])
            + phase_index * 1000,
        )
        rows.extend(phase_rows)
        comparisons[phase] = phase_comparisons
    if len(rows) != int(config["matrix"]["expected_rows"]):
        raise RuntimeError("Indoor context-transfer row roster is incomplete")
    selected_schedule: dict[str, str] = {}
    matched_schedule: dict[str, object] = {}
    for decoder in DECODERS:
        selected_schedule[decoder] = min(
            ("scheduled_periodic2", "scheduled_oldest2"),
            key=lambda policy: (
                next(row["mse"] for row in rows if row["phase"] == "mechanism_selection"
                     and row["decoder"] == decoder and row["policy"] == policy),
                policy,
            ),
        )
        candidate = next(row for row in rows if row["phase"] == "consumed_replication"
                         and row["decoder"] == decoder
                         and row["policy"] == "portable_local_state")
        reference = next(row for row in rows if row["phase"] == "consumed_replication"
                         and row["decoder"] == decoder
                         and row["policy"] == selected_schedule[decoder])
        matched_schedule[decoder] = {
            "selected_on_Sample00": selected_schedule[decoder],
            "portable_mse": candidate["mse"],
            "reference_mse": reference["mse"],
            "portable_gain": 1 - float(candidate["mse"]) / float(reference["mse"]),
            "portable_sensing_ratio": (
                int(candidate["sensing_node_bins"])
                / int(reference["sensing_node_bins"])
            ),
            "portable_report_ratio": int(candidate["reports"]) / int(reference["reports"]),
        }
    decision_cfg = config["decision"]
    primary_checks = []
    for phase in phase_inputs:
        for decoder in DECODERS:
            row = comparisons[phase][decoder]["portable_local_state_vs_no_burst"]
            primary_checks.append(
                float(row["fraction_of_fixed_burst_gain"])
                >= float(decision_cfg["minimum_fraction_of_fixed_burst_gain"])
                and float(row["sensing_ratio_to_fixed_burst"])
                <= float(decision_cfg["maximum_sensing_ratio_to_fixed_burst"])
                and float(row["positive_block_fraction"])
                >= float(decision_cfg["minimum_positive_day_fraction_vs_no_burst"])
                and float(row["paired_block_bootstrap_95"][0]) > 0
            )
    matched_schedule_pass = all(
        float(row["portable_gain"]) >= 0 for row in matched_schedule.values()
    )
    passed = all(primary_checks) and matched_schedule_pass
    native_fit_end = model_slice.stop * width
    native_fit = fit.temperature_c[:native_fit_end].reshape(-1, width, 13)
    repeatability = float(np.median(np.std(native_fit, axis=1) / math.sqrt(width)))
    return {
        "schema": "autorole.indoor_spatial_patterns_context_transfer_result",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path)),
        "config_sha256": sha256_path(config_path),
        "parent_artifact_sha256": sha256_path(parent),
        "fit_campaign": "Sample00",
        "consumed_replication_campaign": "Sample01",
        "held_deployment_opened": False,
        "event_threshold": threshold,
        "trigger_fit_fixed_burst_report_rate": achieved_rate,
        "fit_repeatability_standard_error_proxy_c": repeatability,
        "models": {group: _model_summary(model) for group, model in models.items()},
        "calibrations": {
            group: {
                "cutoff": row.cutoff,
                "sensing_ratio_cap": row.sensing_ratio_cap,
                "overall_fit_sensing_ratio": row.overall_fit_sensing_ratio,
                "maximum_block_sensing_ratio": row.maximum_block_sensing_ratio,
                "minimum_block_sensing_ratio": row.minimum_block_sensing_ratio,
                "block_steps": row.block_steps,
                "candidate_cutoffs": row.candidate_cutoffs,
                "action_sha256": row.action_sha256,
            }
            for group, row in calibrations.items()
        },
        "rows": rows,
        "comparisons": comparisons,
        "matched_schedule_root_cause": matched_schedule,
        "checks": {
            "primary_context_transfer_checks": primary_checks,
            "primary_context_transfer_all_pass": all(primary_checks),
            "portable_beats_matched_pre_current_schedule_on_replication": matched_schedule_pass,
            "opens_held_deployment": False,
            "system_admission_evaluated": False,
        },
        "decision": decision_cfg["on_pass"] if passed else decision_cfg["on_failure"],
        "claim_boundary": config["limits"],
    }


__all__ = [
    "DEFAULT_CONFIG",
    "load_context_transfer_config",
    "run_context_transfer_experiment",
    "sha256_path",
]
