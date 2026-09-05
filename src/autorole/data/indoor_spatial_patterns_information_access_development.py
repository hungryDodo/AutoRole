"""Post-consumption root-cause matrix for Indoor information and access."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.indoor_spatial_patterns_active_role_development import (
    DEFAULT_CONFIG as PARENT_CONFIG,
    EXPECTED_VIEWS,
    load_active_role_config,
)
from autorole.data.indoor_spatial_patterns_active_roles import (
    ActiveRoleSpec,
    fit_active_role_model,
)
from autorole.data.indoor_spatial_patterns_current_voi import (
    CurrentVoiDecode,
    build_current_voi_trace,
    decode_current_voi_trace,
    fit_causal_age_risk,
)
from autorole.data.indoor_spatial_patterns_information_access import (
    ACCESS_MODES,
    DECODERS,
    PRIORITY_FORMULAS,
    WORK_FIELDS,
    InformationAccessDecode,
    build_information_access_trace,
    decode_information_access_trace,
    fit_priority_formulas,
)
from autorole.data.indoor_spatial_patterns_information_access_evaluation import (
    attach_comparisons,
    select_access,
)
from autorole.data.indoor_spatial_patterns_loader import (
    DEFAULT_DATA_ROOT,
    IndoorSpatialCampaign,
    load_development_campaign,
)
from autorole.data.indoor_spatial_patterns_reporting import bin_field, fit_field_model


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/indoor_spatial_patterns_information_access_development.yaml"
BOUNDARY = ROOT / "configs/tasks/indoor_spatial_patterns_transfer_boundary.yaml"
SCHEDULED_REFERENCES = ("exact_covariance", "causal_age_risk", "periodic", "oldest")
CELLS = (
    ("temperature_five_minute", "temperature_c", "five_minute"),
    ("temperature_fifteen_minute", "temperature_c", "fifteen_minute"),
    ("humidity_five_minute", "humidity_percent", "five_minute"),
)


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


def load_information_access_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    target = Path(path)
    config = _mapping(yaml.safe_load(target.read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical config"
    )
    if config != canonical:
        raise ValueError("Indoor information-access config differs from canonical")
    if (
        config.get("schema")
        != "autorole.indoor_spatial_patterns_information_access_development"
        or config.get("schema_version") != 1
        or config.get("id")
        != "indoor_spatial_patterns_information_access_development_v1"
        or config.get("output_json")
        != "outputs/p1r_indoor/indoor_spatial_patterns_information_access_development_v1.json"
    ):
        raise ValueError("Indoor information-access config identity changed")
    source = _mapping(config.get("source"), "source")
    if (
        source.get("boundary")
        != "configs/tasks/indoor_spatial_patterns_transfer_boundary.yaml"
        or source.get("boundary_sha256") != sha256_path(BOUNDARY)
        or source.get("held_opened") is not False
        or source.get("held_deployment")
        != ["Sample02", "Sample03", "Sample04", "Sample05"]
    ):
        raise ValueError("Indoor information-access source boundary changed")
    parent = _mapping(config.get("parent"), "parent")
    if (
        parent.get("config")
        != "configs/tasks/indoor_spatial_patterns_active_role_development.yaml"
        or parent.get("config_sha256") != sha256_path(PARENT_CONFIG)
    ):
        raise ValueError("Indoor information-access parent changed")
    load_active_role_config(PARENT_CONFIG)
    task = _mapping(config.get("task"), "task")
    observed_cells = tuple(
        (row.get("name"), row.get("channel"), row.get("view"))
        for row in task.get("cells", [])
        if isinstance(row, dict)
    )
    factorial = _mapping(config.get("factorial"), "factorial")
    if (
        observed_cells != CELLS
        or tuple(factorial.get("priority_formulas", ())) != PRIORITY_FORMULAS
        or tuple(factorial.get("scheduled_references", ())) != SCHEDULED_REFERENCES
        or tuple(factorial.get("decoders", ())) != DECODERS
        or tuple(factorial.get("access_arms", ())) != ACCESS_MODES
        or factorial.get("expected_selected_formula") != "uniform"
        or tuple(factorial.get("access_selection_candidates", ()))
        != ("bucketed_hash_w2", "bucketed_hash_w4", "bucketed_hash_w8")
        or factorial.get("access_selection_rule")
        != "smallest_hash_width_meeting_task_and_day_stability_on_both_consumed_LAB1_phases"
        or factorial.get("expected_selected_access") != "bucketed_hash_w4"
        or factorial.get("access_selection_uses_both_consumed_LAB1_campaigns") is not True
    ):
        raise ValueError("Indoor information-access factorial changed")
    decision = _mapping(config.get("decision"), "decision")
    if (
        float(decision.get("minimum_post_update_gain", -1)) != 0.15
        or float(decision.get("minimum_pre_update_gain_for_predictive_state", -1))
        != 0.10
        or float(decision.get("minimum_positive_day_fraction", -1)) != 0.80
        or decision.get("task_only_when_post_update_signal_passes") is not True
        or decision.get("never_authorizes_held_loss_hardware_or_learner") is not True
    ):
        raise ValueError("Indoor information-access decision changed")
    return dict(config)


def _segments(length: int) -> tuple[slice, slice, slice]:
    half = length // 2
    three_quarters = 3 * length // 4
    if half < 100 or three_quarters - half < 100 or length - three_quarters < 100:
        raise ValueError("Indoor information-access campaign is too short")
    return slice(0, half), slice(half, three_quarters), slice(three_quarters, length)


def _spec(parent: Mapping[str, object], view_name: str) -> ActiveRoleSpec:
    view = EXPECTED_VIEWS[view_name]
    mechanism = _mapping(parent["mechanism"], "parent mechanism")
    return ActiveRoleSpec(
        13,
        int(mechanism["active_count"]),
        int(view["epoch_steps"]),
        float(mechanism["incumbent_multiplier"]),
        float(mechanism["q7_scale_margin"]),
        float(mechanism["static_gain_damping"]),
        tuple(mechanism["report_cycle"]),
        int(mechanism["role_bitmap_bytes"]),
        int(mechanism["report_payload_bytes"]),
        int(mechanism["frame_overhead_bytes"]),
    )


def _scheduled_decode(
    values: np.ndarray,
    model,
    spec: ActiveRoleSpec,
    policy: str,
    risk,
    decoder: str,
    block_steps: int,
) -> tuple[InformationAccessDecode, np.ndarray]:
    kwargs = {"age_risk": risk} if policy == "causal_age_risk" else {}
    trace = build_current_voi_trace(values, model, spec, policy=policy, **kwargs)
    raw: CurrentVoiDecode = decode_current_voi_trace(
        values, model, spec, trace, decoder=decoder, block_steps=block_steps
    )
    summary = dict(raw.summary)
    reports = int(summary["reports"])
    work = {name: 0 for name in WORK_FIELDS}
    work.update(
        data_tx_frames=reports,
        data_tx_bytes=reports * 11,
        delivered_frames=reports,
        gateway_data_rx_frames=reports,
        gateway_data_rx_bytes=reports * 11,
    )
    summary.update(
        formula=None,
        information_cut="pre_current_schedule",
        access_mode=f"scheduled_{policy}",
        post_rmse=summary.pop("post_rmse_c"),
        pre_rmse=summary.pop("pre_rmse_c"),
        requested_report_opportunities=reports,
        minimum_sensing_node_bins=reports,
        priority_evaluations=0,
        q7_sync_values=0,
        underfill_bins=0,
        access_work=work,
    )
    return InformationAccessDecode(summary, raw.pre_squared_error, raw.post_squared_error), trace.actions


def _phase(
    values: np.ndarray,
    model,
    spec: ActiveRoleSpec,
    formulas,
    risk,
    *,
    cell_name: str,
    phase_name: str,
    block_steps: int,
) -> dict[str, object]:
    scheduled: dict[str, dict[str, tuple[InformationAccessDecode, np.ndarray]]] = {
        decoder: {} for decoder in DECODERS
    }
    for policy in SCHEDULED_REFERENCES:
        for decoder in DECODERS:
            scheduled[decoder][policy] = _scheduled_decode(
                values, model, spec, policy, risk, decoder, block_steps
            )
    traces = {
        formula: build_information_access_trace(
            values,
            model,
            spec,
            formulas[formula],
            information_cut="current",
            access_mode="timer4_grants",
            semantic_prefix=(cell_name, phase_name, formula),
        )
        for formula in PRIORITY_FORMULAS
    }
    lagged = build_information_access_trace(
        values,
        model,
        spec,
        formulas["uniform"],
        information_cut="lagged",
        access_mode="timer4_grants",
        semantic_prefix=(cell_name, phase_name, "uniform_lagged"),
    )
    access = {}
    for mode in ACCESS_MODES:
        access[mode] = (
            traces["uniform"]
            if mode == "timer4_grants"
            else build_information_access_trace(
                values,
                model,
                spec,
                formulas["uniform"],
                information_cut="current",
                access_mode=mode,
                semantic_prefix=(cell_name, phase_name, mode),
            )
        )
    output: dict[str, object] = {"rows": {}}
    decoded: dict[str, object] = {}
    for decoder in DECODERS:
        formula_decodes = {
            name: decode_information_access_trace(
                values, model, spec, trace, decoder=decoder, block_steps=block_steps
            )
            for name, trace in traces.items()
        }
        lagged_decode = decode_information_access_trace(
            values, model, spec, lagged, decoder=decoder, block_steps=block_steps
        )
        access_decodes = {
            name: decode_information_access_trace(
                values, model, spec, trace, decoder=decoder, block_steps=block_steps
            )
            for name, trace in access.items()
        }
        output["rows"][decoder] = {
            "scheduled": {
                name: dict(row[0].summary) for name, row in scheduled[decoder].items()
            },
            "formulas": {name: dict(row.summary) for name, row in formula_decodes.items()},
            "lagged_uniform": dict(lagged_decode.summary),
            "access": {name: dict(row.summary) for name, row in access_decodes.items()},
        }
        decoded[decoder] = {
            "scheduled": scheduled[decoder],
            "formulas": formula_decodes,
            "lagged": lagged_decode,
            "access": access_decodes,
        }
    output["_decoded"] = decoded
    output["_formula_actions"] = {name: trace.actions for name, trace in traces.items()}
    output["_lagged_actions"] = lagged.actions
    output["_access_actions"] = {name: trace.actions for name, trace in access.items()}
    return output


def _cell(
    fit_native: np.ndarray,
    replication_native: np.ndarray,
    parent: Mapping[str, object],
    *,
    name: str,
    channel: str,
    view_name: str,
) -> dict[str, object]:
    view = EXPECTED_VIEWS[view_name]
    width = int(view["native_rows_per_bin"])
    fit = bin_field(fit_native, width)
    replication = bin_field(replication_native, width)
    model_slice, risk_slice, selection_slice = _segments(len(fit))
    field = fit_field_model(fit[model_slice])
    spec = _spec(parent, view_name)
    model = fit_active_role_model(fit[model_slice], field, spec)
    formulas = fit_priority_formulas(fit[model_slice], model)
    risk = fit_causal_age_risk(fit[risk_slice], field, maximum_age=24)
    selection = _phase(
        fit[selection_slice], model, spec, formulas, risk,
        cell_name=name, phase_name="selection", block_steps=int(view["block_steps"]),
    )
    replication_rows = _phase(
        replication, model, spec, formulas, risk,
        cell_name=name, phase_name="consumed_replication",
        block_steps=int(view["block_steps"]),
    )
    references = {
        decoder: min(
            SCHEDULED_REFERENCES,
            key=lambda policy: (
                float(selection["rows"][decoder]["scheduled"][policy]["post_mse"]),
                policy,
            ),
        )
        for decoder in DECODERS
    }
    attach_comparisons(selection, references)
    attach_comparisons(replication_rows, references)
    fit_rows = fit_native[: (len(fit_native) // 2) // width * width]
    grouped = fit_rows.reshape(-1, width, fit_rows.shape[1])
    within = np.std(grouped, axis=1)
    return {
        "name": name,
        "channel": channel,
        "view": view_name,
        "selected_references_on_Sample00": references,
        "fit_scale": {
            "within_bin_standard_deviation_median": float(np.median(within)),
            "within_bin_standard_error_proxy_median": float(
                np.median(within / math.sqrt(width))
            ),
            "consecutive_binned_absolute_change_median": float(
                np.median(np.abs(np.diff(fit[model_slice], axis=0)))
            ),
        },
        "fitted_priority_formulas": {
            name: {
                "weights": row.weights.tolist(),
                "codec_lower_scale": row.codec.lower_scale,
                "codec_upper_scale": row.codec.upper_scale,
                "threshold_q50": row.threshold_q50,
                "threshold_q675": row.threshold_q675,
            }
            for name, row in formulas.items()
        },
        "selection": selection,
        "consumed_replication": replication_rows,
    }


def run_information_access_development(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_information_access_config(config_path)
    parent = load_active_role_config(PARENT_CONFIG)
    fit: IndoorSpatialCampaign = load_development_campaign("Sample00", root=data_root)
    replication = load_development_campaign("Sample01", root=data_root)
    cells = {}
    for name, channel, view in CELLS:
        cells[name] = _cell(
            getattr(fit, channel),
            getattr(replication, channel),
            parent,
            name=name,
            channel=channel,
            view_name=view,
        )
    primary = cells["temperature_five_minute"]
    selected_formula = min(
        PRIORITY_FORMULAS,
        key=lambda name: (
            float(primary["selection"]["rows"]["full"]["formulas"][name]["post_mse"]),
            name,
        ),
    )
    expected_formula = config["factorial"]["expected_selected_formula"]
    if selected_formula != expected_formula:
        raise RuntimeError("Indoor information-access selected formula changed")
    threshold = float(config["decision"]["minimum_post_update_gain"])
    pre_threshold = float(
        config["decision"]["minimum_pre_update_gain_for_predictive_state"]
    )
    day_fraction = float(config["decision"]["minimum_positive_day_fraction"])
    selected_access = select_access(
        primary,
        tuple(config["factorial"]["access_selection_candidates"]),
        minimum_gain=threshold,
        minimum_day_fraction=day_fraction,
    )
    if selected_access != config["factorial"]["expected_selected_access"]:
        raise RuntimeError("Indoor information-access selected access changed")
    primary_rows = [
        primary[phase]["comparisons"]["full"]["access"][selected_access]
        for phase in ("selection", "consumed_replication")
    ]
    post_signal = all(
        float(row["post_gain"]) >= threshold
        and int(row["positive_day_blocks"]) / int(row["day_blocks"]) >= day_fraction
        for row in primary_rows
    )
    predictive_signal = all(float(row["pre_gain"]) >= pre_threshold for row in primary_rows)
    accuracy = float(config["task"]["nominal_sensor_accuracy"]["temperature_c"])
    practical = all(
        float(row["absolute_post_RMSE_improvement"]) / accuracy
        >= float(
            config["decision"][
                "minimum_absolute_RMSE_improvement_over_nominal_accuracy_ratio"
            ]
        )
        for row in primary_rows
    )
    minimum_sensing_nonincrease = all(
        int(primary[phase]["rows"]["full"]["access"][selected_access][
            "minimum_sensing_node_bins"
        ])
        <= int(
            primary[phase]["rows"]["full"]["scheduled"][
                primary["selected_references_on_Sample00"]["full"]
            ]["minimum_sensing_node_bins"]
        )
        for phase in ("selection", "consumed_replication")
    )
    decision = config["decision"]["task_only"] if post_signal else config["decision"]["failure"]
    return {
        "schema": "autorole.indoor_spatial_patterns_information_access_development_result",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path)),
        "config_sha256": sha256_path(config_path),
        "fit_campaign": "Sample00",
        "consumed_replication_campaign": "Sample01",
        "held_deployment_opened": False,
        "selected_priority_formula": selected_formula,
        "selected_access": selected_access,
        "cells": cells,
        "checks": {
            "temperature_five_minute_post_update_task_signal": post_signal,
            "temperature_five_minute_predictive_pre_update_signal": predictive_signal,
            "absolute_effect_exceeds_nominal_sensor_accuracy": practical,
            "minimum_sensing_nonincrease": minimum_sensing_nonincrease,
            "system_admission_evaluated": False,
        },
        "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }


__all__ = [
    "CELLS",
    "DEFAULT_CONFIG",
    "SCHEDULED_REFERENCES",
    "load_information_access_config",
    "run_information_access_development",
    "sha256_path",
]
