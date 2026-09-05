"""Consumed-LAB1 screen for quantized priority-timer access."""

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
    ActiveRoleDecodeResult,
    ActiveRoleSpec,
    build_active_role_trace,
    decode_active_role_trace,
    fit_active_role_model,
)
from autorole.data.indoor_spatial_patterns_loader import (
    DEFAULT_DATA_ROOT,
    load_development_campaign,
)
from autorole.data.indoor_spatial_patterns_reporting import bin_field, fit_field_model


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/indoor_spatial_patterns_priority_access_development.yaml"
ACCESS_ARMS = (
    ("ideal_order", "persistent_covariance", "local_voi"),
    ("timer2", "persistent_covariance", "local_voi_timer2"),
    ("timer4", "persistent_covariance", "local_voi_timer4"),
    ("timer8", "persistent_covariance", "local_voi_timer8"),
    ("timer4_no_hysteresis", "covariance_no_hysteresis", "local_voi_timer4"),
    ("timer4_rotation", "periodic_rotation", "local_voi_timer4"),
    ("scheduled_covariance_greedy", "persistent_covariance", "covariance_greedy"),
    ("scheduled_periodic", "persistent_covariance", "periodic"),
    ("scheduled_oldest", "persistent_covariance", "oldest"),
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


def load_priority_access_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    if (
        config.get("schema") != "autorole.indoor_spatial_patterns_priority_access_development"
        or config.get("schema_version") != 1
        or config.get("id") != "indoor_spatial_patterns_priority_access_development_v1"
        or config.get("output_json")
        != "outputs/p1r_indoor/indoor_spatial_patterns_priority_access_development_v1.json"
    ):
        raise ValueError("Indoor priority-access config identity changed")
    parent = _mapping(config.get("parent"), "parent")
    if (
        parent.get("config")
        != "configs/tasks/indoor_spatial_patterns_active_role_development.yaml"
        or parent.get("config_sha256") != sha256_path(PARENT_CONFIG)
        or parent.get("result")
        != "outputs/p1r_indoor/indoor_spatial_patterns_active_role_development_v1.json"
        or parent.get("result_sha256")
        != "360baa2b8b8164bb5048116721ddef70ad5a4ab885e95580684ce0e5aade40a7"
    ):
        raise ValueError("Indoor priority-access parent changed")
    load_active_role_config(PARENT_CONFIG)
    source = _mapping(config.get("source"), "source")
    if (
        source.get("fit") != "Sample00_first_half"
        or source.get("access_selection") != "Sample00_final_quarter"
        or source.get("consumed_replication") != "Sample01_complete"
        or source.get("held_deployment")
        != ["Sample02", "Sample03", "Sample04", "Sample05"]
        or source.get("held_opened") is not False
    ):
        raise ValueError("Indoor priority-access source changed")
    access = _mapping(config.get("access"), "access")
    if (
        access.get("candidate_bits") != [2, 4, 8]
        or access.get("priority_transform")
        != "fit_median_to_99_9_percent_logarithmic_bins"
        or access.get("timer_order")
        != "descending_priority_bucket_then_unique_node_id_minislot"
        or access.get("single_collision_domain") is not True
        or access.get("collisions")
        != "zero_by_construction_but_all_elapsed_and_listening_minislots_paid"
        or int(access.get("gateway_grant_payload_bytes", 0)) != 1
        or access.get("gateway_grant_after_each_winner") is not True
        or access.get("selected_node_may_sleep_after_own_grant") is not True
        or access.get("losers_listen_until_report_quota_closes") is not True
        or access.get("minislot_duration") != "abstract_unmeasured_work_unit"
        or access.get("radio_delivery") != "reliable_ceiling"
    ):
        raise ValueError("Indoor priority-access mechanism changed")
    matrix = _mapping(config.get("matrix"), "matrix")
    rows = matrix.get("arms")
    observed = tuple(
        (row.get("name"), row.get("role"), row.get("report"))
        for row in rows
    ) if isinstance(rows, list) and all(isinstance(row, dict) for row in rows) else ()
    if (
        observed != ACCESS_ARMS
        or matrix.get("scheduled_references")
        != ["scheduled_covariance_greedy", "scheduled_periodic", "scheduled_oldest"]
        or matrix.get("ideal_ceiling") != "ideal_order"
        or matrix.get("role_reference") != "timer4_rotation"
        or matrix.get("hysteresis_reference") != "timer4_no_hysteresis"
        or matrix.get("task_views") != ["five_minute", "fifteen_minute"]
    ):
        raise ValueError("Indoor priority-access matrix changed")
    selection = _mapping(config.get("selection"), "selection")
    if (
        selection.get("choose_one_bit_width_on_Sample00_only") is not True
        or selection.get("feasibility")
        != [
            "at_least_15_percent_full_gain_over_selected_scheduled_reference_in_both_views",
            "no_more_than_10_percent_task_degradation_from_ideal_order_in_both_views",
        ]
        or selection.get("objective")
        != "lowest_bit_width_then_lowest_listening_minislots"
        or int(selection.get("expected_selected_bits", 0)) != 4
        or selection.get("Sample01_is_consumed_replication_not_fresh_validation")
        is not True
    ):
        raise ValueError("Indoor priority-access selection changed")
    work = _mapping(config.get("work"), "work")
    if (
        work.get("padded_factorial_parity_axes")
        != ["padded_factorial_sensing_node_bins", "steady_reports", "report_frame_bytes"]
        or work.get("minimum_sensing")
        != {
            "local_voi": "all_eight_active_nodes",
            "scheduled": "selected_two_or_three_nodes_only",
        }
        or work.get("candidate_extra_axes")
        != [
            "priority_evaluations",
            "priority_timer_elapsed_minislots",
            "priority_timer_listening_node_minislots",
            "priority_grant_frame_bytes",
            "priority_grant_rx_frame_bytes",
            "q7_state_sync_payload_bytes",
        ]
        or work.get("padded_reference")
        != "charge_all_candidate_extra_axes_for_task_attribution_only"
        or work.get("unpadded_reference") != "strongest_actual_scheduled_whole_arm"
        or work.get("no_energy_or_physical_latency_conversion") is not True
    ):
        raise ValueError("Indoor priority-access work boundary changed")
    decision = _mapping(config.get("decision"), "decision")
    if (
        float(decision.get("minimum_full_gain", -1)) != 0.15
        or float(decision.get("minimum_role_gain", -1)) != 0.15
        or float(decision.get("require_priority_saturation_below", -1)) != 0.02
        or decision.get("require_both_views_on_Sample00_and_Sample01") is not True
        or decision.get("require_exact_parity_axes") is not True
        or decision.get("success")
        != "CONTINUE_TO_PAIRED_LOSS_AND_PHYSICAL_TIMING_SENSITIVITY"
        or decision.get("failure") != "REWORK_PRIORITY_ACCESS_WITHOUT_HELD"
        or decision.get("never_authorizes_held_opening") is not True
    ):
        raise ValueError("Indoor priority-access decision changed")
    claim = _mapping(config.get("claim_boundary"), "claim_boundary")
    if claim != {
        "evidence_class": "consumed_development_priority_access_screen",
        "supports_if_positive": (
            "quantized_priority_order_preserves_active_reporting_task_signal"
        ),
        "does_not_support": [
            "physical_radio_MAC_latency_energy_or_deployment",
            "common_unreported_spatial_reconstruction",
            "LAB2_transfer",
            "learner_firmware_hardware_or_UI",
        ],
    }:
        raise ValueError("Indoor priority-access claim boundary changed")
    limits = _mapping(config.get("limits"), "limits")
    if (
        int(limits.get("numerical_threads", 0)) != 1
        or int(limits.get("rows_per_phase_and_view", 0)) != len(ACCESS_ARMS)
        or limits.get("no_held_training_hardware_or_radio_run") is not True
    ):
        raise ValueError("Indoor priority-access limits changed")
    return dict(config)


def _segments(length: int) -> tuple[slice, slice]:
    halfway = int(math.floor(length * 0.5))
    three_quarters = int(math.floor(length * 0.75))
    if halfway < 100 or length - three_quarters < 100:
        raise ValueError("Indoor priority-access campaign is too short")
    return slice(0, halfway), slice(three_quarters, length)


def _rows(values, model, spec, block_steps):
    rows = {}
    traces = {}
    for name, role, report in ACCESS_ARMS:
        trace = build_active_role_trace(
            values, model, spec, role_policy=role, report_policy=report
        )
        rows[name] = decode_active_role_trace(
            values, model, spec, trace, block_steps=block_steps
        )
        traces[name] = trace
    return rows, traces


def _common(left, right, left_actions, right_actions):
    mask = ~left_actions[1:] & ~right_actions[1:]
    left_mse = float(left.squared_error[mask].mean())
    right_mse = float(right.squared_error[mask].mean())
    return {
        "n": int(mask.sum()),
        "candidate_mse": left_mse,
        "reference_mse": right_mse,
        "gain": 1.0 - left_mse / right_mse,
    }


def _view(
    fit_native: np.ndarray,
    replication_native: np.ndarray,
    parent_config: Mapping[str, object],
    view_name: str,
):
    view = EXPECTED_VIEWS[view_name]
    fit = bin_field(fit_native, int(view["native_rows_per_bin"]))
    replication = bin_field(replication_native, int(view["native_rows_per_bin"]))
    model_slice, selection_slice = _segments(len(fit))
    field = fit_field_model(fit[model_slice])
    mechanism = parent_config["mechanism"]
    spec = ActiveRoleSpec(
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
    model = fit_active_role_model(fit[model_slice], field, spec)
    selected_rows, selected_traces = _rows(
        fit[selection_slice], model, spec, int(view["block_steps"])
    )
    references = (
        "scheduled_covariance_greedy",
        "scheduled_periodic",
        "scheduled_oldest",
    )
    reference = min(
        references,
        key=lambda name: (float(selected_rows[name].summary["full_mse"]), name),
    )
    replicated_rows, replicated_traces = _rows(
        replication, model, spec, int(view["block_steps"])
    )
    return {
        "view": view_name,
        "selected_reference": reference,
        "priority_codec": {
            "lower_scale": model.priority_codec.lower_scale,
            "upper_scale": model.priority_codec.upper_scale,
        },
        "selection": {"rows": selected_rows, "traces": selected_traces},
        "consumed_replication": {"rows": replicated_rows, "traces": replicated_traces},
    }


def _summary(view, phase, candidate_name):
    rows = view[phase]["rows"]
    traces = view[phase]["traces"]
    candidate = rows[candidate_name]
    reference_name = view["selected_reference"]
    reference = rows[reference_name]
    ideal = rows["ideal_order"]
    role = rows["timer4_rotation"]
    candidate_row = candidate.summary
    reference_row = reference.summary
    parity_axes = (
        "padded_factorial_sensing_node_bins",
        "steady_reports",
        "report_frame_bytes",
    )
    return {
        "candidate": candidate_name,
        "reference": reference_name,
        "full_gain": 1.0
        - float(candidate_row["full_mse"]) / float(reference_row["full_mse"]),
        "ideal_order_task_degradation": float(candidate_row["full_mse"])
        / float(ideal.summary["full_mse"])
        - 1.0,
        "role_gain": 1.0
        - float(candidate_row["full_mse"]) / float(role.summary["full_mse"]),
        "common_unreported": _common(
            candidate,
            reference,
            traces[candidate_name].actions,
            traces[reference_name].actions,
        ),
        "exact_parity": {
            axis: candidate_row[axis] == reference_row[axis] for axis in parity_axes
        },
        "minimum_required_work": {
            axis: candidate_row[axis]
            for axis in (
                "active_sensing_node_bins",
                "steady_reports",
                "report_frame_bytes",
                "candidate_role_sync_frame_bytes",
                "priority_evaluations",
                "priority_timer_elapsed_minislots",
                "priority_timer_listening_node_minislots",
                "priority_grant_frame_bytes",
                "priority_grant_rx_frame_bytes",
            )
        },
        "reference_minimum_required_work": {
            axis: reference_row[axis]
            for axis in (
                "minimum_required_sensing_node_bins",
                "steady_reports",
                "report_frame_bytes",
                "minimum_required_role_sync_frame_bytes",
                "causal_schedule_frame_bytes",
                "causal_schedule_rx_frame_bytes",
            )
        },
        "priority_saturation_rate": int(candidate_row["priority_saturations"])
        / int(candidate_row["priority_evaluations"]),
        "padded_task_attribution_only": {
            "reference_task_mse": reference_row["full_mse"],
            "charged_work_identical_by_construction": True,
        },
        "system_work_nonincrease": False,
    }


def run_priority_access_development_matrix(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_priority_access_config(config_path)
    parent = load_active_role_config(PARENT_CONFIG)
    fit = load_development_campaign("Sample00", root=data_root)
    replication = load_development_campaign("Sample01", root=data_root)
    views = {
        name: _view(fit.temperature_c, replication.temperature_c, parent, name)
        for name in EXPECTED_VIEWS
    }
    minimum = float(config["decision"]["minimum_full_gain"])
    feasible_bits = []
    for bits in config["access"]["candidate_bits"]:
        name = f"timer{bits}"
        if all(
            _summary(view, "selection", name)["full_gain"] >= minimum
            and _summary(view, "selection", name)["ideal_order_task_degradation"] <= 0.10
            for view in views.values()
        ):
            feasible_bits.append(bits)
    selected_bits = min(feasible_bits) if feasible_bits else None
    if selected_bits != int(config["selection"]["expected_selected_bits"]):
        raise RuntimeError("Indoor priority-access selected bit width changed")
    candidate_name = f"timer{selected_bits}"
    serializable_views = {}
    checks = {}
    for view_name, view in views.items():
        output = {
            "view": view_name,
            "selected_reference": view["selected_reference"],
            "priority_codec": view["priority_codec"],
        }
        for phase in ("selection", "consumed_replication"):
            rows = {
                name: result.summary for name, result in view[phase]["rows"].items()
            }
            comparison = _summary(view, phase, candidate_name)
            output[phase] = {"rows": rows, "comparison": comparison}
            checks[f"{view_name}_{phase}_full_gain"] = comparison["full_gain"] >= minimum
            checks[f"{view_name}_{phase}_role_gain"] = (
                comparison["role_gain"] >= float(config["decision"]["minimum_role_gain"])
            )
            checks[f"{view_name}_{phase}_priority_saturation"] = (
                comparison["priority_saturation_rate"]
                < float(config["decision"]["require_priority_saturation_below"])
            )
            checks[f"{view_name}_{phase}_parity"] = all(
                comparison["exact_parity"].values()
            )
        serializable_views[view_name] = output
    passes = all(checks.values())
    return {
        "schema": "autorole.indoor_spatial_patterns_priority_access_development_result",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path)),
        "config_sha256": sha256_path(config_path),
        "fit_campaign": "Sample00",
        "consumed_replication_campaign": "Sample01",
        "held_deployment_opened": False,
        "feasible_bit_widths_on_Sample00": feasible_bits,
        "selected_bit_width": selected_bits,
        "views": serializable_views,
        "checks": checks,
        "passes_consumed_priority_access_screen": passes,
        "system_admission_evaluated": False,
        "decision": config["decision"]["success"] if passes else config["decision"]["failure"],
        "claim_boundary": config["claim_boundary"],
    }


__all__ = [
    "ACCESS_ARMS",
    "DEFAULT_CONFIG",
    "load_priority_access_config",
    "run_priority_access_development_matrix",
    "sha256_path",
]
