"""Bounded LAB1 development matrix for causal active roles and local VoI."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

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
DEFAULT_CONFIG = ROOT / "configs/tasks/indoor_spatial_patterns_active_role_development.yaml"
EXPECTED_VIEWS = {
    "five_minute": {"native_rows_per_bin": 30, "epoch_steps": 12, "block_steps": 288},
    "fifteen_minute": {"native_rows_per_bin": 90, "epoch_steps": 4, "block_steps": 96},
}
EXPECTED_ARMS = (
    ("persistent_covariance__local_voi", "persistent_covariance", "local_voi"),
    ("covariance_no_hysteresis__local_voi", "covariance_no_hysteresis", "local_voi"),
    ("periodic_rotation__local_voi", "periodic_rotation", "local_voi"),
    ("fit_static__local_voi", "fit_static", "local_voi"),
    ("persistent_covariance__periodic", "persistent_covariance", "periodic"),
    ("persistent_covariance__oldest", "persistent_covariance", "oldest"),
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


def load_active_role_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    if (
        config.get("schema") != "autorole.indoor_spatial_patterns_active_role_development"
        or config.get("schema_version") != 1
        or config.get("id") != "indoor_spatial_patterns_active_role_development_v1"
        or config.get("output_json")
        != "outputs/p1r_indoor/indoor_spatial_patterns_active_role_development_v1.json"
    ):
        raise ValueError("Indoor active-role config identity changed")
    source = _mapping(config.get("source"), "source")
    boundary = ROOT / str(source.get("boundary", ""))
    if (
        source.get("boundary")
        != "configs/tasks/indoor_spatial_patterns_transfer_boundary.yaml"
        or source.get("boundary_sha256") != sha256_path(boundary)
        or source.get("model_and_codec_fit") != "Sample00_first_half"
        or source.get("mechanism_selection") != "Sample00_final_quarter"
        or source.get("consumed_replication") != "Sample01_complete"
        or source.get("held_deployment")
        != ["Sample02", "Sample03", "Sample04", "Sample05"]
        or source.get("held_opened") is not False
    ):
        raise ValueError("Indoor active-role source boundary changed")
    task = _mapping(config.get("task"), "task")
    if (
        task.get("channel") != "temperature_c"
        or int(task.get("node_count", 0)) != 13
        or int(task.get("native_period_seconds", 0)) != 10
        or task.get("views") != EXPECTED_VIEWS
        or task.get("target")
        != "current_complete_13_node_field_after_same_bin_reports"
    ):
        raise ValueError("Indoor active-role task changed")
    mechanism = _mapping(config.get("mechanism"), "mechanism")
    if (
        int(mechanism.get("active_count", 0)) != 8
        or float(mechanism.get("incumbent_multiplier", 0)) != 1.5
        or float(mechanism.get("q7_scale_margin", 0)) != 4.0
        or float(mechanism.get("static_gain_damping", 0)) != 0.5
        or mechanism.get("report_cycle") != [3, 3, 3, 2, 2]
        or int(mechanism.get("role_bitmap_bytes", 0)) != 2
        or int(mechanism.get("report_payload_bytes", 0)) != 2
        or int(mechanism.get("frame_overhead_bytes", -1)) != 9
        or mechanism.get("access_model")
        != "ideal_collision_free_priority_contention_ceiling"
        or mechanism.get("state_update")
        != "own_report_only_between_hourly_sink_syncs"
    ):
        raise ValueError("Indoor active-role mechanism changed")
    arms = _mapping(config.get("arms"), "arms")
    rows = arms.get("rows")
    observed = tuple(
        (row.get("name"), row.get("role"), row.get("report"))
        for row in rows
    ) if isinstance(rows, list) and all(isinstance(row, dict) for row in rows) else ()
    if (
        arms.get("primary") != EXPECTED_ARMS[0][0]
        or observed != EXPECTED_ARMS
        or arms.get("strongest_fast_reference")
        != ["persistent_covariance__periodic", "persistent_covariance__oldest"]
        or arms.get("role_adaptation_reference") != "periodic_rotation__local_voi"
        or arms.get("persistence_reference") != "covariance_no_hysteresis__local_voi"
    ):
        raise ValueError("Indoor active-role arm roster changed")
    selection = _mapping(config.get("selection"), "selection")
    if (
        selection.get("parameters_fit_only_on_Sample00_first_half") is not True
        or selection.get("mechanism_was_designed_after_inspecting_consumed_LAB1_diagnostics")
        is not True
        or selection.get("evidence_class") != "consumed_development_mechanism_screen"
        or selection.get("paired_intervals_are_descriptive_not_confirmatory") is not True
        or selection.get("Sample01_is_consumed_replication_not_fresh_validation") is not True
        or selection.get("LAB2_may_not_open_from_this_result") is not True
    ):
        raise ValueError("Indoor active-role evidence boundary changed")
    decision = _mapping(config.get("decision"), "decision")
    if (
        float(decision.get("minimum_task_gain", -1)) != 0.15
        or float(decision.get("minimum_common_unreported_gain_for_spatial_claim", -1))
        != 0.15
        or decision.get("require_selection_and_replication_both_views") is not True
        or decision.get("require_zero_q7_saturation") is not True
        or decision.get("require_exact_report_and_sensing_parity") is not True
        or decision.get("success") != "CONTINUE_TO_PAID_MAC_AND_LINK_DEVELOPMENT"
        or decision.get("failure") != "REWORK_OR_CLOSE_WITHOUT_HELD"
        or decision.get(
            "common_unreported_failure_narrows_to_active_reporting_not_spatial_reconstruction"
        )
        is not True
    ):
        raise ValueError("Indoor active-role decision rule changed")
    limits = _mapping(config.get("limits"), "limits")
    if (
        int(limits.get("numerical_threads", 0)) != 1
        or int(limits.get("rows_per_phase_and_view", 0)) != len(EXPECTED_ARMS)
        or limits.get("no_held_training_hardware_or_radio_run") is not True
    ):
        raise ValueError("Indoor active-role limits changed")
    return dict(config)


def _segments(length: int) -> tuple[slice, slice]:
    halfway = int(math.floor(length * 0.5))
    three_quarters = int(math.floor(length * 0.75))
    if halfway < 100 or length - three_quarters < 100:
        raise ValueError("Indoor active-role campaign is too short")
    return slice(0, halfway), slice(three_quarters, length)


def _run_rows(
    values: np.ndarray,
    model: object,
    spec: ActiveRoleSpec,
    *,
    block_steps: int,
) -> tuple[dict[str, ActiveRoleDecodeResult], dict[str, object]]:
    rows: dict[str, ActiveRoleDecodeResult] = {}
    traces = {}
    for name, role, report in EXPECTED_ARMS:
        trace = build_active_role_trace(
            values, model, spec, role_policy=role, report_policy=report
        )
        rows[name] = decode_active_role_trace(
            values, model, spec, trace, block_steps=block_steps
        )
        traces[name] = trace
    return rows, traces


def _common_unreported(
    candidate: ActiveRoleDecodeResult,
    reference: ActiveRoleDecodeResult,
    candidate_actions: np.ndarray,
    reference_actions: np.ndarray,
) -> dict[str, float | int]:
    mask = ~candidate_actions[1:] & ~reference_actions[1:]
    count = int(mask.sum())
    left = float(candidate.squared_error[mask].mean())
    right = float(reference.squared_error[mask].mean())
    return {"n": count, "candidate_mse": left, "reference_mse": right, "gain": 1 - left / right}


def _paired_interval(
    candidate: Mapping[str, object], reference: Mapping[str, object]
) -> list[float]:
    left = candidate["blocks"]
    right = reference["blocks"]
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
        raise ValueError("Indoor active-role paired blocks differ")
    generator = np.random.default_rng(2026090402)
    gains = []
    for roster in generator.integers(0, len(left), size=(4000, len(left))):
        left_mse = sum(left[index]["sse"] for index in roster) / sum(
            left[index]["n"] for index in roster
        )
        right_mse = sum(right[index]["sse"] for index in roster) / sum(
            right[index]["n"] for index in roster
        )
        gains.append(1.0 - left_mse / right_mse)
    return [float(value) for value in np.quantile(gains, (0.025, 0.975))]


def _comparison(
    rows: Mapping[str, ActiveRoleDecodeResult],
    traces: Mapping[str, object],
    reference_name: str,
) -> dict[str, object]:
    candidate_name = EXPECTED_ARMS[0][0]
    candidate = rows[candidate_name].summary
    reference = rows[reference_name].summary
    role_name = "periodic_rotation__local_voi"
    direct_name = "covariance_no_hysteresis__local_voi"
    role = rows[role_name].summary
    direct = rows[direct_name].summary
    parity = {
        "reports": candidate["steady_reports"] == reference["steady_reports"],
        "sensing": candidate["active_sensing_node_bins"]
        == reference["active_sensing_node_bins"],
        "report_frames": candidate["report_frame_bytes"] == reference["report_frame_bytes"],
    }
    return {
        "candidate": candidate_name,
        "strongest_fast_reference": reference_name,
        "full_gain_over_fast_reference": 1.0
        - float(candidate["full_mse"]) / float(reference["full_mse"]),
        "full_gain_over_periodic_role": 1.0
        - float(candidate["full_mse"]) / float(role["full_mse"]),
        "common_unreported": _common_unreported(
            rows[candidate_name],
            rows[reference_name],
            traces[candidate_name].actions,
            traces[reference_name].actions,
        ),
        "descriptive_paired_block_gain_interval_95": _paired_interval(
            candidate, reference
        ),
        "persistence_tradeoff": {
            "mse_change_vs_no_hysteresis": float(candidate["full_mse"])
            / float(direct["full_mse"])
            - 1.0,
            "role_replacement_reduction": 1.0
            - float(candidate["role_replacements_per_epoch"])
            / float(direct["role_replacements_per_epoch"]),
        },
        "minimum_required_work": {
            "exact_parity": parity,
            "candidate_extra_q7_sync_payload_bytes": int(
                candidate["q7_state_sync_payload_bytes"]
            ),
            "candidate_extra_contention_node_slots": int(
                candidate["ideal_priority_contention_node_slots"]
            ),
            "system_work_nonincrease": False,
        },
    }


def run_active_role_development_view(
    fit_native: np.ndarray,
    replication_native: np.ndarray,
    config: Mapping[str, object],
    view_name: str,
) -> dict[str, object]:
    view = EXPECTED_VIEWS[view_name]
    fit = bin_field(fit_native, int(view["native_rows_per_bin"]))
    replication = bin_field(replication_native, int(view["native_rows_per_bin"]))
    model_slice, selection_slice = _segments(len(fit))
    field = fit_field_model(fit[model_slice])
    mechanism = config["mechanism"]
    spec = ActiveRoleSpec(
        node_count=13,
        active_count=int(mechanism["active_count"]),
        epoch_steps=int(view["epoch_steps"]),
        incumbent_multiplier=float(mechanism["incumbent_multiplier"]),
        q7_scale_margin=float(mechanism["q7_scale_margin"]),
        gain_damping=float(mechanism["static_gain_damping"]),
        report_cycle=tuple(int(value) for value in mechanism["report_cycle"]),
        role_bitmap_bytes=int(mechanism["role_bitmap_bytes"]),
        report_payload_bytes=int(mechanism["report_payload_bytes"]),
        frame_overhead_bytes=int(mechanism["frame_overhead_bytes"]),
    )
    model = fit_active_role_model(fit[model_slice], field, spec)
    selection_rows, selection_traces = _run_rows(
        fit[selection_slice], model, spec, block_steps=int(view["block_steps"])
    )
    reference_names = tuple(config["arms"]["strongest_fast_reference"])
    reference = min(
        reference_names,
        key=lambda name: (float(selection_rows[name].summary["full_mse"]), name),
    )
    replication_rows, replication_traces = _run_rows(
        replication, model, spec, block_steps=int(view["block_steps"])
    )
    return {
        "view": view_name,
        "fit_bins": len(fit),
        "replication_bins": len(replication),
        "model_segment": [model_slice.start or 0, model_slice.stop],
        "selection_segment": [selection_slice.start, selection_slice.stop],
        "selected_fast_reference": reference,
        "q7_scale_celsius": model.q7_scale.tolist(),
        "fit_static_nodes_zero_based": list(model.fit_static_nodes),
        "selection": {
            "rows": {name: result.summary for name, result in selection_rows.items()},
            "comparison": _comparison(selection_rows, selection_traces, reference),
        },
        "consumed_replication": {
            "rows": {name: result.summary for name, result in replication_rows.items()},
            "comparison": _comparison(replication_rows, replication_traces, reference),
        },
    }


def run_active_role_development_matrix(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_active_role_config(config_path)
    fit = load_development_campaign("Sample00", root=data_root)
    replication = load_development_campaign("Sample01", root=data_root)
    views = {
        name: run_active_role_development_view(
            fit.temperature_c, replication.temperature_c, config, name
        )
        for name in EXPECTED_VIEWS
    }
    minimum = float(config["decision"]["minimum_task_gain"])
    common_minimum = float(
        config["decision"]["minimum_common_unreported_gain_for_spatial_claim"]
    )
    checks = {}
    spatial_checks = {}
    for view_name, view in views.items():
        for phase in ("selection", "consumed_replication"):
            comparison = view[phase]["comparison"]
            checks[f"{view_name}_{phase}_fast_gain"] = (
                comparison["full_gain_over_fast_reference"] >= minimum
            )
            checks[f"{view_name}_{phase}_role_gain"] = (
                comparison["full_gain_over_periodic_role"] >= minimum
            )
            primary = view[phase]["rows"][EXPECTED_ARMS[0][0]]
            checks[f"{view_name}_{phase}_zero_q7_saturation"] = (
                primary["q7_saturations"] == 0
            )
            checks[f"{view_name}_{phase}_report_sensing_parity"] = all(
                comparison["minimum_required_work"]["exact_parity"].values()
            )
            spatial_checks[f"{view_name}_{phase}_common_unreported_gain"] = (
                comparison["common_unreported"]["gain"] >= common_minimum
            )
    passes = all(checks.values())
    spatial_passes = all(spatial_checks.values())
    return {
        "schema": "autorole.indoor_spatial_patterns_active_role_development_result",
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(Path(config_path)),
        "config_sha256": sha256_path(config_path),
        "fit_campaign": "Sample00",
        "consumed_replication_campaign": "Sample01",
        "held_deployment_opened": False,
        "views": views,
        "task_mechanism_checks": checks,
        "passes_consumed_development_screen": passes,
        "spatial_reconstruction_checks": spatial_checks,
        "passes_spatial_reconstruction_screen": spatial_passes,
        "supported_mechanism_scope": (
            "active_reporting_and_resource_allocation"
            if passes and not spatial_passes
            else "full_field_and_common_unreported_reconstruction"
            if passes
            else "none"
        ),
        "system_admission_evaluated": False,
        "decision": config["decision"]["success"] if passes else config["decision"]["failure"],
        "next_required_boundary": (
            "explicit_paid_priority_MAC_and_link_outcomes_before_any_held_opening"
        ),
        "claim_boundary": config["claim_boundary"],
    }


__all__ = [
    "DEFAULT_CONFIG",
    "EXPECTED_ARMS",
    "EXPECTED_VIEWS",
    "load_active_role_config",
    "run_active_role_development_matrix",
    "run_active_role_development_view",
    "sha256_path",
]
