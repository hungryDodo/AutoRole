"""Development-only EPA persistent task-conflict slot feasibility experiment."""

from __future__ import annotations

import hashlib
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
from autorole.data.epa_aqs_pm25_event_profile import (
    DEVELOPMENT_BOUNDARY,
    LabelData,
    average_precision,
    change_label,
    fit_change_calibration,
    load_event_profile_config,
    sha256_path,
)
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS
from autorole.data.epa_aqs_pm25_sentinel_factorial import (
    load_sentinel_factorial_config,
)
from autorole.data.epa_aqs_pm25_sentinel_model import (
    build_sentinel_action,
    detect_sentinel_events,
    fit_detector_calibration,
    full_onset_risk,
)
from autorole.data.epa_aqs_pm25_task_conflict_slots import (
    fit_conflict_slots,
    geometry_spread_slots,
    pair_conflict_weights,
    public_hash_slots,
)
from autorole.data.epa_aqs_pm25_task_conflict_slots_metrics import (
    MATCHED_CONTROLS,
    MECHANISMS,
    compare_field,
    replay_row,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_task_conflict_slots.yaml"
PARENT_RESULT = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_threshold_priority_access_v1.json"
EXPECTED_PARENT_SHA256 = "dbdf14e42318fc92043d79f78fdfa7e94cf50374acdb37ee1c121abc95dfe8e6"


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_task_conflict_slots_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical"
    )
    if config != canonical:
        raise ValueError("EPA task-conflict-slot config differs from canonical")
    source = _mapping(config.get("source"), "source")
    task = _mapping(config.get("task"), "task")
    matrix = _mapping(config.get("matrix"), "matrix")
    role_fit = _mapping(config.get("role_fit"), "role fit")
    access = _mapping(config.get("access"), "access")
    statistics = _mapping(config.get("statistics"), "statistics")
    cost = _mapping(config.get("cost"), "cost")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    fields = source.get("fields")
    if not isinstance(fields, list):
        raise ValueError("EPA task-conflict fields are missing")
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_task_conflict_slots"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_task_conflict_slots_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_task_conflict_slots_v1.json"
        or source.get("development_boundary")
        != str(DEVELOPMENT_BOUNDARY.relative_to(ROOT))
        or source.get("development_boundary_sha256") != sha256_path(DEVELOPMENT_BOUNDARY)
        or source.get("parent_result") != str(PARENT_RESULT.relative_to(ROOT))
        or source.get("parent_result_sha256") != EXPECTED_PARENT_SHA256
        or source.get("held_year") != 2024
        or source.get("held_values_opened") is not False
        or tuple(_mapping(row, "field").get("id") for row in fields) != FIELD_IDS
        or tuple(_mapping(row, "field").get("role") for row in fields)
        != ("mechanism_selection", "temporal_replication",
            "cross_geometry_replication", "cross_geometry_replication")
        or task.get("label") != "fit_ar95_spatial_change"
        or float(task.get("semantic_crossing_threshold", 0)) != 1.0
        or int(task.get("maximum_useful_reports", 0)) != 2
        or task.get("all_nodes_sense_and_compute_local_priority") is not True
        or int(task.get("score_and_value_payload_bytes", 0)) != 4
        or tuple(matrix.get("mechanisms", ())) != MECHANISMS
        or tuple(matrix.get("matched_controls", ())) != MATCHED_CONTROLS
        or matrix.get("ceiling") != "unique_ceiling"
        or matrix.get("parent_control")
        != "receiver_uncertainty_age_pair__fit_logistic_order_statistics"
        or int(matrix.get("expected_rows", 0)) != len(FIELD_IDS) * len(MECHANISMS)
        or role_fit.get("fit_complete_hours_only") is not True
        or role_fit.get("slot_count") != "ceil_node_count_over_2"
        or role_fit.get("maximum_nodes_per_slot")
        != "ceil_node_count_over_slot_count"
        or not str(role_fit.get("public_hash_key", ""))
        or int(role_fit.get("role_switches_during_evaluation", -1)) != 0
        or access.get("public_hourly_round_start") is not True
        or int(access.get("frame_overhead_bytes", 0)) != 9
        or access.get("singleton_delivery_only") is not True
        or access.get("early_close_after_two_singleton_deliveries") is not True
        or access.get("no_link_loss_capture_retry_queue_or_hidden_terminal_model")
        is not True
        or int(statistics.get("paired_month_bootstrap_samples", 0)) < 1000
        or int(statistics.get("bootstrap_seed", 0)) != 2026092141
        or int(statistics.get("minimum_onsets_per_month", 0)) < 1
        or tuple(statistics.get("onset_detection_hours", ())) != (0, 3, 6)
        or statistics.get("episode_delay_population")
        != "observed_onset_and_observed_end_without_internal_gap"
        or statistics.get("gap_or_right_edge_episode")
        != "right_censored_and_excluded_from_delay_failure"
        or float(cost.get("parent_observed_wall_seconds", 0))
        != 70.97176265111193
        or float(cost.get("conservative_projection_multiplier", 0)) != 1.5
        or int(cost.get("maximum_pilot_seconds", 0)) != 180
        or float(decision.get("minimum_fraction_of_unique_gap_recovered", 0)) != 0.90
        or int(decision.get("minimum_fields_beating_both_controls", 0)) != 3
        or decision.get("require_positive_paired_month_interval") is not True
        or decision.get("require_no_more_event_underfill_than_each_control") is not True
        or decision.get("require_unique_ceiling_exact_all_fields") is not True
        or decision.get("require_same_compressed_slot_count_and_loads_for_candidate_and_controls")
        is not True
        or decision.get("require_same_all_node_sensing_compute_valid_hours_payload_and_close_rule")
        is not True
        or boundaries.get("exploratory_development_only") is not True
        or boundaries.get("no_2024_outcome_access") is not True
    ):
        raise ValueError("EPA task-conflict-slot boundary changed")
    return dict(config)


def load_parent_result(config: Mapping[str, object]) -> dict[str, object]:
    source = _mapping(config["source"], "source")
    if sha256_path(PARENT_RESULT) != source["parent_result_sha256"]:
        raise ValueError("EPA task-conflict parent identity changed")
    parent = _mapping(json.loads(PARENT_RESULT.read_text(encoding="utf-8")), "parent")
    checks = _mapping(parent.get("checks"), "parent checks")
    control = _mapping(parent.get("parent_control_identity"), "parent control")
    if (
        parent.get("schema") != "autorole.epa_aqs_pm25_threshold_priority_access_result"
        or parent.get("decision")
        != "EPA_AQS_UNIQUE_THRESHOLD_ACCESS_ONLY__TRANSFER_SEMANTIC_MECHANISM_TO_PHYSICAL_SOURCE"
        or parent.get("selected_mechanism") != "threshold_unique_wn"
        or control
        != {
            "selector": "receiver_uncertainty_age_pair",
            "detector": "fit_logistic_order_statistics",
        }
        or checks.get("unique_threshold_access_exact") is not True
        or checks.get("held_2024_values_opened") is not False
    ):
        raise ValueError("EPA task-conflict parent decision changed")
    return dict(parent)


def fit_assignments(
    fit: EPAAQSFieldTrace,
    fit_label: LabelData,
    config: Mapping[str, object],
) -> dict[str, object]:
    """Fit all persistent assignments without any evaluation trace or value."""
    role_fit = _mapping(config["role_fit"], "role fit")
    task = _mapping(config["task"], "task")
    complete = fit_label.node_valid.all(axis=1)
    crossings = np.asarray(
        fit_label.severity[complete] >= float(task["semantic_crossing_threshold"]),
        dtype=np.bool_,
    )
    nodes = len(fit.node_ids)
    slots = math.ceil(nodes / 2)
    public_key = f"{role_fit['public_hash_key']}/{fit.deployment}/{fit.year}"
    assignments = {
        "fit_task_conflict": fit_conflict_slots(
            crossings, fit.coordinates_lat_lon, slots
        ),
        "geometry_far": geometry_spread_slots(
            fit.coordinates_lat_lon, slots, node_ids=fit.node_ids
        ),
        "public_hash": public_hash_slots(fit.node_ids, slots, public_key),
        "unique_ceiling": np.arange(nodes, dtype=np.int64),
    }
    loads = {
        name: tuple(np.bincount(value, minlength=int(value.max()) + 1).tolist())
        for name, value in assignments.items()
    }
    if len({tuple(sorted(loads[name])) for name in MECHANISMS[:-1]}) != 1:
        raise ValueError("EPA task-conflict matched slot loads differ")
    weights = pair_conflict_weights(crossings)
    details = {}
    for name, assignment in assignments.items():
        payload = json.dumps(
            [fit.deployment, fit.year, list(fit.node_ids), name, assignment.tolist()],
            separators=(",", ":"), ensure_ascii=True,
        ).encode("ascii")
        within = sum(
            int(weights[left, right])
            for left in range(nodes) for right in range(left + 1, nodes)
            if assignment[left] == assignment[right]
        )
        assignment.setflags(write=False)
        details[name] = {
            "assignment": assignment,
            "slots": int(assignment.max()) + 1,
            "slot_loads": loads[name],
            "fit_within_slot_conflict_weight": within,
            "assignment_sha256": hashlib.sha256(payload).hexdigest(),
        }
    return {
        "fit_complete_hours": int(complete.sum()),
        "fit_event_hours": int(np.sum(crossings.sum(axis=1) >= 2)),
        "fit_pair_conflict_weight_total": int(np.triu(weights, 1).sum()),
        "pair_conflict_weights": weights,
        "mechanisms": details,
    }


def _parent_field_rows(
    parent: Mapping[str, object], field: str,
) -> tuple[Mapping[str, object], ...]:
    rows = tuple(
        _mapping(row, "parent row") for row in parent["rows"]  # type: ignore[index]
        if row.get("field") == field and row.get("mechanism") == "threshold_unique_wn"
    )
    if not rows:
        raise ValueError("EPA task-conflict parent field rows are missing")
    return rows


def _common_parent_value(
    rows: tuple[Mapping[str, object], ...], key: str,
) -> object:
    values = {row[key] for row in rows}
    if len(values) != 1:
        raise ValueError(f"EPA task-conflict parent {key} differs across seeds")
    return next(iter(values))


def _reproduce_parent_control(
    field: str,
    fit: EPAAQSFieldTrace,
    fit_label: LabelData,
    evaluation: EPAAQSFieldTrace,
    label: LabelData,
    calibration: object,
    detector_calibration: object,
    parent: Mapping[str, object],
) -> dict[str, object]:
    identity = _mapping(parent["parent_control_identity"], "parent control")
    action = build_sentinel_action(
        fit, fit_label, evaluation, label, calibration, str(identity["selector"])
    )
    detection = detect_sentinel_events(
        label, action, detector_calibration, str(identity["detector"])
    )
    score = np.full(len(evaluation.timestamps_gmt), np.nan)
    score[list(action.decision_indices)] = detection.scores
    state_valid = label.node_valid.all(axis=1) & np.isfinite(score)
    risk, onset = full_onset_risk(label)
    onset_valid = risk & np.isfinite(score)
    onset_ap = average_precision(onset, score, onset_valid)
    parent_comparison = _mapping(
        _mapping(parent["comparisons_to_parent_control"], "parent comparisons")[field],
        "parent comparison",
    )
    parent_unique = _mapping(parent_comparison["threshold_unique_wn"], "parent unique")
    parent_rows = _parent_field_rows(parent, field)
    expected = {
        "decision_hours": int(_common_parent_value(parent_rows, "decision_hours")),
        "event_positive_hours": int(
            _common_parent_value(parent_rows, "event_positive_hours")
        ),
        "onsets": int(_common_parent_value(parent_rows, "onsets")),
        "change_calibration_sha256": str(
            _common_parent_value(parent_rows, "change_calibration_sha256")
        ),
    }
    observed = {
        "decision_hours": len(action.decision_indices),
        "event_positive_hours": int(np.sum(state_valid & label.field_event)),
        "onsets": int(np.sum(onset & onset_valid)),
        "change_calibration_sha256": action.change_calibration_sha256,
    }
    expected_ap = float(parent_unique["reference_onset_average_precision"])
    if (
        observed != expected
        or int(state_valid.sum()) != len(action.decision_indices)
        or not math.isclose(onset_ap, expected_ap, abs_tol=1e-12)
    ):
        raise ValueError("EPA task-conflict parent control no longer reproduces")
    digest = hashlib.sha256()
    for mask in (state_valid, onset_valid, onset):
        digest.update(np.packbits(mask, bitorder="little").tobytes())
    digest.update(str(len(state_valid)).encode())
    return {
        "reproduced": True,
        "selector": identity["selector"],
        "detector": identity["detector"],
        "onset_average_precision": onset_ap,
        "decision_hours": observed["decision_hours"],
        "event_state_hours": int(state_valid.sum()),
        "event_positive_hours": observed["event_positive_hours"],
        "onset_risk_hours": int(onset_valid.sum()),
        "onsets": observed["onsets"],
        "action_sha256": action.action_sha256,
        "change_calibration_sha256": action.change_calibration_sha256,
        "detector_calibration_sha256": detection.detector_calibration_sha256,
        "evaluation_masks_sha256": digest.hexdigest(),
    }


def evaluate_task_conflict_slots(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace],
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict[str, object]:
    source = _mapping(config["source"], "source")
    event_config = load_event_profile_config()
    change_config = _mapping(
        _mapping(event_config["labels"], "labels")["fit_ar95_spatial_change"],
        "change label",
    )
    sentinel_config = load_sentinel_factorial_config()
    detector_config = _mapping(sentinel_config["detector"], "detector")
    fit_cache: dict[tuple[str, int], tuple[object, ...]] = {}
    rows: list[dict[str, object]] = []
    score_lookup: dict[tuple[str, str], np.ndarray] = {}
    label_lookup: dict[str, tuple[EPAAQSFieldTrace, LabelData]] = {}
    parent_reproductions: dict[str, dict[str, object]] = {}
    assignments_output: dict[str, object] = {}
    for raw in source["fields"]:  # type: ignore[index]
        field_row = _mapping(raw, "field")
        field, role = str(field_row["id"]), str(field_row["role"])
        fit_key = str(field_row["fit_deployment"]), int(field_row["fit_year"])
        evaluation_key = (
            str(field_row["evaluation_deployment"]), int(field_row["evaluation_year"])
        )
        if fit_key not in fit_cache:
            fit = traces[fit_key]
            calibration = fit_change_calibration(
                fit,
                ridge=float(change_config["ridge"]),
                quantile=float(change_config["absolute_residual_fit_quantile"]),
            )
            fit_label = change_label(
                fit, calibration,
                minimum_nodes=int(change_config["minimum_changing_nodes"]),
            )
            detector_calibration = fit_detector_calibration(
                fit,
                fit_label,
                calibration,
                severity_clip=float(detector_config["severity_clip"]),
                logistic_ridge=float(detector_config["logistic_ridge"]),
                logistic_iterations=int(detector_config["logistic_newton_iterations"]),
                extent_ridge=float(detector_config["extent_ridge"]),
                negative_quantile=float(
                    detector_config["negative_score_quantile_for_alert"]
                ),
            )
            fitted = fit_assignments(fit, fit_label, config)
            parent_calibration = _mapping(
                _mapping(parent["calibrations"], "parent calibrations")[
                    f"{fit_key[0]}_{fit_key[1]}"
                ],
                "parent calibration",
            )
            if (
                calibration.sha256 != parent_calibration["change_calibration_sha256"]
                or detector_calibration.sha256
                != parent_calibration["detector_calibration_sha256"]
            ):
                raise ValueError("EPA task-conflict calibration no longer reproduces")
            fit_cache[fit_key] = (
                fit, fit_label, calibration, detector_calibration, fitted
            )
            assignments_output[f"{fit_key[0]}_{fit_key[1]}"] = {
                "fit_complete_hours": fitted["fit_complete_hours"],
                "fit_event_hours": fitted["fit_event_hours"],
                "fit_pair_conflict_weight_total": fitted["fit_pair_conflict_weight_total"],
                "pair_conflict_weights": fitted["pair_conflict_weights"].tolist(),
                "mechanisms": {
                    name: {
                        key: value.tolist() if isinstance(value, np.ndarray) else value
                        for key, value in _mapping(details, "assignment details").items()
                    }
                    for name, details in _mapping(fitted["mechanisms"], "mechanisms").items()
                },
            }
        fit, fit_label, calibration, detector_calibration, fitted = fit_cache[fit_key]
        evaluation = traces[evaluation_key]
        label = change_label(
            evaluation, calibration,
            minimum_nodes=int(change_config["minimum_changing_nodes"]),
        )
        label_lookup[field] = evaluation, label
        parent_reproductions[field] = _reproduce_parent_control(
            field,
            fit,  # type: ignore[arg-type]
            fit_label,  # type: ignore[arg-type]
            evaluation,
            label,
            calibration,
            detector_calibration,
            parent,
        )
        for mechanism in MECHANISMS:
            details = _mapping(
                _mapping(fitted["mechanisms"], "mechanisms")[mechanism],
                "assignment details",
            )
            row, score = replay_row(
                field, role, mechanism, evaluation, label,
                np.asarray(details["assignment"]), str(details["assignment_sha256"]), config,
            )
            row["fit_within_slot_conflict_weight"] = int(
                details["fit_within_slot_conflict_weight"]
            )
            rows.append(row)
            score_lookup[field, mechanism] = score
    row_lookup = {
        (str(row["field"]), str(row["mechanism"])): row for row in rows
    }
    comparisons = {}
    for field in FIELD_IDS:
        trace, label = label_lookup[field]
        comparisons[field] = compare_field(
            field, trace, label,
            {name: row_lookup[field, name] for name in MECHANISMS},
            {name: score_lookup[field, name] for name in MECHANISMS},
            parent_reproductions[field], config,
        )
    decision_config = _mapping(config["decision"], "decision")
    fields_beating = sum(
        bool(value["candidate_beats_both_controls"])
        for value in comparisons.values()
    )
    gap_pass = all(
        float(value["candidate_fraction_of_unique_gap_recovered"])
        >= float(decision_config["minimum_fraction_of_unique_gap_recovered"])
        for value in comparisons.values()
    )
    unique_exact = all(
        math.isclose(
            float(row_lookup[field, "unique_ceiling"]["onset_average_precision"]),
            1.0, abs_tol=1e-12,
        )
        and int(row_lookup[field, "unique_ceiling"]["access_underfilled_event_steps"])
        == 0
        for field in FIELD_IDS
    )
    matched_slot_counts_and_loads = all(
        len({
            (int(row_lookup[field, name]["slots"]),
             tuple(sorted(row_lookup[field, name]["slot_loads"])))
            for name in MECHANISMS[:-1]
        }) == 1 for field in FIELD_IDS
    )
    same_sensing_and_compute = all(
        len({
            (int(row_lookup[field, name]["all_node_sensing_ops"]),
             int(row_lookup[field, name]["all_node_priority_compute_ops"]))
            for name in MECHANISMS
        }) == 1 for field in FIELD_IDS
    )
    same_valid_payload_close = all(
        len({
            (int(row_lookup[field, name]["decision_hours"]),
             int(row_lookup[field, name]["data_frame_bytes"]),
             int(row_lookup[field, name]["close_frame_bytes"]))
            for name in MECHANISMS
        }) == 1
        and all(
            int(row_lookup[field, name]["gateway_close_tx_bytes"])
            == int(row_lookup[field, name]["early_close_rounds"])
            * int(row_lookup[field, name]["close_frame_bytes"])
            and int(row_lookup[field, name]["sensor_close_rx_bytes"])
            == int(row_lookup[field, name]["suppressed_high_nodes"])
            * int(row_lookup[field, name]["close_frame_bytes"])
            for name in MECHANISMS
        )
        for field in FIELD_IDS
    )
    parent_reproduced = all(
        row["reproduced"] is True for row in parent_reproductions.values()
    )
    zero_role_switches = all(int(row["role_switches"]) == 0 for row in rows)
    passes = (
        fields_beating >= int(decision_config["minimum_fields_beating_both_controls"])
        and gap_pass
        and unique_exact
        and matched_slot_counts_and_loads
        and same_sensing_and_compute
        and same_valid_payload_close
        and parent_reproduced
        and zero_role_switches
    )
    return {
        "schema": "autorole.epa_aqs_pm25_task_conflict_slots_result",
        "schema_version": 1,
        "id": config["id"],
        "decision": (
            "EPA_AQS_TASK_CONFLICT_SLOTS_PASS__TEST_ROLE_UPDATE"
            if passes else
            "EPA_AQS_TASK_CONFLICT_SLOTS_REJECT__REASSESS_DISTINCT_ROUTE"
        ),
        "selected_mechanism": "fit_task_conflict" if passes else None,
        "assignments": assignments_output,
        "parent_control_reproductions": parent_reproductions,
        "rows": rows,
        "comparisons": comparisons,
        "checks": {
            "rows": len(rows),
            "expected_rows": len(FIELD_IDS) * len(MECHANISMS),
            "fields_beating_both_controls": fields_beating,
            "required_fields_beating_both_controls": int(
                decision_config["minimum_fields_beating_both_controls"]
            ),
            "all_fields_recover_minimum_unique_gap": gap_pass,
            "unique_ceiling_exact": unique_exact,
            "matched_slot_counts_and_loads": matched_slot_counts_and_loads,
            "same_candidate_sensing_and_compute": same_sensing_and_compute,
            "same_valid_hours_payload_and_close_rule": same_valid_payload_close,
            "all_role_switch_counts_zero": zero_role_switches,
            "all_parent_controls_reproduced": parent_reproduced,
            "all_arms_task_admission_ineligible": all(
                row["task_admission_eligible"] is False for row in rows
            ),
            "held_2024_values_opened": False,
        },
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_task_conflict_slots_experiment(
    *, config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_task_conflict_slots_config(config_path)
    parent = load_parent_result(config)
    traces = load_development_fields(
        load_boundary(DEVELOPMENT_BOUNDARY), root=data_root, years=(2021, 2022, 2023)
    )
    result = evaluate_task_conflict_slots(traces, config, parent)
    result["config_sha256"] = sha256_path(config_path)
    result["development_boundary_sha256"] = sha256_path(DEVELOPMENT_BOUNDARY)
    result["parent_artifact_sha256"] = _mapping(config["source"], "source")[
        "parent_result_sha256"
    ]
    return result


__all__ = [
    "DEFAULT_CONFIG", "MECHANISMS", "PARENT_RESULT", "evaluate_task_conflict_slots",
    "fit_assignments", "load_parent_result", "load_task_conflict_slots_config",
    "run_task_conflict_slots_experiment",
]
