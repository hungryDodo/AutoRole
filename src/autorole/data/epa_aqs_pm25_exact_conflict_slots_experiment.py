"""Exact fit-only successor to the frozen EPA task-conflict slot pilot.

This module deliberately treats evidence461 as a replayable parent boundary.
It re-creates every predecessor arm before comparing the exact capacity-two
assignment, and never opens the held 2024 values.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT, EPAAQSFieldTrace, load_boundary, load_development_fields,
)
from autorole.data.epa_aqs_pm25_event_profile import (
    DEVELOPMENT_BOUNDARY, LabelData, change_label, fit_change_calibration,
    load_event_profile_config, sha256_path,
)
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS
from autorole.data.epa_aqs_pm25_priority_access_experiment import _monthly_ap
from autorole.data.epa_aqs_pm25_task_conflict_slots import (
    exact_conflict_slots, pair_conflict_weights,
)
from autorole.data.epa_aqs_pm25_task_conflict_slots_experiment import (
    fit_assignments as _fit_predecessor_assignments,
    load_task_conflict_slots_config,
)
from autorole.data.epa_aqs_pm25_task_conflict_slots_metrics import replay_row


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_exact_conflict_slots.yaml"
BASE_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_task_conflict_slots.yaml"
PARENT_RESULT = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_task_conflict_slots_v1.json"
EXPECTED_BASE_CONFIG_SHA256 = "25fdfa6e665c50e384c3d1e547cf4c54944acde915e880f9268f6b77922411a1"
EXPECTED_PARENT_SHA256 = "5b9bdcb552fe909861552c04e817956bd0d561afce0255b03e03b1e190ca720c"
OLD_MECHANISMS = ("fit_task_conflict", "geometry_far", "public_hash", "unique_ceiling")
MECHANISMS = ("fit_exact_conflict",) + OLD_MECHANISMS
CONTROLS = ("geometry_far", "public_hash")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"EPA exact-conflict {label} must be a mapping")
    return value


def _canonical(path: str | Path) -> dict[str, object]:
    value = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical config")
    if value != canonical:
        raise ValueError("EPA exact-conflict config differs from canonical")
    return dict(value)


def load_exact_conflict_slots_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    """Load only the pinned successor contract and its pinned base contract."""
    config = _canonical(path)
    source = _mapping(config.get("source"), "source")
    matrix = _mapping(config.get("matrix"), "matrix")
    role_fit = _mapping(config.get("role_fit"), "role fit")
    statistics = _mapping(config.get("statistics"), "statistics")
    cost = _mapping(config.get("cost"), "cost")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    if (
        config.get("schema") != "autorole.epa_aqs_pm25_exact_conflict_slots"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_exact_conflict_slots_v1"
        or config.get("output_json") != "outputs/p1r_epa_aqs/epa_aqs_pm25_exact_conflict_slots_v1.json"
        or source.get("greedy_config") != str(BASE_CONFIG.relative_to(ROOT))
        or source.get("greedy_config_sha256") != EXPECTED_BASE_CONFIG_SHA256
        or source.get("greedy_result") != str(PARENT_RESULT.relative_to(ROOT))
        or source.get("greedy_result_sha256") != EXPECTED_PARENT_SHA256
        or source.get("held_year") != 2024 or source.get("held_values_opened") is not False
        or tuple(matrix.get("mechanisms", ())) != MECHANISMS
        or tuple(matrix.get("matched_decision_controls", ())) != CONTROLS
        or matrix.get("diagnostic_control") != "fit_task_conflict"
        or matrix.get("ceiling") != "unique_ceiling" or matrix.get("expected_rows") != 20
        or role_fit.get("fit_complete_hours_only") is not True
        or role_fit.get("slot_count") != "ceil_node_count_over_2"
        or role_fit.get("capacity") != 2
        or role_fit.get("solver") != "exact_minimum_weight_general_graph_matching_equivalent_bitmask_dp"
        or role_fit.get("maximum_exact_nodes") != 16
        or role_fit.get("stable_tie_identity") != "node_id"
        or role_fit.get("role_switches_during_evaluation") != 0
        or statistics.get("paired_month_bootstrap_samples") != 4000
        or statistics.get("bootstrap_seed") != 2026092141
        or statistics.get("minimum_onsets_per_month") != 2
        or statistics.get("retain_month_average_precision_vectors") is not True
        or cost.get("parent_observed_wall_seconds") != 34.380843128077686
        or cost.get("conservative_projection_multiplier") != 2.0
        or cost.get("maximum_pilot_seconds") != 120
        or decision.get("minimum_fraction_of_unique_gap_recovered") != 0.90
        or decision.get("minimum_fields_beating_both_controls") != 3
        or decision.get("require_positive_paired_month_interval") is not True
        or decision.get("require_no_more_event_underfill_than_each_control") is not True
        or decision.get("require_unique_ceiling_exact_all_fields") is not True
        or decision.get("require_exact_fit_objective_all_fields") is not True
        or decision.get("require_same_compressed_slot_count_and_loads_for_candidate_and_controls") is not True
        or decision.get("require_same_all_node_sensing_compute_valid_hours_payload_and_close_rule") is not True
        or boundaries.get("exploratory_development_only") is not True
        or boundaries.get("evaluation_boundary_already_consumed_for_route_selection") is not True
        or boundaries.get("exact_matching_is_a_correctness_control_not_novelty") is not True
        or boundaries.get("no_2024_outcome_access") is not True
    ):
        raise ValueError("EPA exact-conflict boundary changed")
    if sha256_path(BASE_CONFIG) != EXPECTED_BASE_CONFIG_SHA256:
        raise ValueError("EPA exact-conflict base config identity changed")
    load_task_conflict_slots_config(BASE_CONFIG)
    return config


def load_parent_result(config: Mapping[str, object]) -> dict[str, object]:
    """Open and validate the immutable evidence461 predecessor artifact."""
    source = _mapping(config.get("source"), "source")
    if sha256_path(PARENT_RESULT) != source.get("greedy_result_sha256"):
        raise ValueError("EPA exact-conflict parent identity changed")
    parent = _mapping(json.loads(PARENT_RESULT.read_text(encoding="utf-8")), "parent")
    _validate_parent_structure(parent)
    return dict(parent)


def _validate_parent_structure(parent: Mapping[str, object]) -> None:
    """Validate the parent content even when a source-free caller injects it."""
    checks = _mapping(parent.get("checks"), "parent checks")
    rows = parent.get("rows")
    assignments = _mapping(parent.get("assignments"), "parent assignments")
    comparisons = _mapping(parent.get("comparisons"), "parent comparisons")
    if (
        parent.get("schema") != "autorole.epa_aqs_pm25_task_conflict_slots_result"
        or parent.get("schema_version") != 1
        or parent.get("id") != "epa_aqs_pm25_task_conflict_slots_v1"
        or parent.get("decision") != "EPA_AQS_TASK_CONFLICT_SLOTS_REJECT__REASSESS_DISTINCT_ROUTE"
        or parent.get("config_sha256") != EXPECTED_BASE_CONFIG_SHA256
        or not isinstance(rows, list) or len(rows) != 16
        or set(assignments) != {"philadelphia_2021", "chicago_2022", "minneapolis_2022"}
        or checks.get("rows") != 16 or checks.get("expected_rows") != 16
        or checks.get("unique_ceiling_exact") is not True
        or checks.get("matched_slot_counts_and_loads") is not True
        or checks.get("all_role_switch_counts_zero") is not True
        or checks.get("held_2024_values_opened") is not False
        or set(comparisons) != set(FIELD_IDS)
    ):
        raise ValueError("EPA exact-conflict parent schema or decision changed")
    expected = {(field, mechanism) for field in FIELD_IDS for mechanism in OLD_MECHANISMS}
    seen = {(row.get("field"), row.get("mechanism")) for row in rows if isinstance(row, dict)}
    if seen != expected:
        raise ValueError("EPA exact-conflict parent rows changed")


def _assignment_hash(fit: EPAAQSFieldTrace, name: str, assignment: np.ndarray) -> str:
    payload = json.dumps(
        [fit.deployment, fit.year, list(fit.node_ids), name, assignment.tolist()],
        separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _minimum_capacity_two_cost(weights: np.ndarray) -> int:
    """Independently certify the small-roster pair objective by enumeration."""
    matrix = np.asarray(weights)
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] < 1
        or not np.issubdtype(matrix.dtype, np.integer)
        or np.any(matrix < 0)
        or not np.array_equal(matrix, matrix.T)
        or np.any(np.diag(matrix) != 0)
    ):
        raise ValueError("EPA exact-conflict certificate matrix is invalid")

    @lru_cache(maxsize=None)
    def solve(remaining: tuple[int, ...], singleton_left: int) -> int:
        if not remaining:
            if singleton_left:
                raise RuntimeError("EPA exact-conflict certificate left a singleton")
            return 0
        first, rest = remaining[0], remaining[1:]
        candidates: list[int] = []
        if singleton_left:
            candidates.append(solve(rest, 0))
        for position, second in enumerate(rest):
            tail = rest[:position] + rest[position + 1:]
            candidates.append(int(matrix[first, second]) + solve(tail, singleton_left))
        if not candidates:
            raise RuntimeError("EPA exact-conflict certificate found no matching")
        return min(candidates)

    return solve(tuple(range(len(matrix))), len(matrix) % 2)


def fit_assignments(
    fit: EPAAQSFieldTrace, fit_label: LabelData, base_config: Mapping[str, object],
    *, maximum_exact_nodes: int = 16,
) -> dict[str, object]:
    """Reuse all predecessor fit arms, adding an exact stable-identity arm."""
    if len(fit.node_ids) > maximum_exact_nodes:
        raise ValueError("EPA exact-conflict roster exceeds configured exact-node cap")
    fitted = _fit_predecessor_assignments(fit, fit_label, base_config)
    mechanisms = dict(_mapping(fitted["mechanisms"], "fitted mechanisms"))
    task = _mapping(base_config["task"], "base task")
    complete = fit_label.node_valid.all(axis=1)
    crossings = np.asarray(
        fit_label.severity[complete] >= float(task["semantic_crossing_threshold"]), dtype=np.bool_,
    )
    slots = math.ceil(len(fit.node_ids) / 2)
    assignment = exact_conflict_slots(
        crossings, fit.coordinates_lat_lon, slots, node_ids=fit.node_ids,
    )
    weights = pair_conflict_weights(crossings)
    within = sum(
        int(weights[left, right])
        for left in range(len(assignment)) for right in range(left + 1, len(assignment))
        if assignment[left] == assignment[right]
    )
    certified_minimum = _minimum_capacity_two_cost(weights)
    if within != certified_minimum:
        raise RuntimeError("EPA exact-conflict assignment failed its independent certificate")
    mechanisms["fit_exact_conflict"] = {
        "assignment": assignment,
        "slots": int(assignment.max()) + 1,
        "slot_loads": tuple(np.bincount(assignment).tolist()),
        "fit_within_slot_conflict_weight": int(within),
        "certified_minimum_fit_conflict_weight": int(certified_minimum),
        "fit_objective_optimality_gap": int(within - certified_minimum),
        "assignment_sha256": _assignment_hash(fit, "fit_exact_conflict", assignment),
    }
    return {**fitted, "mechanisms": mechanisms}


def _serialized_assignments(fitted: Mapping[str, object]) -> dict[str, object]:
    result = dict(fitted)
    result["pair_conflict_weights"] = np.asarray(result["pair_conflict_weights"]).tolist()
    result["mechanisms"] = {
        name: {
            key: value.tolist() if isinstance(value, np.ndarray) else list(value)
            if isinstance(value, tuple) else value
            for key, value in _mapping(details, "assignment details").items()
        }
        for name, details in _mapping(result["mechanisms"], "mechanisms").items()
    }
    return result


def _reproduce_predecessor_fit(
    fit_key: str, fitted: Mapping[str, object], parent: Mapping[str, object],
) -> None:
    expected = _mapping(_mapping(parent["assignments"], "parent assignments")[fit_key], "parent fit")
    observed = _serialized_assignments(fitted)
    for key in ("fit_complete_hours", "fit_event_hours", "fit_pair_conflict_weight_total", "pair_conflict_weights"):
        if observed.get(key) != expected.get(key):
            raise ValueError("EPA exact-conflict predecessor fit no longer reproduces")
    for name in OLD_MECHANISMS:
        if _mapping(observed["mechanisms"], "observed mechanisms")[name] != _mapping(expected["mechanisms"], "expected mechanisms")[name]:
            raise ValueError("EPA exact-conflict predecessor assignment or weight changed")


def _paired_interval(values: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("EPA exact-conflict paired month vector is invalid")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def _seed(base: int, field: str, control: str) -> int:
    return base + int.from_bytes(hashlib.sha256(f"{field}/{control}".encode()).digest()[:4], "big")


def _comparison(
    field: str, trace: EPAAQSFieldTrace, label: LabelData,
    rows: Mapping[str, Mapping[str, object]], scores: Mapping[str, np.ndarray],
    parent: Mapping[str, object], config: Mapping[str, object],
) -> dict[str, object]:
    statistics, decision = _mapping(config["statistics"], "statistics"), _mapping(config["decision"], "decision")
    months = {
        name: _monthly_ap(trace, label, scores[name], int(statistics["minimum_onsets_per_month"]))
        for name in MECHANISMS
    }
    if len({tuple(value) for value in months.values()}) != 1:
        raise ValueError("EPA exact-conflict month comparisons are not paired")
    parent_comparison = _mapping(_mapping(parent["comparisons"], "parent comparisons")[field], "parent comparison")
    reference = float(parent_comparison["reference_onset_average_precision"])
    exact_ap = float(rows["fit_exact_conflict"]["onset_average_precision"])
    unique_ap = float(rows["unique_ceiling"]["onset_average_precision"])
    if unique_ap <= reference:
        raise ValueError("EPA exact-conflict unique ceiling no longer exceeds reference")
    controls: dict[str, object] = {}
    for control in CONTROLS:
        difference = np.asarray([months["fit_exact_conflict"][month] - months[control][month] for month in months[control]])
        interval = _paired_interval(difference, int(statistics["paired_month_bootstrap_samples"]), _seed(int(statistics["bootstrap_seed"]), field, control))
        controls[control] = {
            "candidate_minus_control_onset_ap": exact_ap - float(rows[control]["onset_average_precision"]),
            "paired_month_mean_difference": float(difference.mean()),
            "paired_month_difference_bootstrap_95": list(interval),
            "positive_months": int(np.sum(difference > 0)),
            "months": len(difference),
            "positive_month_fraction": float(np.mean(difference > 0)),
            "candidate_underfill": int(rows["fit_exact_conflict"]["access_underfilled_event_steps"]),
            "control_underfill": int(rows[control]["access_underfilled_event_steps"]),
            "passes": bool(exact_ap > float(rows[control]["onset_average_precision"])
                           and interval[0] > 0
                           and int(rows["fit_exact_conflict"]["access_underfilled_event_steps"])
                           <= int(rows[control]["access_underfilled_event_steps"])),
        }
    greedy_difference = np.asarray([
        months["fit_exact_conflict"][month] - months["fit_task_conflict"][month]
        for month in months["fit_task_conflict"]
    ])
    greedy_interval = _paired_interval(
        greedy_difference, int(statistics["paired_month_bootstrap_samples"]),
        _seed(int(statistics["bootstrap_seed"]), field, "fit_task_conflict"),
    )
    return {
        "reference_onset_average_precision": reference,
        "unique_onset_average_precision": unique_ap,
        "exact_onset_average_precision": exact_ap,
        "exact_fraction_of_unique_gap_recovered": (exact_ap - reference) / (unique_ap - reference),
        "minimum_required_fraction": float(decision["minimum_fraction_of_unique_gap_recovered"]),
        "monthly_onset_average_precision": {name: {month: float(value) for month, value in vector.items()} for name, vector in months.items()},
        "controls": controls,
        "exact_vs_greedy_diagnostic": {
            "exact_minus_greedy_onset_ap": exact_ap - float(rows["fit_task_conflict"]["onset_average_precision"]),
            "paired_month_mean_difference": float(greedy_difference.mean()),
            "paired_month_difference_bootstrap_95": list(greedy_interval),
        },
        "exact_beats_both_controls": all(_mapping(value, "control")["passes"] is True for value in controls.values()),
    }


def _exact_objective_certified(
    rows: Mapping[tuple[str, str], Mapping[str, object]],
) -> bool:
    return all(
        int(rows[field, "fit_exact_conflict"]["fit_within_slot_conflict_weight"])
        == int(
            rows[field, "fit_exact_conflict"][
                "certified_minimum_fit_conflict_weight"
            ]
        )
        and int(rows[field, "fit_exact_conflict"]["fit_objective_optimality_gap"])
        == 0
        and int(rows[field, "fit_exact_conflict"]["fit_within_slot_conflict_weight"])
        <= min(
            int(rows[field, name]["fit_within_slot_conflict_weight"])
            for name in ("fit_task_conflict",) + CONTROLS
        )
        for field in FIELD_IDS
    )


def evaluate_exact_conflict_slots(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace], config: Mapping[str, object],
    parent: Mapping[str, object], *, base_config: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Evaluate the exact arm after full predecessor reproduction (no held data)."""
    _validate_parent_structure(parent)
    base = dict(base_config) if base_config is not None else load_task_conflict_slots_config(BASE_CONFIG)
    source = _mapping(base["source"], "base source")
    if source.get("held_values_opened") is not False:
        raise ValueError("EPA exact-conflict base opens held values")
    task_label = _mapping(_mapping(load_event_profile_config()["labels"], "labels")["fit_ar95_spatial_change"], "label")
    fitted_cache: dict[tuple[str, int], Mapping[str, object]] = {}
    assignment_output: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    score_lookup: dict[tuple[str, str], np.ndarray] = {}
    labels: dict[str, tuple[EPAAQSFieldTrace, LabelData]] = {}
    reproduced_old_rows = True
    for raw in source["fields"]:  # type: ignore[index]
        spec = _mapping(raw, "field")
        field, role = str(spec["id"]), str(spec["role"])
        fit_key = str(spec["fit_deployment"]), int(spec["fit_year"])
        if fit_key not in fitted_cache:
            fit = traces[fit_key]
            calibration = fit_change_calibration(fit, ridge=float(task_label["ridge"]), quantile=float(task_label["absolute_residual_fit_quantile"]))
            fit_label = change_label(fit, calibration, minimum_nodes=int(task_label["minimum_changing_nodes"]))
            fitted = fit_assignments(
                fit, fit_label, base,
                maximum_exact_nodes=int(_mapping(config["role_fit"], "role fit")["maximum_exact_nodes"]),
            )
            _reproduce_predecessor_fit(f"{fit_key[0]}_{fit_key[1]}", fitted, parent)
            fitted_cache[fit_key] = (calibration, fitted)
            assignment_output[f"{fit_key[0]}_{fit_key[1]}"] = _serialized_assignments(fitted)
        calibration, fitted = fitted_cache[fit_key]
        evaluation = traces[str(spec["evaluation_deployment"]), int(spec["evaluation_year"])]
        label = change_label(evaluation, calibration, minimum_nodes=int(task_label["minimum_changing_nodes"]))
        labels[field] = evaluation, label
        for mechanism in MECHANISMS:
            details = _mapping(_mapping(fitted["mechanisms"], "mechanisms")[mechanism], "assignment")
            row, score = replay_row(field, role, mechanism, evaluation, label, np.asarray(details["assignment"]), str(details["assignment_sha256"]), base)
            row["fit_within_slot_conflict_weight"] = int(details["fit_within_slot_conflict_weight"])
            if mechanism == "fit_exact_conflict":
                row["certified_minimum_fit_conflict_weight"] = int(
                    details["certified_minimum_fit_conflict_weight"]
                )
                row["fit_objective_optimality_gap"] = int(
                    details["fit_objective_optimality_gap"]
                )
            if mechanism in OLD_MECHANISMS:
                expected = next(_mapping(item, "parent row") for item in parent["rows"]  # type: ignore[index]
                                if item["field"] == field and item["mechanism"] == mechanism)
                if row != expected:
                    raise ValueError("EPA exact-conflict predecessor row no longer reproduces")
            rows.append(row)
            score_lookup[field, mechanism] = score
    row_lookup = {(str(row["field"]), str(row["mechanism"])): row for row in rows}
    comparisons = {
        field: _comparison(field, labels[field][0], labels[field][1],
                           {name: row_lookup[field, name] for name in MECHANISMS},
                           {name: score_lookup[field, name] for name in MECHANISMS}, parent, config)
        for field in FIELD_IDS
    }
    decision = _mapping(config["decision"], "decision")
    fields_beating = sum(value["exact_beats_both_controls"] is True for value in comparisons.values())
    gap_pass = all(float(value["exact_fraction_of_unique_gap_recovered"]) >= float(decision["minimum_fraction_of_unique_gap_recovered"]) for value in comparisons.values())
    exact_objective = _exact_objective_certified(row_lookup)
    matched = all(
        len({
            (int(row_lookup[field, name]["slots"]),
             tuple(sorted(row_lookup[field, name]["slot_loads"])))
            for name in ("fit_exact_conflict", "fit_task_conflict") + CONTROLS
        }) == 1
        for field in FIELD_IDS
    )
    unique_exact = all(math.isclose(float(row_lookup[field, "unique_ceiling"]["onset_average_precision"]), 1.0, abs_tol=1e-12) and int(row_lookup[field, "unique_ceiling"]["access_underfilled_event_steps"]) == 0 for field in FIELD_IDS)
    zero_switches = all(int(row["role_switches"]) == 0 for row in rows)
    common_work = all(
        len({
            (int(row_lookup[field, name]["all_node_sensing_ops"]),
             int(row_lookup[field, name]["all_node_priority_compute_ops"]),
             int(row_lookup[field, name]["decision_hours"]),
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
    passes = fields_beating >= int(decision["minimum_fields_beating_both_controls"]) and gap_pass and exact_objective and matched and unique_exact and reproduced_old_rows and zero_switches and common_work
    return {
        "schema": "autorole.epa_aqs_pm25_exact_conflict_slots_result", "schema_version": 1,
        "id": config["id"],
        "decision": "EPA_AQS_EXACT_CONFLICT_SLOTS_PASS__CREATE_FRESH_BOUNDARY" if passes else "EPA_AQS_EXACT_CONFLICT_SLOTS_REJECT__TEST_OBSERVABLE_EPHEMERAL_ACCESS",
        "selected_mechanism": "fit_exact_conflict" if passes else None,
        "assignments": assignment_output, "rows": rows, "comparisons": comparisons,
        "checks": {
            "rows": len(rows), "expected_rows": 20,
            "fields_beating_both_controls": fields_beating, "required_fields_beating_both_controls": int(decision["minimum_fields_beating_both_controls"]),
            "all_fields_recover_minimum_unique_gap": gap_pass, "exact_fit_objective_all_fields": exact_objective,
            "matched_candidate_control_slot_counts_and_loads": matched, "unique_ceiling_exact": unique_exact,
            "all_predecessor_rows_and_fits_reproduced": reproduced_old_rows,
            "all_role_switch_counts_zero": zero_switches, "same_sensing_compute_valid_hours_payload_and_close_rule": common_work,
            "held_2024_values_opened": False,
        },
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_exact_conflict_slots_experiment(*, config_path: str | Path = DEFAULT_CONFIG, data_root: str | Path = DEFAULT_DATA_ROOT) -> dict[str, object]:
    config = load_exact_conflict_slots_config(config_path)
    parent = load_parent_result(config)
    traces = load_development_fields(load_boundary(DEVELOPMENT_BOUNDARY), root=data_root, years=(2021, 2022, 2023))
    result = evaluate_exact_conflict_slots(traces, config, parent)
    result["config_sha256"] = sha256_path(config_path)
    result["base_config_sha256"] = sha256_path(BASE_CONFIG)
    result["parent_artifact_sha256"] = sha256_path(PARENT_RESULT)
    result["development_boundary_sha256"] = sha256_path(DEVELOPMENT_BOUNDARY)
    return result


__all__ = [
    "BASE_CONFIG", "DEFAULT_CONFIG", "MECHANISMS", "PARENT_RESULT",
    "evaluate_exact_conflict_slots", "fit_assignments", "load_exact_conflict_slots_config",
    "load_parent_result", "run_exact_conflict_slots_experiment",
]
