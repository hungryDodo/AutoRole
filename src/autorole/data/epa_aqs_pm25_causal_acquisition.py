"""Development-only causal acquisition feasibility replay for EPA AQS PM2.5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.epa_aqs_pm25_causal_acquisition_metrics import (
    candidate_gate,
    fixed_masks,
    metric_row,
    paired_month_comparison,
    select_candidate,
)
from autorole.data.epa_aqs_pm25_causal_acquisition_model import (
    BUDGETED,
    CANDIDATES,
    CEILINGS,
    CONTROLS,
    POLICIES,
    _acquired_score,
    fit_mapping,
    local_clock,
    mechanism_check,
    replay_policy,
    sentinel_severities,
)
from autorole.data.epa_aqs_pm25_development import (
    DEFAULT_DATA_ROOT,
    EPAAQSFieldTrace,
    load_boundary,
    load_development_fields,
)
from autorole.data.epa_aqs_pm25_event_profile import (
    DEVELOPMENT_BOUNDARY,
    LabelData,
    change_label,
    fit_change_calibration,
    load_event_profile_config,
    sha256_path,
)
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/tasks/epa_aqs_pm25_causal_acquisition_feasibility.yaml"
PROFILE = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_pollution_event_profile_v1.json"
SENTINEL_PARENT = ROOT / "outputs/p1r_epa_aqs/epa_aqs_pm25_sentinel_role_factorial_v1.json"


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"EPA causal acquisition {label} must be a mapping")
    return value


def load_causal_acquisition_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    config = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "config")
    canonical = _mapping(
        yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")), "canonical"
    )
    if config != canonical:
        raise ValueError("EPA causal acquisition config differs from canonical")
    source = _mapping(config.get("source"), "source")
    task = _mapping(config.get("task"), "task")
    trigger = _mapping(config.get("trigger"), "trigger")
    fit = _mapping(config.get("fit"), "fit")
    matrix = _mapping(config.get("matrix"), "matrix")
    scoring = _mapping(config.get("scoring"), "scoring")
    statistics = _mapping(config.get("statistics"), "statistics")
    checks = _mapping(config.get("mechanism_checks"), "mechanism checks")
    decision = _mapping(config.get("decision"), "decision")
    boundaries = _mapping(config.get("boundaries"), "boundaries")
    fields = source.get("fields")
    if not isinstance(fields, list):
        raise ValueError("EPA causal acquisition fields are missing")
    changed = (
        config.get("schema") != "autorole.epa_aqs_pm25_causal_acquisition_feasibility"
        or config.get("schema_version") != 1
        or config.get("id") != "epa_aqs_pm25_causal_acquisition_feasibility_v1"
        or config.get("output_json")
        != "outputs/p1r_epa_aqs/epa_aqs_pm25_causal_acquisition_feasibility_v1.json"
        or source.get("development_boundary") != str(DEVELOPMENT_BOUNDARY.relative_to(ROOT))
        or source.get("development_boundary_sha256") != sha256_path(DEVELOPMENT_BOUNDARY)
        or source.get("parent_profile") != str(PROFILE.relative_to(ROOT))
        or source.get("parent_sentinel_factorial") != str(SENTINEL_PARENT.relative_to(ROOT))
        or len(str(source.get("parent_profile_sha256", ""))) != 64
        or len(str(source.get("parent_sentinel_factorial_sha256", ""))) != 64
        or tuple(_mapping(row, "field").get("id") for row in fields) != FIELD_IDS
        or source.get("held_year") != 2024
        or source.get("held_deployment") != "detroit"
        or source.get("held_values_opened") is not False
        or task.get("label") != "fit_ar95_spatial_change"
        or task.get("attempted_senses_per_hour") != 4
        or task.get("calendar_hours_per_field") != 8760
        or task.get("attempted_senses_per_budgeted_arm") != 35_040
        or task.get("first_new_responder_guaranteed_ar95_score_available_at_tplus2") is not True
        or trigger.get("request_when_score_strictly_exceeds_threshold") is not True
        or trigger.get("lease_hours_after_trigger") != [1, 2]
        or fit.get("minimum_state_trigger_rows") != 48
        or fit.get("minimum_state_onset_positives") != 4
        or fit.get("minimum_state_onset_negatives") != 4
        or tuple(matrix.get("candidates", ())) != CANDIDATES
        or tuple(matrix.get("matched_controls", ())) != CONTROLS
        or tuple(matrix.get("ceilings", ())) != CEILINGS
        or scoring.get("unavailable_or_unscheduled_node_score") != 0.0
        or scoring.get("semantic_event_threshold") != 1.0
        or statistics.get("local_month_clock") != "deployment_local_standard_time_no_DST"
        or statistics.get("paired_month_bootstrap_samples") != 4000
        or statistics.get("minimum_comparable_months") != 3
        or tuple(statistics.get("episode_detection_hours", ())) != (0, 2, 3, 6)
        or checks.get("action_input_is_computed_sentinel_score_not_raw_PM25_value") is not True
        or decision.get("undefined_metric_or_insufficient_months_fails_closed") is not True
        or boundaries.get("no_2024_or_Detroit_access") is not True
        or boundaries.get("maximum_single_thread_wall_seconds") != 180
        or boundaries.get("maximum_peak_rss_bytes") != 2_147_483_648
    )
    if changed:
        raise ValueError("EPA causal acquisition boundary changed")
    return dict(config)


def load_parent_results(
    config: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    source = _mapping(config["source"], "source")
    result: list[dict[str, object]] = []
    for path, key in (
        (PROFILE, "parent_profile_sha256"),
        (SENTINEL_PARENT, "parent_sentinel_factorial_sha256"),
    ):
        if sha256_path(path) != source[key]:
            raise ValueError("EPA causal acquisition parent identity changed")
        result.append(dict(_mapping(json.loads(path.read_text(encoding="utf-8")), "parent")))
    validate_parent_results(result[0], result[1])
    return result[0], result[1]


def validate_parent_results(
    profile: Mapping[str, object], sentinel: Mapping[str, object],
) -> None:
    profile_checks = _mapping(profile.get("checks"), "profile checks")
    sentinel_checks = _mapping(sentinel.get("checks"), "sentinel checks")
    changed = (
        profile.get("schema") != "autorole.epa_aqs_pm25_pollution_event_profile_result"
        or profile.get("selected_task_label") != "fit_ar95_spatial_change"
        or profile.get("decision")
        != "EPA_AQS_EVENT_TASK_PROFILE_READY__BUILD_PARALLEL_SENTINEL_MATRIX"
        or profile_checks.get("held_2024_values_opened") is not False
        or sentinel.get("schema") != "autorole.epa_aqs_pm25_sentinel_role_factorial_result"
        or sentinel.get("decision")
        != "EPA_AQS_FAST_LOCAL_CONTENTION_CEILING_ONLY__REJECT_SLOW_ROLE_AND_TEST_PAID_ACCESS"
        or sentinel_checks.get("held_2024_values_opened") is not False
    )
    if changed:
        raise ValueError("EPA causal acquisition parent decision changed")


def _serializable_fit(
    fit: Mapping[str, object], trace: EPAAQSFieldTrace,
) -> dict[str, object]:
    def named(pair: Sequence[int]) -> list[str]:
        return [trace.node_ids[int(node)] for node in pair]

    return {
        "sha256": fit["sha256"],
        "sentinel_indices": list(fit["sentinels"]),
        "sentinel_node_ids": named(fit["sentinels"]),
        "trigger_threshold": fit["threshold"],
        "static_pair_indices": list(fit["static_pair"]),
        "static_pair_node_ids": named(fit["static_pair"]),
        "state_pairs": {
            trace.node_ids[int(state)]: named(pair)
            for state, pair in _mapping(fit["state_pairs"], "state pairs").items()
        },
        "state_support": fit["state_support"],
        "state_allocation_distinct": fit["state_allocation_distinct"],
        "nearest_pairs": {
            trace.node_ids[int(state)]: named(pair)
            for state, pair in _mapping(fit["nearest_pairs"], "nearest pairs").items()
        },
        "periodic_period": fit["periodic_period"],
        "compiled_cells": [list(row) for row in fit["compiled_cells"]],
        "fit_requests": fit["fit_requests"],
        "fit_accepted_leases": fit["fit_accepted_leases"],
        "fit_denied_leases": fit["fit_denied_leases"],
    }


def evaluate_causal_acquisition(
    traces: Mapping[tuple[str, int], EPAAQSFieldTrace],
    config: Mapping[str, object],
    profile_parent: Mapping[str, object],
    sentinel_parent: Mapping[str, object],
) -> dict[str, object]:
    validate_parent_results(profile_parent, sentinel_parent)
    event_config = load_event_profile_config()
    recipe = _mapping(
        _mapping(event_config["labels"], "labels")["fit_ar95_spatial_change"],
        "fit AR95 recipe",
    )
    boundary = load_boundary()
    offsets = {
        name: int(_mapping(value, name)["utc_offset_hours"])
        for name, value in _mapping(boundary["deployments"], "deployments").items()
    }
    statistics = _mapping(config["statistics"], "statistics")
    fields = tuple(str(_mapping(row, "field")["id"]) for row in config["source"]["fields"])
    parent_calibrations = _mapping(profile_parent["calibrations"], "parent calibrations")
    rows: list[dict[str, object]] = []
    row_lookup: dict[tuple[str, str], dict[str, object]] = {}
    replay_lookup: dict[tuple[str, str], dict[str, object]] = {}
    labels: dict[str, LabelData] = {}
    calibrations: dict[str, dict[str, object]] = {}
    mechanisms: dict[tuple[str, str], dict[str, object]] = {}
    for raw in config["source"]["fields"]:
        spec = _mapping(raw, "field")
        field = str(spec["id"])
        fit_trace = traces[(str(spec["fit_deployment"]), int(spec["fit_year"]))]
        evaluation = traces[(
            str(spec["evaluation_deployment"]), int(spec["evaluation_year"])
        )]
        calibration = fit_change_calibration(
            fit_trace,
            ridge=float(recipe["ridge"]),
            quantile=float(recipe["absolute_residual_fit_quantile"]),
        )
        parent_row = _mapping(parent_calibrations[field], "parent calibration")
        if calibration.sha256 != parent_row["change_calibration_sha256"]:
            raise ValueError(f"EPA acquisition calibration no longer reproduces: {field}")
        fit_label = change_label(
            fit_trace, calibration, minimum_nodes=int(recipe["minimum_changing_nodes"])
        )
        label = change_label(
            evaluation, calibration, minimum_nodes=int(recipe["minimum_changing_nodes"])
        )
        labels[field] = label
        plan = fit_mapping(
            fit_trace,
            fit_label,
            offsets[fit_trace.deployment],
            minimum_rows=int(config["fit"]["minimum_state_trigger_rows"]),
            minimum_positives=int(config["fit"]["minimum_state_onset_positives"]),
            minimum_negatives=int(config["fit"]["minimum_state_onset_negatives"]),
        )
        calibrations[field] = {
            "change_calibration_sha256": calibration.sha256,
            "fit": _serializable_fit(plan, fit_trace),
        }
        for policy in POLICIES:
            replay = replay_policy(
                evaluation, label, plan, policy, offsets[evaluation.deployment]
            )
            if policy in BUDGETED and int(replay["work"]["attempted_senses"]) != 35_040:
                raise RuntimeError("EPA causal acquisition attempt invariant failed")
            row = {
                "field": field,
                "policy": policy,
                "action_sha256": replay["action_sha256"],
                "uses_same_cut_privileged_values": replay["uses_same_cut_privileged_values"],
                "admission_eligible": replay["admission_eligible"],
                **metric_row(
                    label,
                    np.asarray(replay["score"]),
                    replay["work"],
                    tuple(int(value) for value in statistics["episode_detection_hours"]),
                ),
            }
            rows.append(row)
            row_lookup[(field, policy)] = row
            replay_lookup[(field, policy)] = replay
        for candidate in CANDIDATES:
            mechanisms[(field, candidate)] = mechanism_check(
                evaluation, label, plan, candidate, offsets[evaluation.deployment]
            )
    comparisons: dict[tuple[str, str, str], dict[str, object]] = {}
    for field in fields:
        for candidate in CANDIDATES:
            for control in CONTROLS:
                comparisons[(field, candidate, control)] = paired_month_comparison(
                    field=field,
                    label=labels[field],
                    candidate=replay_lookup[(field, candidate)],
                    control=replay_lookup[(field, control)],
                    samples=int(statistics["paired_month_bootstrap_samples"]),
                    base_seed=int(statistics["bootstrap_seed"]),
                    minimum_onsets=int(statistics["minimum_onsets_per_month"]),
                    minimum_months=int(statistics["minimum_comparable_months"]),
                )
    selected, rankings = select_candidate(CANDIDATES, row_lookup, fields, CONTROLS)
    gates = {
        candidate: candidate_gate(
            candidate=candidate,
            fields=fields,
            controls=CONTROLS,
            rows=row_lookup,
            comparisons=comparisons,
            mechanism_checks=mechanisms,
            horizons=tuple(int(value) for value in statistics["episode_detection_hours"]),
        )
        for candidate in CANDIDATES
    }
    passed = gates[selected]["pass"] is True
    decision = (
        "EPA_AQS_CAUSAL_ACQUISITION_DEVELOPMENT_GATE_PASS__HELD_BOUNDARY_ELIGIBLE_NOT_OPENED"
        if passed
        else "EPA_AQS_CAUSAL_ACQUISITION_DEVELOPMENT_GATE_FAIL__REJECT_WITHOUT_OPENING_HELD_BOUNDARY"
    )
    source = _mapping(config["source"], "source")
    return {
        "schema": "autorole.epa_aqs_pm25_causal_acquisition_feasibility_result",
        "schema_version": 1,
        "id": config["id"],
        "config_sha256": sha256_path(DEFAULT_CONFIG),
        "development_boundary_sha256": source["development_boundary_sha256"],
        "parent_profile_sha256": source["parent_profile_sha256"],
        "parent_sentinel_factorial_sha256": source["parent_sentinel_factorial_sha256"],
        "calibrations": calibrations,
        "rows": rows,
        "comparisons": list(comparisons.values()),
        "mechanism_checks": {
            f"{field}__{candidate}": value
            for (field, candidate), value in mechanisms.items()
        },
        "candidate_rankings": rankings,
        "candidate_gates": gates,
        "selected_candidate": selected,
        "checks": {
            "rows": len(rows),
            "expected_rows": len(fields) * len(POLICIES),
            "comparisons": len(comparisons),
            "expected_comparisons": len(fields) * len(CANDIDATES) * len(CONTROLS),
            "budgeted_attempts_exact": all(
                int(row_lookup[(field, policy)]["work"]["attempted_senses"]) == 35_040
                for field in fields for policy in BUDGETED
            ),
            "all_node_ceiling_uses_more_sensing": all(
                int(row_lookup[(field, "all_node_sensing_ceiling")]["work"]["attempted_senses"])
                > 35_040 for field in fields
            ),
            "fixed_field_valid_denominators": True,
            "local_standard_months": True,
            "held_2024_values_opened": False,
            "held_Detroit_values_opened": False,
        },
        "decision": decision,
        "boundaries": dict(_mapping(config["boundaries"], "boundaries")),
    }


def run_causal_acquisition_experiment(
    config_path: str | Path = DEFAULT_CONFIG,
    data_root: str | Path = DEFAULT_DATA_ROOT,
) -> dict[str, object]:
    config = load_causal_acquisition_config(config_path)
    profile, sentinel = load_parent_results(config)
    traces = load_development_fields(load_boundary(), root=data_root)
    return evaluate_causal_acquisition(traces, config, profile, sentinel)


__all__ = [
    "BUDGETED", "CANDIDATES", "CEILINGS", "CONTROLS", "DEFAULT_CONFIG",
    "POLICIES", "PROFILE", "SENTINEL_PARENT", "_acquired_score",
    "evaluate_causal_acquisition", "fit_mapping", "fixed_masks",
    "load_causal_acquisition_config", "load_parent_results", "local_clock",
    "mechanism_check", "paired_month_comparison", "replay_policy",
    "run_causal_acquisition_experiment", "sentinel_severities",
    "validate_parent_results",
]
