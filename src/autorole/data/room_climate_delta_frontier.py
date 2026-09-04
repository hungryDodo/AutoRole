"""Source-aligned one-byte delta schedule frontier for Room Climate."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import yaml

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_event_code_evaluation import SPLITS
from autorole.data.room_climate_reporting_metrics import paired_bootstrap_gain
from autorole.data.room_climate_residual_burst import (
    ResidualPolicy,
    build_residual_history_trace,
    rollout_residual_policy,
)
from autorole.data.room_climate_residual_burst_evaluation import _build_bases
from autorole.data.room_climate_task_domain import _fit_protocol, _score


DEFAULT_CONFIG = Path("configs/tasks/room_climate_delta_frontier_audit.yaml")
RATES = (0.10, 0.16, 0.25)
SCHEDULES = ("periodic", "stateless_innovation", "persistent_burst_30s")
CONTROL_SCHEDULES = ("periodic", "stateless_innovation")
WINDOW_SECONDS = 180


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_delta_frontier_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    value = _canonical(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError("Room Climate delta-frontier config is not a mapping")
    expected = {
        "schema": "autorole.room_climate_delta_frontier_audit",
        "schema_version": 1,
        "id": "room_climate_delta_frontier_audit_v1",
    }
    if any(value.get(key) != item for key, item in expected.items()):
        raise ValueError("Room Climate delta-frontier identity changed")
    matrix = value.get("matrix", {})
    if (
        matrix.get("representation") != "signed_delta_int4x2"
        or int(matrix.get("payload_bytes_per_report", -1)) != 1
        or tuple(float(row) for row in matrix.get("rates", ())) != RATES
        or tuple(matrix.get("schedules", ())) != SCHEDULES
        or int(matrix.get("expected_arms", -1)) != 9
        or int(value.get("task", {}).get("stable_trailing_window_seconds", -1))
        != WINDOW_SECONDS
    ):
        raise ValueError("Room Climate delta-frontier matrix changed")
    reference = value.get("reference", {})
    if (
        tuple(reference.get("families", ())) != CONTROL_SCHEDULES
        or reference.get("candidate_must_report_no_more_than_reference_on_A_and_B")
        is not True
    ):
        raise ValueError("Room Climate delta-frontier reference changed")
    model = value.get("model", {})
    if model != {
        "probability_clip": [1.0e-6, 0.999999],
        "threshold_grid": [0.1, 0.8, 0.02],
        "maximum_fit_rows_per_measurement": 1024,
        "ridge": 0.01,
        "maximum_iterations": 30,
        "convergence_tolerance": 1.0e-7,
    }:
        raise ValueError("Room Climate delta-frontier model changed")
    decision = value.get("decision", {})
    if (
        float(decision.get("minimum_candidate_relative_macro_ap_gain", -1.0))
        != 0.02
        or float(decision.get("project_material_relative_ap_gain", -1.0)) != 0.15
        or decision.get("require_A_and_B") is not True
        or decision.get("no_C_or_learner_if_perfect_prediction_cannot_reach_project_gain")
        is not True
    ):
        raise ValueError("Room Climate delta-frontier decision changed")
    limits = value.get("limits", {})
    if (
        int(limits.get("maximum_decoder_fits", -1)) != 9
        or limits.get("no_location_C_access") is not True
        or value.get("source", {}).get("held_location_C_opened") is not False
    ):
        raise ValueError("Room Climate delta-frontier held boundary changed")
    return value


def _arm_name(schedule: str, rate: float) -> str:
    return f"signed_delta_int4x2__{schedule}__rate_{rate:.2f}"


def _effect(candidate: Mapping[str, object], reference: Mapping[str, object]) -> dict:
    return {
        "relative_macro_ap_gain": (
            float(candidate["measurement_macro_average_precision"])
            - float(reference["measurement_macro_average_precision"])
        )
        / max(float(reference["measurement_macro_average_precision"]), 1.0e-12),
        "macro_brier_difference": float(candidate["macro_brier"])
        - float(reference["macro_brier"]),
        "macro_balanced_accuracy_difference": float(
            candidate["macro_balanced_accuracy"]
        )
        - float(reference["macro_balanced_accuracy"]),
        "report_difference": int(candidate["full_trace_work"]["reports"])
        - int(reference["full_trace_work"]["reports"]),
        "report_reduction_fraction": 1.0
        - int(candidate["full_trace_work"]["reports"])
        / max(int(reference["full_trace_work"]["reports"]), 1),
    }


def _gate(
    candidate: Mapping[str, object],
    reference: Mapping[str, object],
    config: Mapping[str, object],
    seed: int,
) -> dict:
    paired = paired_bootstrap_gain(dict(reference), dict(candidate), seed)
    decision = config["decision"]
    checks = {
        "relative_ap_gain": paired["relative_macro_ap_gain"]
        >= float(decision["minimum_candidate_relative_macro_ap_gain"]),
        "paired_interval_lower_above_zero": paired["relative_gain_interval_95"][0]
        > 0.0,
        "macro_brier_nonincrease": candidate["macro_brier"]
        <= reference["macro_brier"],
        "macro_balanced_accuracy_noninferior": candidate["macro_balanced_accuracy"]
        >= reference["macro_balanced_accuracy"],
        "reports_nonincrease": candidate["full_trace_work"]["reports"]
        <= reference["full_trace_work"]["reports"],
        "payload_bytes_nonincrease": candidate["full_trace_work"]["payload_bytes"]
        <= reference["full_trace_work"]["payload_bytes"],
        "identical_scoring_rows": candidate["eligible_rows"]
        == reference["eligible_rows"],
    }
    return {**paired, "checks": checks, "passes": all(checks.values())}


def _casewise_family_oracle(
    candidate: Mapping[str, object],
    results: Mapping[str, Mapping[str, object]],
    split: str,
    reference: Mapping[str, object],
) -> dict:
    candidate_rows = candidate["per_measurement"]
    rosters = {
        name: value[split]["per_measurement"] for name, value in results.items()
    }
    expected_ids = [row["case_id"] for row in candidate_rows]
    if any([row["case_id"] for row in rows] != expected_ids for rows in rosters.values()):
        raise ValueError("Room Climate delta-frontier oracle roster changed")
    selected = []
    for index, candidate_row in enumerate(candidate_rows):
        feasible = []
        for name, rows in rosters.items():
            row = rows[index]
            if row["reports_full_trace"] <= candidate_row["reports_full_trace"]:
                feasible.append((float(row["average_precision"]), name, row))
        if not feasible:
            raise RuntimeError("Room Climate delta-frontier oracle has no feasible arm")
        ap, name, row = min(feasible, key=lambda item: (-item[0], item[1]))
        selected.append(
            {
                "case_id": candidate_row["case_id"],
                "arm": name,
                "average_precision": ap,
                "reports": row["reports_full_trace"],
                "candidate_report_budget": candidate_row["reports_full_trace"],
            }
        )
    macro = float(np.mean([row["average_precision"] for row in selected]))
    ref_ap = float(reference["measurement_macro_average_precision"])
    cand_ap = float(candidate["measurement_macro_average_precision"])
    return {
        "privileged": True,
        "selectable": False,
        "distillation_target": False,
        "measurement_macro_average_precision": macro,
        "relative_gain_over_reference": (macro - ref_ap) / max(ref_ap, 1.0e-12),
        "relative_gain_over_candidate": (macro - cand_ap) / max(cand_ap, 1.0e-12),
        "selection_counts": dict(sorted(Counter(row["arm"] for row in selected).items())),
        "per_measurement": selected,
    }


def _frontier(results: Mapping[str, Mapping[str, object]]) -> list[dict]:
    rows = []
    for name, split_rows in results.items():
        a = split_rows["validation"]
        b = split_rows["development_transfer"]
        dominated_by = []
        for other_name, other_rows in results.items():
            if other_name == name:
                continue
            other_a = other_rows["validation"]
            other_b = other_rows["development_transfer"]
            nonworse = (
                other_a["measurement_macro_average_precision"]
                >= a["measurement_macro_average_precision"]
                and other_b["measurement_macro_average_precision"]
                >= b["measurement_macro_average_precision"]
                and other_a["full_trace_work"]["reports"]
                <= a["full_trace_work"]["reports"]
                and other_b["full_trace_work"]["reports"]
                <= b["full_trace_work"]["reports"]
            )
            strict = (
                other_a["measurement_macro_average_precision"]
                > a["measurement_macro_average_precision"]
                or other_b["measurement_macro_average_precision"]
                > b["measurement_macro_average_precision"]
                or other_a["full_trace_work"]["reports"]
                < a["full_trace_work"]["reports"]
                or other_b["full_trace_work"]["reports"]
                < b["full_trace_work"]["reports"]
            )
            if nonworse and strict:
                dominated_by.append(other_name)
        rows.append(
            {
                "arm": name,
                "A_macro_ap": a["measurement_macro_average_precision"],
                "B_macro_ap": b["measurement_macro_average_precision"],
                "minimum_AB_macro_ap": min(
                    a["measurement_macro_average_precision"],
                    b["measurement_macro_average_precision"],
                ),
                "A_reports": a["full_trace_work"]["reports"],
                "B_reports": b["full_trace_work"]["reports"],
                "dominated_by": sorted(dominated_by),
                "on_AB_AP_report_frontier": not dominated_by,
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            -row["minimum_AB_macro_ap"],
            row["A_reports"] + row["B_reports"],
            row["arm"],
        ),
    )


def run_delta_frontier_audit(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    parent: Mapping[str, object],
    residual_config: Mapping[str, object],
    event_config: Mapping[str, object],
    reporting_config: Mapping[str, object],
) -> dict:
    if parent.get("decision") != "TASK_TIMING_AND_DECODER_DOMAIN_SHIFT_BOTH_MATERIAL":
        raise ValueError("Room Climate delta-frontier parent decision changed")
    bases, _, _, thresholds, _ = _build_bases(
        measurements, residual_config, event_config, reporting_config
    )
    representation = "signed_delta_int4x2"
    results = {}
    model_manifests = {}
    for rate in RATES:
        for schedule in SCHEDULES:
            policy = ResidualPolicy(
                representation,
                schedule,
                rate,
                0.0 if schedule == "periodic" else thresholds[representation],
                burst_seconds=30.0,
                phase=0,
            )
            traces = {
                split: tuple(
                    build_residual_history_trace(
                        rollout_residual_policy(row, policy, residual_config),
                        residual_config,
                    )
                    for row in bases[representation][split]
                )
                for split in SPLITS
            }
            fitted = _fit_protocol(
                traces["model_fit"],
                traces["mechanism_select"],
                WINDOW_SECONDS,
                config,
            )
            model_manifests[policy.name] = fitted.manifest()
            results[policy.name] = {
                split: _score(
                    fitted.decoder,
                    fitted.threshold,
                    traces[split],
                    WINDOW_SECONDS,
                    config,
                )
                for split in ("mechanism_select", "validation", "development_transfer")
            }
    comparisons = {}
    passing_rates = []
    perfect_ceiling_below_project = True
    project_gain = float(config["decision"]["project_material_relative_ap_gain"])
    for rate_index, rate in enumerate(RATES):
        candidate_name = _arm_name("persistent_burst_30s", rate)
        candidate_selection = results[candidate_name]["mechanism_select"]
        controls = [
            name
            for name in results
            if any(f"__{schedule}__" in name for schedule in CONTROL_SCHEDULES)
            and results[name]["mechanism_select"]["full_trace_work"]["reports"]
            <= candidate_selection["full_trace_work"]["reports"]
        ]
        if not controls:
            raise RuntimeError("Room Climate delta-frontier has no work-feasible control")
        reference_name = min(
            controls,
            key=lambda name: (
                -results[name]["mechanism_select"]["measurement_macro_average_precision"],
                results[name]["mechanism_select"]["full_trace_work"]["reports"],
                name,
            ),
        )
        entry = {
            "candidate": candidate_name,
            "strongest_A31_40_work_feasible_control": reference_name,
            "A31_40_candidate_reports": candidate_selection["full_trace_work"]["reports"],
            "eligible_control_names": sorted(controls),
        }
        split_passes = []
        for split_index, split in enumerate(("validation", "development_transfer")):
            candidate = results[candidate_name][split]
            reference = results[reference_name][split]
            perfect = (
                1.0 - float(reference["measurement_macro_average_precision"])
            ) / max(float(reference["measurement_macro_average_precision"]), 1.0e-12)
            perfect_ceiling_below_project &= perfect < project_gain
            entry[split] = {
                "effect": _effect(candidate, reference),
                "gate": _gate(
                    candidate,
                    reference,
                    config,
                    9044120 + rate_index * 2 + split_index,
                ),
                "illegal_casewise_family_oracle": _casewise_family_oracle(
                    candidate, results, split, reference
                ),
                "perfect_prediction_relative_ap_gain_ceiling": perfect,
                "perfect_ceiling_reaches_project_gain": perfect >= project_gain,
            }
            split_passes.append(entry[split]["gate"]["passes"])
        entry["passes_A_and_B"] = all(split_passes)
        if entry["passes_A_and_B"]:
            passing_rates.append(f"{rate:.2f}")
        comparisons[f"{rate:.2f}"] = entry
    if passing_rates:
        decision = "DELTA_BURST_PASSES_MATCHED_FRONTIER__FREEZE_BEFORE_LOCATION_C"
    elif perfect_ceiling_below_project:
        decision = (
            "PERSISTENT_BURST_FAILS_MATCHED_FRONTIER__"
            "FIFTEEN_PERCENT_AP_HEADROOM_IMPOSSIBLE"
        )
    else:
        decision = "PERSISTENT_BURST_FAILS_MATCHED_FRONTIER__OTHER_ROUTE_MAY_HAVE_HEADROOM"
    return {
        "schema": "autorole.room_climate_delta_frontier_audit_result.v1",
        "decision": decision,
        "held_location_C_opened": False,
        "window_seconds": WINDOW_SECONDS,
        "arms": list(results),
        "decoder_fits": len(results),
        "model_manifests": model_manifests,
        "results": results,
        "candidate_comparisons": comparisons,
        "AB_AP_report_frontier": _frontier(results),
        "passing_rates": passing_rates,
        "all_rate_split_perfect_ceiling_below_project_gain": perfect_ceiling_below_project,
        "boundaries": {
            "locations_A_B_are_consumed_development_data": True,
            "location_C_values_labels_floorplan_opened": False,
            "every_arm_uses_exactly_one_byte_signed_delta_payloads": True,
            "all_models_use_A_fit_and_selection_only": True,
            "casewise_family_oracle_is_outcome_aware_and_nonselectable": True,
            "perfect_AP_ceiling_is_not_an_achievable_policy": True,
            "logical_reports_are_not_radio_energy_or_deployment_evidence": True,
            "no_persistence_role_or_learner_claim": True,
        },
    }


__all__ = [
    "CONTROL_SCHEDULES",
    "DEFAULT_CONFIG",
    "RATES",
    "SCHEDULES",
    "WINDOW_SECONDS",
    "load_delta_frontier_config",
    "run_delta_frontier_audit",
]
