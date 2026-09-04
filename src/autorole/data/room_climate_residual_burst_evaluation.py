"""Bounded representation-by-schedule Room Climate residual factorial."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_causal_decoder import fit_history_decoder
from autorole.data.room_climate_event_code import (
    build_event_code_basis,
    fit_transition_hazard,
)
from autorole.data.room_climate_event_code_evaluation import SPLITS
from autorole.data.room_climate_reporting import fit_reporting_dynamics
from autorole.data.room_climate_reporting_evaluation import split_measurements
from autorole.data.room_climate_reporting_metrics import (
    paired_bootstrap_gain,
    score_arm,
    select_decision_threshold,
)
from autorole.data.room_climate_reporting_models import RidgeLogistic
from autorole.data.room_climate_residual_burst import (
    REPRESENTATIONS,
    SCHEDULES,
    ResidualBasis,
    ResidualPolicy,
    SignedInt4Codebook,
    build_residual_basis,
    build_residual_history_trace,
    fit_codebook,
    fit_trigger_threshold,
    rollout_residual_policy,
)
from autorole.data.room_climate_timing_content import EventFeatureTrace, SparseReportTrace
from autorole.data.room_climate_timing_content_evaluation import _fit_local_evidence


SCORED_SPLITS = ("mechanism_select", "validation", "development_transfer")


@dataclass(frozen=True)
class FittedResidualArm:
    policy: ResidualPolicy
    transition_weight: float
    decoder: RidgeLogistic
    decision_threshold: float
    traces: Mapping[str, tuple[EventFeatureTrace, ...]]
    sparse: Mapping[str, tuple[SparseReportTrace, ...]]
    selection_score: Mapping[str, object]
    decoder_candidates: tuple[dict, ...]

    @property
    def name(self) -> str:
        return self.policy.name

    def manifest(self) -> dict:
        return {
            "name": self.name,
            "policy": self.policy.manifest(),
            "selected_decoder_transition_weight": self.transition_weight,
            "decoder": self.decoder.manifest(),
            "decision_threshold": self.decision_threshold,
            "selection_score": dict(self.selection_score),
            "decoder_candidates": list(self.decoder_candidates),
        }


def _incorrect_ages(
    trace: EventFeatureTrace, probabilities: np.ndarray, threshold: float
) -> np.ndarray:
    decisions = probabilities >= threshold
    labels = trace.labels.astype(bool)
    result = np.zeros(len(labels), dtype=np.float64)
    start: int | None = None
    for row, wrong in enumerate(decisions != labels):
        if wrong:
            if start is None:
                start = int(trace.absolute_time_ms[row])
            result[row] = max(
                0.0, (int(trace.absolute_time_ms[row]) - start) / 1000.0
            )
        else:
            start = None
    return result


def _score(
    name: str,
    traces: Sequence[EventFeatureTrace],
    decoder: RidgeLogistic,
    threshold: float,
    config: Mapping[str, object],
) -> dict:
    result = score_arm(name, traces, decoder, threshold, config)
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    per_measurement = []
    ages = []
    for row, trace in zip(result["per_measurement"], traces, strict=True):
        local = _incorrect_ages(
            trace, decoder.predict(trace.sink_features, clip), threshold
        )
        ages.append(local)
        per_measurement.append(
            {
                **row,
                "mean_incorrect_age_seconds": float(np.mean(local)),
                "p95_incorrect_age_seconds": float(np.quantile(local, 0.95)),
                "maximum_incorrect_age_seconds": float(np.max(local)),
            }
        )
    pooled = np.concatenate(ages)
    return {
        **result,
        "per_measurement": per_measurement,
        "mean_incorrect_age_seconds": float(
            np.mean([row["mean_incorrect_age_seconds"] for row in per_measurement])
        ),
        "p95_incorrect_age_seconds": float(np.quantile(pooled, 0.95)),
        "maximum_incorrect_age_seconds": float(np.max(pooled)),
    }


def _selection_key(score: Mapping[str, object], weight: float, best_ap: float) -> tuple:
    ap = float(score["measurement_macro_average_precision"])
    eligible = ap >= best_ap * 0.98
    return (
        eligible,
        float(score["transition_recall"]) if eligible else ap,
        -float(score["macro_transition_region_brier"]) if eligible else 0.0,
        -float(score["mean_incorrect_age_seconds"]) if eligible else 0.0,
        -weight,
    )


def _fit_arm(
    policy: ResidualPolicy,
    bases: Mapping[str, tuple[ResidualBasis, ...]],
    config: Mapping[str, object],
) -> FittedResidualArm:
    sparse = {
        split: tuple(rollout_residual_policy(row, policy, config) for row in bases[split])
        for split in SPLITS
    }
    traces = {
        split: tuple(build_residual_history_trace(row, config) for row in sparse[split])
        for split in SPLITS
    }
    candidates = []
    for weight in (float(value) for value in config["model"]["decoder_transition_row_weights"]):
        decoder = fit_history_decoder(
            traces["model_fit"], config, transition_weight=weight
        )
        threshold, balanced = select_decision_threshold(
            decoder, traces["mechanism_select"], config
        )
        score = _score(
            policy.name,
            traces["mechanism_select"],
            decoder,
            threshold,
            config,
        )
        candidates.append((weight, threshold, balanced, score, decoder))
    best_ap = max(float(row[3]["measurement_macro_average_precision"]) for row in candidates)
    weight, threshold, _, selection, _ = max(
        candidates,
        key=lambda row: _selection_key(row[3], row[0], best_ap),
    )
    final = fit_history_decoder(
        traces["model_fit"] + traces["mechanism_select"],
        config,
        transition_weight=weight,
    )
    rows = tuple(
        {
            "transition_weight": row[0],
            "decision_threshold": row[1],
            "selection_macro_balanced_accuracy": row[2],
            "measurement_macro_average_precision": row[3][
                "measurement_macro_average_precision"
            ],
            "transition_recall": row[3]["transition_recall"],
            "macro_transition_region_brier": row[3][
                "macro_transition_region_brier"
            ],
            "mean_incorrect_age_seconds": row[3]["mean_incorrect_age_seconds"],
            "reports": row[3]["requested_work"]["reports"],
            "decoder_converged": row[4].converged,
            "decoder_iterations": row[4].iterations,
        }
        for row in candidates
    )
    return FittedResidualArm(
        policy,
        weight,
        final,
        threshold,
        traces,
        sparse,
        selection,
        rows,
    )


def _build_bases(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    event_config: Mapping[str, object],
    reporting_config: Mapping[str, object],
) -> tuple[
    Mapping[str, Mapping[str, tuple[ResidualBasis, ...]]],
    Mapping[str, object],
    Mapping[str, SignedInt4Codebook],
    Mapping[str, float],
    object,
]:
    parts = split_measurements(measurements)
    dynamics = fit_reporting_dynamics(
        parts["model_fit"],
        minimum_variance=float(
            reporting_config["mechanisms"]["state_space"]["minimum_variance"]
        ),
    )
    local = _fit_local_evidence(parts["model_fit"], dynamics, event_config)
    hazard = fit_transition_hazard(parts["model_fit"], dynamics, event_config)
    legacy = {
        split: tuple(
            build_event_code_basis(item, dynamics, event_config, local, hazard)
            for item in parts[split]
        )
        for split in SPLITS
    }
    codebooks = {
        representation: fit_codebook(
            parts["model_fit"], dynamics, representation, config
        )
        for representation in REPRESENTATIONS[1:]
    }
    result: dict[str, dict[str, tuple[ResidualBasis, ...]]] = {}
    for representation in REPRESENTATIONS:
        result[representation] = {}
        for split in SPLITS:
            result[representation][split] = tuple(
                build_residual_basis(
                    item,
                    dynamics,
                    representation,
                    config,
                    codebook=codebooks.get(representation),
                    legacy=legacy[split][index]
                    if representation == "legacy_state_direction"
                    else None,
                )
                for index, item in enumerate(parts[split])
            )
    thresholds = {
        representation: fit_trigger_threshold(
            result[representation]["model_fit"], config
        )
        for representation in REPRESENTATIONS
    }
    return result, parts, codebooks, thresholds, dynamics


def _policy_roster(
    thresholds: Mapping[str, float], config: Mapping[str, object]
) -> tuple[ResidualPolicy, ...]:
    rows = []
    for representation in REPRESENTATIONS:
        for schedule in SCHEDULES:
            for rate in (float(value) for value in config["budget"]["report_rate_ceilings"]):
                rows.append(
                    ResidualPolicy(
                        representation,
                        schedule,
                        rate,
                        0.0 if schedule == "periodic" else thresholds[representation],
                        burst_seconds=float(config["schedules"]["persistent_burst_seconds"]),
                        phase=int(config["schedules"]["periodic_phase"]),
                    )
                )
    expected = int(config["limits"]["maximum_factorial_arms"])
    if len(rows) != expected or len({row.name for row in rows}) != expected:
        raise RuntimeError("Room Climate residual factorial arm count changed")
    return tuple(rows)


def _saturation_summary(
    bases: Sequence[ResidualBasis], sparse: Sequence[SparseReportTrace]
) -> dict:
    if len(bases) != len(sparse):
        raise ValueError("Room Climate residual saturation roster changed")
    rows = sum(len(item.saturated) for item in bases)
    saturated = sum(int(np.count_nonzero(item.saturated)) for item in bases)
    report_rows = sum(item.report_count for item in sparse)
    reported_saturated = sum(
        int(np.count_nonzero(base.saturated & trace.reports))
        for base, trace in zip(bases, sparse, strict=True)
    )
    return {
        "rows": rows,
        "saturated_rows": saturated,
        "saturated_fraction": saturated / rows,
        "reported_rows": report_rows,
        "reported_saturated_rows": reported_saturated,
        "reported_saturated_fraction": reported_saturated / max(report_rows, 1),
    }


def _gate(
    candidate: Mapping[str, object],
    reference: Mapping[str, object],
    config: Mapping[str, object],
    seed: int,
) -> dict:
    paired = paired_bootstrap_gain(reference, candidate, seed)
    checks = {
        "ap_gain_at_least_two_percent": paired["relative_macro_ap_gain"]
        >= float(config["decision"]["minimum_relative_macro_ap_gain"]),
        "paired_interval_lower_above_zero": paired["relative_gain_interval_95"][0]
        > 0.0,
        "transition_recall_noninferior": candidate["transition_recall"]
        >= reference["transition_recall"],
        "transition_brier_nonincrease": candidate["macro_transition_region_brier"]
        <= reference["macro_transition_region_brier"],
        "incorrect_age_nonincrease": candidate["mean_incorrect_age_seconds"]
        <= reference["mean_incorrect_age_seconds"],
        "requested_work_nonincrease": all(
            candidate["requested_work"][axis] <= reference["requested_work"][axis]
            for axis in ("source_sensor_reads", "reports", "payload_bytes")
        ),
    }
    return {**paired, "checks": checks, "passes": all(checks.values())}


def _effect(candidate: Mapping[str, object], reference: Mapping[str, object]) -> dict:
    return {
        "relative_macro_ap_gain": (
            float(candidate["measurement_macro_average_precision"])
            - float(reference["measurement_macro_average_precision"])
        )
        / max(float(reference["measurement_macro_average_precision"]), 1.0e-12),
        "transition_recall_difference": float(candidate["transition_recall"])
        - float(reference["transition_recall"]),
        "transition_brier_difference": float(
            candidate["macro_transition_region_brier"]
        )
        - float(reference["macro_transition_region_brier"]),
        "incorrect_age_difference_seconds": float(
            candidate["mean_incorrect_age_seconds"]
        )
        - float(reference["mean_incorrect_age_seconds"]),
        "report_difference": int(candidate["requested_work"]["reports"])
        - int(reference["requested_work"]["reports"]),
        "report_reduction_fraction": 1.0
        - int(candidate["requested_work"]["reports"])
        / max(int(reference["requested_work"]["reports"]), 1),
    }


def run_residual_burst_matrix(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    parent: Mapping[str, object],
    event_config: Mapping[str, object],
    reporting_config: Mapping[str, object],
) -> dict:
    if parent.get("decision") != "FIXED_TRACE_DECODERS_FAIL_TRANSITION_GATE__PIVOT_INPUT_OR_TASK_BOUNDARY":
        raise ValueError("Room Climate residual parent decision changed")
    bases, parts, codebooks, thresholds, dynamics = _build_bases(
        measurements, config, event_config, reporting_config
    )
    arms = {
        policy.name: _fit_arm(policy, bases[policy.representation], config)
        for policy in _policy_roster(thresholds, config)
    }
    results: dict[str, dict[str, dict]] = {split: {} for split in SCORED_SPLITS}
    saturation: dict[str, dict[str, dict]] = {split: {} for split in SCORED_SPLITS}
    for split in SCORED_SPLITS:
        for name, arm in arms.items():
            results[split][name] = _score(
                name,
                arm.traces[split],
                arm.decoder,
                arm.decision_threshold,
                config,
            )
            saturation[split][name] = _saturation_summary(
                bases[arm.policy.representation][split], arm.sparse[split]
            )
    all_schedule_effects = {}
    development_diagnostics = {}
    for rate in config["budget"]["report_rate_ceilings"]:
        rate_key = f"{float(rate):.2f}"
        suffix = f"__rate_{float(rate):.2f}"
        all_schedule_effects[rate_key] = {}
        ranking_rows = []
        pareto_rows = []
        for representation in REPRESENTATIONS:
            periodic = f"{representation}__periodic{suffix}"
            stateless = f"{representation}__stateless_innovation{suffix}"
            for schedule in SCHEDULES:
                name = f"{representation}__{schedule}{suffix}"
                all_schedule_effects[rate_key][name] = {
                    split: {
                        "vs_same_representation_periodic": _effect(
                            results[split][name], results[split][periodic]
                        ),
                        "vs_same_representation_stateless": _effect(
                            results[split][name], results[split][stateless]
                        ),
                    }
                    for split in ("validation", "development_transfer")
                }
                scored = [
                    results[split][name]
                    for split in ("validation", "development_transfer")
                ]
                ranking_rows.append(
                    {
                        "arm": name,
                        "minimum_split_macro_ap": min(
                            float(row["measurement_macro_average_precision"])
                            for row in scored
                        ),
                        "mean_split_macro_ap": float(
                            np.mean(
                                [row["measurement_macro_average_precision"] for row in scored]
                            )
                        ),
                        "minimum_transition_recall": min(
                            float(row["transition_recall"]) for row in scored
                        ),
                        "maximum_transition_brier": max(
                            float(row["macro_transition_region_brier"])
                            for row in scored
                        ),
                    }
                )
                if schedule != "periodic" and all(
                    results[split][name]["measurement_macro_average_precision"]
                    >= results[split][periodic]["measurement_macro_average_precision"]
                    and results[split][name]["transition_recall"]
                    >= results[split][periodic]["transition_recall"]
                    and results[split][name]["macro_transition_region_brier"]
                    <= results[split][periodic]["macro_transition_region_brier"]
                    and results[split][name]["requested_work"]["reports"]
                    <= results[split][periodic]["requested_work"]["reports"]
                    for split in ("validation", "development_transfer")
                ):
                    pareto_rows.append(name)
        development_diagnostics[rate_key] = {
            "post_outcome_not_selectable_without_fresh_location_C": True,
            "ranking_by_worst_split_ap": sorted(
                ranking_rows,
                key=lambda row: (
                    -row["minimum_split_macro_ap"],
                    -row["mean_split_macro_ap"],
                    row["arm"],
                ),
            ),
            "same_representation_periodic_pareto_arms": sorted(pareto_rows),
        }
    controls = tuple(str(value) for value in config["selection"]["controls"])
    candidate_family = str(config["selection"]["candidate"])
    gates = {}
    comparisons = {}
    passing_rates = []
    for rate_index, rate in enumerate(config["budget"]["report_rate_ceilings"]):
        suffix = f"__rate_{float(rate):.2f}"
        candidate = candidate_family + suffix
        control_names = tuple(name + suffix for name in controls)
        reference = max(
            control_names,
            key=lambda name: (
                float(arms[name].selection_score["measurement_macro_average_precision"]),
                -int(arms[name].selection_score["requested_work"]["reports"]),
                name,
            ),
        )
        gates[f"{float(rate):.2f}"] = {
            "candidate": candidate,
            "strongest_whole_control_selected_on_A31_40": reference,
        }
        comparisons[f"{float(rate):.2f}"] = {}
        for split_index, split in enumerate(("validation", "development_transfer")):
            gates[f"{float(rate):.2f}"][split] = _gate(
                results[split][candidate],
                results[split][reference],
                config,
                9044070 + rate_index * 2 + split_index,
            )
            comparisons[f"{float(rate):.2f}"][split] = {
                "candidate_vs_strongest_whole_control": _effect(
                    results[split][candidate], results[split][reference]
                ),
                "persistent_vs_same_representation_periodic": _effect(
                    results[split][candidate],
                    results[split][
                        "signed_ewma_residual_int4x2__periodic" + suffix
                    ],
                ),
                "persistent_vs_same_representation_stateless": _effect(
                    results[split][candidate],
                    results[split][
                        "signed_ewma_residual_int4x2__stateless_innovation" + suffix
                    ],
                ),
            }
        if all(
            gates[f"{float(rate):.2f}"][split]["passes"]
            for split in ("validation", "development_transfer")
        ):
            passing_rates.append(f"{float(rate):.2f}")
    decision = (
        "ONE_BYTE_RESIDUAL_BURST_PASSES_AB__FREEZE_BEFORE_LOCATION_C"
        if passing_rates
        else "ONE_BYTE_RESIDUAL_BURST_FAILS_STRONG_AB_GATE__REASSESS_TASK_OR_ACQUISITION"
    )
    return {
        "schema": "autorole.room_climate_residual_burst_factorial_result.v1",
        "decision": decision,
        "held_location_C_opened": False,
        "case_counts": {split: len(parts[split]) for split in SPLITS},
        "trigger_thresholds_fit_only": thresholds,
        "codebooks_fit_only": {
            name: value.manifest() for name, value in codebooks.items()
        },
        "dynamics_fit_only": dynamics.manifest(),
        "arms": {name: arm.manifest() for name, arm in arms.items()},
        "results": results,
        "quantizer_saturation": saturation,
        "candidate_gates": gates,
        "factorial_effects": comparisons,
        "all_schedule_effects": all_schedule_effects,
        "development_diagnostics": development_diagnostics,
        "passing_rates": passing_rates,
        "boundaries": {
            "locations_A_B_are_consumed_development_data": True,
            "location_C_values_labels_floorplan_opened": False,
            "every_report_payload_is_exactly_one_byte": True,
            "all_arms_score_every_native_row": True,
            "all_arms_share_source_sensor_reads_and_rate_specific_token_budget": True,
            "residual_scale_and_trigger_threshold_use_A1_30_only": True,
            "decoder_objective_and_threshold_use_A31_40_only": True,
            "thirty_second_burst_was_selected_in_prior_AB_root_cause_work": True,
            "logical_payload_bytes_are_not_radio_energy_or_hardware_evidence": True,
            "no_role_or_deployment_claim": True,
        },
    }


__all__ = ["FittedResidualArm", "run_residual_burst_matrix"]
