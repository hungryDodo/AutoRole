"""Matched fixed-trace Room Climate causal-decoder factorial."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_causal_decoder import (
    build_multiscale_history_trace,
    fit_history_decoder,
    fit_markov_event_model,
    predict_markov_event,
)
from autorole.data.room_climate_causal_decoder_diagnostics import (
    trace_transition_diagnostic,
)
from autorole.data.room_climate_event_code import (
    EventCodeBasis,
    EventCodePolicy,
    build_event_code_basis,
    fit_transition_hazard,
    hybrid_scales,
    rollout_event_code_policy,
)
from autorole.data.room_climate_event_code_evaluation import _score_with_incorrect_age
from autorole.data.room_climate_reporting import fit_reporting_dynamics
from autorole.data.room_climate_reporting_evaluation import split_measurements
from autorole.data.room_climate_reporting_metrics import (
    balanced_accuracy,
    paired_bootstrap_gain,
)
from autorole.data.room_climate_timing_content import (
    EventFeatureTrace,
    SparseReportTrace,
    build_event_feature_set,
)
from autorole.data.room_climate_timing_content_evaluation import (
    SPLITS,
    _fit_decoder,
    _fit_local_evidence,
)


SCORED_SPLITS = ("mechanism_select", "validation", "development_transfer")


@dataclass(frozen=True)
class FittedCausalDecoder:
    name: str
    manifest: Mapping[str, object]
    decision_threshold: float
    predictions: Mapping[str, tuple[np.ndarray, ...]]
    selection_score: Mapping[str, object]
    selection_rows: tuple[dict, ...] = ()


class _ProbabilityColumn:
    def predict(self, features: np.ndarray, clip: tuple[float, float]) -> np.ndarray:
        if features.ndim != 2 or features.shape[1] != 1:
            raise ValueError("Room Climate probability trace shape changed")
        return np.clip(features[:, 0], clip[0], clip[1])


def _probability_traces(
    sparse: Sequence[SparseReportTrace], probabilities: Sequence[np.ndarray]
) -> tuple[EventFeatureTrace, ...]:
    if len(sparse) != len(probabilities):
        raise ValueError("Room Climate probability roster changed")
    return tuple(
        EventFeatureTrace(
            trace.case_id,
            trace.location,
            trace.measurement_id,
            np.asarray(value, dtype=np.float64)[:, None],
            trace.labels,
            trace.native_node_id,
            trace.absolute_time_ms,
            trace.reports,
            trace.report_count,
            trace.payload_bytes,
            trace.reporter_switches,
        )
        for trace, value in zip(sparse, probabilities, strict=True)
    )


def _score(
    name: str,
    sparse: Sequence[SparseReportTrace],
    probabilities: Sequence[np.ndarray],
    threshold: float,
    config: Mapping[str, object],
) -> dict:
    return _score_with_incorrect_age(
        name,
        _probability_traces(sparse, probabilities),
        _ProbabilityColumn(),
        threshold,
        config,
    )


def _select_threshold(
    sparse: Sequence[SparseReportTrace],
    probabilities: Sequence[np.ndarray],
    config: Mapping[str, object],
) -> float:
    low, high, step = (float(value) for value in config["model"]["threshold_grid"])
    candidates = []
    for threshold in np.arange(low, high + step / 2.0, step):
        score = float(
            np.mean(
                [
                    balanced_accuracy(trace.labels, prediction, float(threshold))
                    for trace, prediction in zip(sparse, probabilities, strict=True)
                ]
            )
        )
        candidates.append((score, float(threshold)))
    return max(candidates, key=lambda row: (row[0], -abs(row[1] - 0.5), -row[1]))[1]


def _predict_history(
    traces: Sequence[EventFeatureTrace], model: object, config: Mapping[str, object]
) -> tuple[np.ndarray, ...]:
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    return tuple(model.predict(trace.sink_features, clip) for trace in traces)


def _history_arm(
    name: str,
    history: Mapping[str, tuple[EventFeatureTrace, ...]],
    sparse: Mapping[str, tuple[SparseReportTrace, ...]],
    config: Mapping[str, object],
    *,
    transition_weight: float,
) -> FittedCausalDecoder:
    preliminary = fit_history_decoder(
        history["model_fit"], config, transition_weight=transition_weight
    )
    selection_prediction = _predict_history(history["mechanism_select"], preliminary, config)
    threshold = _select_threshold(
        sparse["mechanism_select"], selection_prediction, config
    )
    selection = _score(
        name,
        sparse["mechanism_select"],
        selection_prediction,
        threshold,
        config,
    )
    final = fit_history_decoder(
        history["model_fit"] + history["mechanism_select"],
        config,
        transition_weight=transition_weight,
    )
    return FittedCausalDecoder(
        name,
        {
            "family": "multiscale_history_ridge",
            "transition_row_weight": transition_weight,
            "model": final.manifest(),
        },
        threshold,
        {
            split: _predict_history(history[split], final, config)
            for split in SCORED_SPLITS
        },
        selection,
    )


def _parent_arm(
    name: str,
    standard: Mapping[str, tuple[EventFeatureTrace, ...]],
    sparse: Mapping[str, tuple[SparseReportTrace, ...]],
    parent: Mapping[str, object],
    config: Mapping[str, object],
) -> FittedCausalDecoder:
    preliminary = _fit_decoder(standard["model_fit"], config)
    selection_prediction = _predict_history(standard["mechanism_select"], preliminary, config)
    parent_name = name.replace("parent_ridge_cache", "innovation_event_code")
    threshold = float(parent["arms"][parent_name]["decision_threshold"])
    selection = _score(
        name,
        sparse["mechanism_select"],
        selection_prediction,
        threshold,
        config,
    )
    final = _fit_decoder(standard["model_fit"] + standard["mechanism_select"], config)
    return FittedCausalDecoder(
        name,
        {"family": "parent_ridge_cache", "model": final.manifest()},
        threshold,
        {
            split: _predict_history(standard[split], final, config)
            for split in SCORED_SPLITS
        },
        selection,
    )


def _markov_arm(
    name: str,
    mode: str,
    sparse: Mapping[str, tuple[SparseReportTrace, ...]],
    config: Mapping[str, object],
) -> FittedCausalDecoder:
    preliminary = fit_markov_event_model(sparse["model_fit"], config, mode=mode)
    selection_prediction = tuple(
        predict_markov_event(trace, preliminary) for trace in sparse["mechanism_select"]
    )
    threshold = _select_threshold(
        sparse["mechanism_select"], selection_prediction, config
    )
    selection = _score(
        name,
        sparse["mechanism_select"],
        selection_prediction,
        threshold,
        config,
    )
    final = fit_markov_event_model(
        sparse["model_fit"] + sparse["mechanism_select"], config, mode=mode
    )
    return FittedCausalDecoder(
        name,
        {"family": "markov_event_filter", "model": final.manifest()},
        threshold,
        {
            split: tuple(predict_markov_event(trace, final) for trace in sparse[split])
            for split in SCORED_SPLITS
        },
        selection,
    )


def _transition_mixture_arm(
    name: str,
    history: Mapping[str, tuple[EventFeatureTrace, ...]],
    sparse: Mapping[str, tuple[SparseReportTrace, ...]],
    config: Mapping[str, object],
) -> FittedCausalDecoder:
    weight = float(config["model"]["mixture_transition_weight"])
    fit_rows = history["model_fit"]
    stable = fit_history_decoder(fit_rows, config)
    transition = fit_history_decoder(fit_rows, config, transition_weight=weight)
    gate = fit_history_decoder(fit_rows, config, transition_target=True)

    def components(split: str, models: tuple[object, object, object]) -> tuple:
        return tuple(_predict_history(history[split], model, config) for model in models)

    preliminary = components("mechanism_select", (stable, transition, gate))
    rows = []
    candidates = []
    for scale in (float(value) for value in config["model"]["mixture_scales"]):
        predictions = tuple(
            (1.0 - np.clip(scale * hazard, 0.0, 1.0)) * base
            + np.clip(scale * hazard, 0.0, 1.0) * specialist
            for base, specialist, hazard in zip(*preliminary, strict=True)
        )
        threshold = _select_threshold(sparse["mechanism_select"], predictions, config)
        score = _score(name, sparse["mechanism_select"], predictions, threshold, config)
        rows.append(
            {
                "scale": scale,
                "decision_threshold": threshold,
                "measurement_macro_average_precision": score[
                    "measurement_macro_average_precision"
                ],
                "transition_recall": score["transition_recall"],
                "macro_transition_region_brier": score[
                    "macro_transition_region_brier"
                ],
                "mean_incorrect_age_seconds": score["mean_incorrect_age_seconds"],
            }
        )
        candidates.append((scale, threshold, score))
    best_ap = max(float(row[2]["measurement_macro_average_precision"]) for row in candidates)
    scale, threshold, selection = max(
        candidates,
        key=lambda row: _selection_key(name + f"__scale_{row[0]}", row[2], best_ap),
    )
    final_rows = fit_rows + history["mechanism_select"]
    final_models = (
        fit_history_decoder(final_rows, config),
        fit_history_decoder(final_rows, config, transition_weight=weight),
        fit_history_decoder(final_rows, config, transition_target=True),
    )
    predictions = {}
    for split in SCORED_SPLITS:
        base, specialist, hazard = components(split, final_models)
        predictions[split] = tuple(
            (1.0 - np.clip(scale * gate_row, 0.0, 1.0)) * base_row
            + np.clip(scale * gate_row, 0.0, 1.0) * specialist_row
            for base_row, specialist_row, gate_row in zip(
                base, specialist, hazard, strict=True
            )
        )
    return FittedCausalDecoder(
        name,
        {
            "family": "causal_transition_mixture",
            "transition_row_weight": weight,
            "selected_gate_scale": scale,
            "stable_model": final_models[0].manifest(),
            "transition_model": final_models[1].manifest(),
            "transition_gate": final_models[2].manifest(),
        },
        threshold,
        predictions,
        selection,
        tuple(rows),
    )


def _selection_key(name: str, score: Mapping[str, object], best_ap: float) -> tuple:
    ap = float(score["measurement_macro_average_precision"])
    eligible = ap >= best_ap * 0.98
    return (
        eligible,
        float(score["transition_recall"]) if eligible else ap,
        -float(score["macro_transition_region_brier"]) if eligible else 0.0,
        -float(score["mean_incorrect_age_seconds"]) if eligible else 0.0,
        name,
    )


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
        "paired_interval_lower_above_zero": paired["relative_gain_interval_95"][0] > 0.0,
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


def _fixed_sparse_traces(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    parent: Mapping[str, object],
    event_config: Mapping[str, object],
    reporting_config: Mapping[str, object],
) -> tuple[Mapping[str, tuple[EventCodeBasis, ...]], Mapping[str, object], tuple[float, float]]:
    parts = split_measurements(measurements)
    dynamics = fit_reporting_dynamics(
        parts["model_fit"],
        minimum_variance=float(
            reporting_config["mechanisms"]["state_space"]["minimum_variance"]
        ),
    )
    local = _fit_local_evidence(parts["model_fit"], dynamics, event_config)
    if local.manifest() != parent["local_evidence_model"]:
        raise RuntimeError("Room Climate fixed-trace local model did not reproduce")
    hazard = fit_transition_hazard(parts["model_fit"], dynamics, event_config)
    if hazard.manifest() != parent["transition_hazard_model"]:
        raise RuntimeError("Room Climate fixed-trace hazard model did not reproduce")
    bases = {
        split: tuple(
            build_event_code_basis(item, dynamics, event_config, local, hazard)
            for item in parts[split]
        )
        for split in SPLITS
    }
    scales = hybrid_scales(
        bases["model_fit"],
        float(event_config["mechanisms"]["hybrid_scale_quantile"]),
    )
    parent_scales = (
        float(parent["hybrid_scales"]["page"]),
        float(parent["hybrid_scales"]["innovation"]),
    )
    if not np.allclose(scales, parent_scales, atol=0.0, rtol=0.0):
        raise RuntimeError("Room Climate fixed-trace hybrid scale changed")
    return bases, parts, scales


def run_causal_decoder_matrix(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    parent: Mapping[str, object],
    event_config: Mapping[str, object],
    reporting_config: Mapping[str, object],
) -> dict:
    bases, parts, scales = _fixed_sparse_traces(
        measurements, config, parent, event_config, reporting_config
    )
    all_results = {split: {} for split in SCORED_SPLITS}
    arm_manifests = {}
    selections = {}
    gates = {}
    diagnostics = {}
    rates = tuple(float(value) for value in config["budget"]["report_rate_ceilings"])
    for rate_index, rate in enumerate(rates):
        suffix = f"__rate_{rate:.2f}"
        parent_name = f"innovation_event_code{suffix}"
        if parent["selected_adaptive_on_A31_40"][f"{rate:.2f}"] != parent_name:
            raise RuntimeError("Room Climate parent innovation selection changed")
        policy = EventCodePolicy(**parent["arms"][parent_name]["policy"])
        sparse = {
            split: tuple(
                rollout_event_code_policy(basis, policy, event_config, scales)
                for basis in bases[split]
            )
            for split in SPLITS
        }
        standard = {
            split: build_event_feature_set(sparse[split], "timing_and_content")
            for split in SPLITS
        }
        history = {
            split: tuple(
                build_multiscale_history_trace(trace, config) for trace in sparse[split]
            )
            for split in SPLITS
        }
        arms = {}
        parent_arm = _parent_arm(
            f"parent_ridge_cache{suffix}", standard, sparse, parent, config
        )
        arms[parent_arm.name] = parent_arm
        arms[f"multiscale_history_uniform{suffix}"] = _history_arm(
            f"multiscale_history_uniform{suffix}", history, sparse, config, transition_weight=1.0
        )
        for weight in config["model"]["transition_row_weights"]:
            name = f"multiscale_history_transition_w{int(weight)}{suffix}"
            arms[name] = _history_arm(
                name, history, sparse, config, transition_weight=float(weight)
            )
        mixture_name = f"causal_transition_mixture{suffix}"
        arms[mixture_name] = _transition_mixture_arm(
            mixture_name, history, sparse, config
        )
        for family, mode in (
            ("markov_mark_filter", "mark"),
            ("marked_point_process_filter", "point"),
            ("timing_only_point_process", "timing"),
        ):
            name = f"{family}{suffix}"
            arms[name] = _markov_arm(name, mode, sparse, config)
        reversal_name = f"within_node_mark_reversal{suffix}"
        reversed_history = {
            split: tuple(
                build_multiscale_history_trace(
                    trace, config, reverse_marks_within_node=True
                )
                for trace in sparse[split]
            )
            for split in SCORED_SPLITS
        }
        uniform = arms[f"multiscale_history_uniform{suffix}"]
        uniform_model = fit_history_decoder(
            history["model_fit"] + history["mechanism_select"], config
        )
        arms[reversal_name] = FittedCausalDecoder(
            reversal_name,
            {"family": "within_node_mark_reversal", "selectable": False},
            uniform.decision_threshold,
            {
                split: _predict_history(reversed_history[split], uniform_model, config)
                for split in SCORED_SPLITS
            },
            {},
        )
        for name, arm in arms.items():
            arm_manifests[name] = {
                **dict(arm.manifest),
                "decision_threshold": arm.decision_threshold,
                "selection_score": dict(arm.selection_score),
                "selection_rows": list(arm.selection_rows),
            }
            for split in SCORED_SPLITS:
                all_results[split][name] = _score(
                    name,
                    sparse[split],
                    arm.predictions[split],
                    arm.decision_threshold,
                    config,
                )
        reproduced = all_results["validation"][parent_arm.name]
        expected = parent["results"]["validation"][parent_name]
        for field in (
            "measurement_macro_average_precision",
            "macro_brier",
            "transition_recall",
            "macro_transition_region_brier",
        ):
            if not np.isclose(reproduced[field], expected[field], atol=1.0e-12, rtol=0.0):
                raise RuntimeError(f"Room Climate parent decoder did not reproduce: {field}")
        selectable = [
            f"{family}{suffix}"
            for family in config["mechanisms"]["selectable_decoders"]
        ]
        best_ap = max(
            float(arms[name].selection_score["measurement_macro_average_precision"])
            for name in selectable
        )
        selected = max(
            selectable,
            key=lambda name: _selection_key(name, arms[name].selection_score, best_ap),
        )
        selections[f"{rate:.2f}"] = selected
        gates[f"{rate:.2f}"] = {}
        for arm_index, name in enumerate(selectable):
            gates[f"{rate:.2f}"][name] = {}
            for split_index, split in enumerate(("validation", "development_transfer")):
                reference_name = f"periodic_event_code{suffix}"
                gates[f"{rate:.2f}"][name][split] = _gate(
                    all_results[split][name],
                    parent["results"][split][reference_name],
                    config,
                    9043070 + rate_index * 100 + arm_index * 2 + split_index,
                )
        diagnostics[f"{rate:.2f}"] = {
            split: trace_transition_diagnostic(
                sparse[split], float(config["model"]["transition_horizon_seconds"])
            )
            for split in ("validation", "development_transfer")
        }
    selected_passing_rates = [
        rate
        for rate, name in selections.items()
        if all(row["passes"] for row in gates[rate][name].values())
    ]
    cross_split_passing_arms = [
        name
        for rate, rows in gates.items()
        for name, splits in rows.items()
        if all(row["passes"] for row in splits.values())
    ]
    decision = (
        "CAUSAL_DECODER_PASSES_CONSUMED_AB__FREEZE_ONE_FRESH_C_BOUNDARY"
        if selected_passing_rates
        else "FIXED_TRACE_DECODERS_FAIL_TRANSITION_GATE__PIVOT_INPUT_OR_TASK_BOUNDARY"
    )
    return {
        "schema": "autorole.room_climate_causal_decoder_factorial_result.v1",
        "decision": decision,
        "held_location_C_opened": False,
        "case_counts": {split: len(parts[split]) for split in SPLITS},
        "rates": list(rates),
        "selected_on_A31_40": selections,
        "selected_passing_rates": selected_passing_rates,
        "cross_split_passing_arms": cross_split_passing_arms,
        "arms": arm_manifests,
        "results": all_results,
        "all_arm_consumed_AB_gates": gates,
        "fixed_trace_root_cause": diagnostics,
        "boundaries": {
            "locations_A_B_consumed_development_data": True,
            "location_C_values_labels_floorplan_opened": False,
            "identical_reports_times_payload_bytes_and_work_across_decoders": True,
            "suppressed_native_opportunities_hidden": True,
            "timing_only_and_mark_reversal_are_diagnostics": True,
            "logical_bytes_are_not_radio_energy_or_hardware_evidence": True,
            "development_root_cause_result_not_confirmatory": True,
        },
    }


__all__ = ["FittedCausalDecoder", "run_causal_decoder_matrix"]
