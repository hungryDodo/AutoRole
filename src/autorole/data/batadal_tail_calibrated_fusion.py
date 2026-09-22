"""Disjoint-normal tail calibration and fusion root-cause audit for BATADAL."""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable

import numpy as np

from autorole.data.batadal import BatadalData
from autorole.data.batadal_pressure_metrics import detection_metrics
from autorole.data.batadal_pressure_suitability import (
    exact_graph_kcenter_subset,
    fit_hourly_robust_detector,
    fixed_mask,
    hourly_local_scores,
    persisted_alarm_trace,
    round_robin_mask,
    run_batadal_pressure_suitability,
    sensor_to_network_distances,
)
from autorole.data.batadal_tail_calibrated_fusion_config import FUSION_NAMES
from autorole.data.batadal_tail_calibrated_fusion_null import circular_oracle_gap_diagnostic


RESULT_SCHEMA = "autorole.batadal-tail-calibrated-fusion-rootcause-result.v1"
LEGAL_K4_CONTROLS = ("graph_kcenter_fixed_k4", "deterministic_round_robin_k4")


def add_one_upper_tail_pvalues(
    reference_scores: np.ndarray, scores: np.ndarray
) -> np.ndarray:
    """Map each node score to a conservative empirical upper-tail rank."""

    reference = np.asarray(reference_scores, dtype=np.float64)
    values = np.asarray(scores, dtype=np.float64)
    if (
        reference.ndim != 2
        or values.ndim != 2
        or reference.shape[1] != values.shape[1]
        or not len(reference)
        or not np.all(np.isfinite(reference))
        or not np.all(np.isfinite(values))
    ):
        raise ValueError("BATADAL empirical-tail inputs are invalid")
    result = np.empty_like(values)
    denominator = len(reference) + 1
    for node in range(reference.shape[1]):
        ordered = np.sort(reference[:, node])
        below = np.searchsorted(ordered, values[:, node], side="left")
        result[:, node] = (1 + len(reference) - below) / denominator
    if np.any(result <= 0.0) or np.any(result > 1.0):
        raise ValueError("BATADAL empirical-tail ranks escaped (0, 1]")
    return result


def ideal_current_topk_mask(pvalues: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(pvalues, dtype=np.float64)
    if (
        values.ndim != 2
        or not 0 < k < values.shape[1]
        or not np.all(np.isfinite(values))
        or np.any(values <= 0.0)
        or np.any(values > 1.0)
    ):
        raise ValueError("BATADAL ideal top-K inputs are invalid")
    order = np.argsort(values, axis=1, kind="stable")[:, :k]
    mask = np.zeros(values.shape, dtype=bool)
    np.put_along_axis(mask, order, True, axis=1)
    return mask


def fusion_statistic(
    pvalues: np.ndarray,
    mask: np.ndarray,
    fusion: str,
    *,
    cauchy_clip: tuple[float, float],
) -> np.ndarray:
    values = np.asarray(pvalues, dtype=np.float64)
    selected = np.asarray(mask, dtype=bool)
    if (
        values.ndim != 2
        or selected.shape != values.shape
        or np.any(np.sum(selected, axis=1) < 1)
        or not np.all(np.isfinite(values))
        or np.any(values <= 0.0)
        or np.any(values > 1.0)
    ):
        raise ValueError("BATADAL fusion inputs are invalid")
    if fusion == "minp_maxlog":
        minimum = np.min(np.where(selected, values, np.inf), axis=1)
        result = -np.log10(minimum)
    elif fusion == "equal_weight_cauchy":
        lower, upper = cauchy_clip
        if not 0.0 < lower < upper < 1.0:
            raise ValueError("BATADAL Cauchy clipping bounds are invalid")
        transformed = np.tan(np.pi * (0.5 - np.clip(values, lower, upper)))
        result = np.sum(np.where(selected, transformed, 0.0), axis=1) / np.sum(
            selected, axis=1
        )
    else:
        raise ValueError(f"unsupported BATADAL fusion: {fusion}")
    if not np.all(np.isfinite(result)):
        raise ValueError("BATADAL fusion statistic is nonfinite")
    return result


def _threshold(statistic: np.ndarray, config: dict[str, Any]) -> float:
    values = np.asarray(statistic, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("BATADAL aggregate calibration statistic is invalid")
    return float(
        np.quantile(
            values,
            float(config["alarm"]["calibration_quantile"]),
            method=str(config["alarm"]["quantile_method"]),
        )
    )


def _cost(
    mask: np.ndarray,
    config: dict[str, Any],
    *,
    candidate_scores_per_hour: int,
    deployable: bool,
    discovery_priced: bool,
) -> dict[str, Any]:
    selected = np.asarray(mask, dtype=bool)
    reports = np.sum(selected, axis=1)
    return {
        "sensing_nodes_per_hour": int(config["reporting"]["nodes"]),
        "local_score_computations_per_hour": int(config["reporting"]["nodes"]),
        "candidate_scores_accessed_per_hour": candidate_scores_per_hour,
        "payload_score_reports_per_hour_min": int(np.min(reports)),
        "payload_score_reports_per_hour_max": int(np.max(reports)),
        "total_payload_score_reports": int(np.sum(reports)),
        "logical_payload_bytes": int(
            np.sum(reports) * int(config["reporting"]["logical_bytes_per_score"])
        ),
        "membership_changes": int(np.sum(selected[1:] ^ selected[:-1])),
        "deployable_under_stated_budget": deployable,
        "candidate_discovery_priced": discovery_priced,
        "radio_energy_or_latency_measured": False,
    }


def _arm_result(
    name: str,
    fusion: str,
    calibration_pvalues: np.ndarray,
    calibration_mask: np.ndarray,
    development_pvalues: np.ndarray,
    development_mask: np.ndarray,
    data: BatadalData,
    config: dict[str, Any],
    *,
    subset: tuple[int, ...] | None,
    deployable: bool,
    candidate_scores_per_hour: int,
    discovery_priced: bool,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    clip = tuple(float(value) for value in config["fusions"]["equal_weight_cauchy"]["p_clip"])
    calibration_stat = fusion_statistic(
        calibration_pvalues, calibration_mask, fusion, cauchy_clip=clip
    )
    limit = _threshold(calibration_stat, config)
    development_stat = fusion_statistic(
        development_pvalues, development_mask, fusion, cauchy_clip=clip
    )
    active, emitted = persisted_alarm_trace(
        development_stat,
        limit,
        persistence=int(config["alarm"]["persistence_hours"]),
        refractory=int(config["alarm"]["refractory_hours"]),
    )
    output = {
        "arm": name,
        "fusion": fusion,
        "subset": None if subset is None else list(subset),
        "threshold": limit,
        "aggregate_calibration_hours": int(len(calibration_stat)),
        "aggregate_calibration_exceedances": int(
            np.sum(calibration_stat >= limit)
        ),
        "metrics": detection_metrics(
            active, emitted, data.official_attack_mask, data.attack_intervals
        ),
        "cost": _cost(
            development_mask,
            config,
            candidate_scores_per_hour=candidate_scores_per_hour,
            deployable=deployable,
            discovery_priced=discovery_priced,
        ),
        "emitted_alarm_timestamps": [
            str(np.datetime_as_string(data.development_timestamps[index], unit="h"))
            for index in np.flatnonzero(emitted)
        ],
    }
    return output, active, emitted


def _candidate_alarm_traces(
    calibration_pvalues: np.ndarray,
    development_pvalues: np.ndarray,
    fusion: str,
    config: dict[str, Any],
) -> tuple[tuple[tuple[int, ...], ...], np.ndarray, np.ndarray, np.ndarray]:
    nodes = development_pvalues.shape[1]
    k = int(config["oracle"]["fixed_k"])
    subsets = tuple(combinations(range(nodes), k))
    if len(subsets) != int(config["oracle"]["exact_subsets"]):
        raise ValueError("BATADAL calibrated K4 action space changed")
    thresholds = np.empty(len(subsets), dtype=np.float64)
    active = np.empty((len(subsets), len(development_pvalues)), dtype=bool)
    emitted = np.empty_like(active)
    clip = tuple(float(value) for value in config["fusions"]["equal_weight_cauchy"]["p_clip"])
    for index, subset in enumerate(subsets):
        cal_mask = fixed_mask(len(calibration_pvalues), nodes, subset)
        dev_mask = fixed_mask(len(development_pvalues), nodes, subset)
        cal_stat = fusion_statistic(
            calibration_pvalues, cal_mask, fusion, cauchy_clip=clip
        )
        thresholds[index] = _threshold(cal_stat, config)
        dev_stat = fusion_statistic(
            development_pvalues, dev_mask, fusion, cauchy_clip=clip
        )
        active[index], emitted[index] = persisted_alarm_trace(
            dev_stat,
            thresholds[index],
            persistence=int(config["alarm"]["persistence_hours"]),
            refractory=int(config["alarm"]["refractory_hours"]),
        )
    return subsets, thresholds, active, emitted


def _parent_core(value: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "schema",
        "source_scope",
        "detector",
        "truth_reconciliation",
        "graph_kcenter_subset",
        "graph_kcenter_node_ids",
        "arms",
        "oracle",
        "gate",
        "boundaries",
    )
    try:
        return {key: value[key] for key in keys}
    except KeyError as error:
        raise ValueError("BATADAL parent result lacks deterministic core") from error


def verify_parent_reproduction(
    reproduced: dict[str, Any], retained: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    expected = config["parents"]
    try:
        retained_commit = retained["provenance"]["commit"]
        retained_decision = retained["gate"]["decision"]
        retained_all12 = retained["arms"]["all12_pressure_ceiling"]
    except (KeyError, TypeError) as error:
        raise ValueError("BATADAL retained parent result is malformed") from error
    checks = {
        "execution_commit": retained_commit == expected["execution_commit"],
        "decision": retained_decision == expected["expected_decision"],
        "all12_threshold": retained_all12["threshold"]
        == expected["expected_all12"]["threshold"],
        "all12_episode_hits": retained_all12["metrics"]["operational_episode_hits"]
        == expected["expected_all12"]["episode_hits"],
        "deterministic_core_exact": _parent_core(reproduced) == _parent_core(retained),
    }
    if not all(checks.values()):
        raise ValueError(f"BATADAL parent reproduction failed: {checks}")
    return {"exact": True, "checks": checks}


def _oracle_comparison(
    oracle: dict[str, Any], controls: dict[str, dict[str, Any]], gate: dict[str, Any]
) -> dict[str, Any]:
    oracle_delays = np.asarray(
        oracle["operational_censored_delay_hours"], dtype=np.float64
    )
    oracle_hits = np.asarray(oracle["operational_episode_hits"], dtype=bool)
    rows: dict[str, dict[str, Any]] = {
        name: controls[name]["metrics"] for name in LEGAL_K4_CONTROLS
    }
    rows["hindsight_best_global_fixed_k4_diagnostic"] = {
        "operational_censored_delay_hours": oracle["best_global_fixed"][
            "operational_censored_delay_hours"
        ],
        "operational_episode_hits": oracle["best_global_fixed"][
            "operational_episode_hits"
        ],
    }
    result = {}
    for name, row in rows.items():
        delays = np.asarray(row["operational_censored_delay_hours"], dtype=np.float64)
        hits = np.asarray(row["operational_episode_hits"], dtype=bool)
        mean = float(np.mean(delays))
        ratio = float(np.mean(oracle_delays) / mean) if mean > 0.0 else None
        result[name] = {
            "oracle_no_more_misses": int(np.sum(~oracle_hits)) <= int(np.sum(~hits)),
            "oracle_mean_delay_ratio": ratio,
            "oracle_relative_delay_pass": bool(
                ratio is not None
                and ratio <= float(gate["oracle_maximum_relative_mean_delay"])
            ),
            "oracle_episode_wins": int(np.sum(oracle_delays < delays)),
        }
        result[name]["oracle_episode_wins_pass"] = result[name][
            "oracle_episode_wins"
        ] >= int(gate["oracle_minimum_episode_wins_vs_each_comparator"])
    return result


def evaluate_rootcause_gate(
    primary: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    gate = config["gate"]
    all12 = primary["arms"]["all12_calibrated_fusion_ceiling"]["metrics"]
    oracle = primary["oracle"]
    controls = {name: primary["arms"][name] for name in LEGAL_K4_CONTROLS}
    comparisons = _oracle_comparison(oracle, controls, gate)
    task_checks = {
        "all_official_intervals_hit": int(sum(all12["operational_episode_hits"]))
        == int(gate["all12_required_episode_hits"]),
        "false_alarm_rate": all12[
            "emitted_false_alarms_per_1000_nonattack_hours"
        ]
        <= float(gate["all12_maximum_false_alarms_per_1000_nonattack_hours"]),
    }
    comparator_pass = all(
        row["oracle_no_more_misses"]
        and row["oracle_relative_delay_pass"]
        and row["oracle_episode_wins_pass"]
        for row in comparisons.values()
    )
    shift = oracle["shift_diagnostic"]
    shift_checks = {
        "positive_observed_gap": oracle["observed_normalized_delay_advantage"]
        > 0.0,
        "add_one_p_value": shift["add_one_p_value"]
        <= float(gate["require_shift_p_at_most"]),
    }
    if not all(task_checks.values()):
        decision = "REJECT_CALIBRATED_PRESSURE_TASK_SIGNAL"
    elif not comparator_pass:
        decision = "REJECT_CALIBRATED_K4_OPPORTUNITY"
    elif not all(shift_checks.values()):
        decision = "REJECT_K4_GAP_AS_UNRESOLVED_ALIGNMENT"
    else:
        decision = "ADVANCE_CAUSAL_PAID_K4_REPORTER_PILOT"
    return {
        "decision": decision,
        "primary_fusion": config["fusions"]["primary"],
        "task_signal_checks": task_checks,
        "oracle_vs_comparators": comparisons,
        "comparator_gap_pass": comparator_pass,
        "shift_checks": shift_checks,
        "sensitivity_can_advance_alone": False,
    }


def _fusion_panel(
    fusion: str,
    calibration_pvalues: np.ndarray,
    development_pvalues: np.ndarray,
    data: BatadalData,
    config: dict[str, Any],
    graph_subset: tuple[int, ...],
) -> dict[str, Any]:
    nodes = development_pvalues.shape[1]
    k = int(config["reporting"]["reports_per_hour_k4"])
    masks = {
        "all12_calibrated_fusion_ceiling": (
            np.ones_like(calibration_pvalues, dtype=bool),
            np.ones_like(development_pvalues, dtype=bool),
            tuple(range(nodes)),
            True,
            nodes,
            True,
        ),
        "graph_kcenter_fixed_k4": (
            fixed_mask(len(calibration_pvalues), nodes, graph_subset),
            fixed_mask(len(development_pvalues), nodes, graph_subset),
            graph_subset,
            True,
            k,
            True,
        ),
        "deterministic_round_robin_k4": (
            round_robin_mask(len(calibration_pvalues), nodes, k),
            round_robin_mask(len(development_pvalues), nodes, k),
            None,
            True,
            k,
            True,
        ),
        "ideal_current_topk4_diagnostic": (
            ideal_current_topk_mask(calibration_pvalues, k),
            ideal_current_topk_mask(development_pvalues, k),
            None,
            False,
            nodes,
            False,
        ),
    }
    arms = {}
    for name, (
        cal_mask,
        dev_mask,
        subset,
        deployable,
        candidate_scores,
        discovery_priced,
    ) in masks.items():
        arms[name] = _arm_result(
            name,
            fusion,
            calibration_pvalues,
            cal_mask,
            development_pvalues,
            dev_mask,
            data,
            config,
            subset=subset,
            deployable=deployable,
            candidate_scores_per_hour=candidate_scores,
            discovery_priced=discovery_priced,
        )[0]
    if fusion == "minp_maxlog":
        arms["ideal_current_topk4_diagnostic"][
            "algebraically_equivalent_to_all12_for_this_fusion"
        ] = True
    subsets, thresholds, active, emitted = _candidate_alarm_traces(
        calibration_pvalues, development_pvalues, fusion, config
    )
    oracle = circular_oracle_gap_diagnostic(
        active, emitted, subsets, thresholds, data.attack_intervals
    )
    oracle.update(
        {
            "arm": "per_attack_exact_hindsight_fixed_k4_oracle",
            "fusion": fusion,
            "deployable": False,
            "reports_per_hour_if_subset_known": k,
            "selection_and_candidate_discovery_cost_priced": False,
            "global_confusion_metrics_defined": False,
        }
    )
    return {"fusion": fusion, "arms": arms, "oracle": oracle}


def _node_tail_diagnostics(
    reference_scores: np.ndarray,
    calibration_scores: np.ndarray,
    calibration_pvalues: np.ndarray,
) -> dict[str, Any]:
    return {
        "reference_raw_q99_by_node": np.quantile(
            reference_scores, 0.99, axis=0, method="higher"
        ).tolist(),
        "aggregate_calibration_raw_q99_by_node": np.quantile(
            calibration_scores, 0.99, axis=0, method="higher"
        ).tolist(),
        "aggregate_calibration_p_min_by_node": np.min(
            calibration_pvalues, axis=0
        ).tolist(),
        "aggregate_calibration_p_median_by_node": np.median(
            calibration_pvalues, axis=0
        ).tolist(),
        "aggregate_calibration_p_equal_one_fraction_by_node": np.mean(
            calibration_pvalues == 1.0, axis=0
        ).tolist(),
    }


def run_batadal_tail_calibrated_fusion_rootcause(
    data: BatadalData,
    config: dict[str, Any],
    parent_config: dict[str, Any],
    retained_parent: dict[str, Any],
) -> dict[str, Any]:
    normal = data.normal
    split = config["split"]
    if (
        normal.x.shape != (8761, 12, 1)
        or len(data.development_pressure_m) != int(split["development_rows"])
        or int(config["shift_null"]["offset_count"])
        != int(split["development_rows"]) - 1
        or config["shift_null"]["offsets_inclusive"]
        != [1, int(split["development_rows"]) - 1]
    ):
        raise ValueError("BATADAL calibrated-fusion source shape changed")
    fit = slice(*split["normal_fit_rows"])
    tail_reference = slice(*split["tail_reference_rows"])
    aggregate_calibration = slice(*split["aggregate_threshold_rows"])
    if (
        fit != slice(0, 7008)
        or tail_reference != slice(7008, 7884)
        or aggregate_calibration != slice(7884, 8761)
    ):
        raise ValueError("BATADAL disjoint calibration split changed")

    parent_reproduced = run_batadal_pressure_suitability(data, parent_config)
    parent_check = verify_parent_reproduction(
        parent_reproduced, retained_parent, config
    )
    pressure = normal.x[:, :, 0].astype(np.float64)
    centers, scales = fit_hourly_robust_detector(
        pressure[fit], normal.timestamps[fit]
    )
    normal_scores = hourly_local_scores(
        pressure, normal.timestamps, centers, scales
    )
    development_scores = hourly_local_scores(
        data.development_pressure_m,
        data.development_timestamps,
        centers,
        scales,
    )
    reference_scores = normal_scores[tail_reference]
    calibration_scores = normal_scores[aggregate_calibration]
    if (
        len(reference_scores) != int(split["tail_reference_count"])
        or len(calibration_scores) != int(split["aggregate_threshold_count"])
    ):
        raise ValueError("BATADAL disjoint calibration counts changed")
    calibration_pvalues = add_one_upper_tail_pvalues(
        reference_scores, calibration_scores
    )
    development_pvalues = add_one_upper_tail_pvalues(
        reference_scores, development_scores
    )
    graph_subset = exact_graph_kcenter_subset(
        sensor_to_network_distances(data),
        int(config["reporting"]["reports_per_hour_k4"]),
    )
    panels = {
        fusion: _fusion_panel(
            fusion,
            calibration_pvalues,
            development_pvalues,
            data,
            config,
            graph_subset,
        )
        for fusion in FUSION_NAMES
    }
    primary = panels[config["fusions"]["primary"]]
    gate = evaluate_rootcause_gate(primary, config)
    gap_matrix = np.asarray(
        [
            panels[fusion]["oracle"]["shift_diagnostic"][
                "gap_by_common_offset"
            ]
            for fusion in FUSION_NAMES
        ],
        dtype=np.float64,
    )
    maximum_gap = np.max(gap_matrix, axis=0)
    familywise_p = float(
        (1 + np.sum(maximum_gap[1:] >= maximum_gap[0])) / len(maximum_gap)
    )
    return {
        "schema": RESULT_SCHEMA,
        "source_scope": "dataset03_disjoint_normal_calibration_and_consumed_dataset04_only",
        "parent_reproduction": parent_check,
        "split": split,
        "tail_mapping": {
            **config["tail_mapping"],
            "observed_p_support": [
                float(np.min(development_pvalues)),
                float(np.max(development_pvalues)),
            ],
            "interpretation": "empirical_tail_rank_p_like_not_temporally_valid_conformal_pvalue",
        },
        "node_tail_diagnostics": _node_tail_diagnostics(
            reference_scores, calibration_scores, calibration_pvalues
        ),
        "graph_kcenter_subset": list(graph_subset),
        "graph_kcenter_node_ids": [normal.node_ids[index] for index in graph_subset],
        "fusions": panels,
        "two_fusion_shift_sensitivity": {
            "not_an_advancement_gate": True,
            "maximum_observed_gap": float(maximum_gap[0]),
            "familywise_add_one_p_value": familywise_p,
        },
        "gate": gate,
        "boundaries": config["boundaries"],
    }
