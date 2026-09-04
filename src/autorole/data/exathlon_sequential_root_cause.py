"""Parallel sequential-mechanism root-cause matrix for Exathlon CPU contention."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from autorole.data.exathlon import ExathlonCase, ExathlonData
from autorole.data.exathlon_cpu_contention import _lift, representation_scores
from autorole.data.exathlon_robust_quantile import _evaluate_case, _quantiles
from autorole.data.exathlon_robust_quantile_calibration import (
    CalibrationTrace,
    _higher_quantile,
    legal_calibration_trace,
)
from autorole.data.exathlon_system_calibration import (
    _extended_aggregate,
    _node_false_positive_counts,
    new_calibration_trace,
)

SCHEMA = "autorole.exathlon-sequential-root-cause-development.v1"
CASE_IDS = (
    "app3_cpu81_crash",
    "app5_cpu82_delay",
    "app8_cpu77_multi",
    "app9_cpu78_multi",
    "app10_cpu79_multi",
    "app1_cpu80_multi",
)
DEVELOPMENT_IDS = CASE_IDS[:2]
DIAGNOSTIC_IDS = CASE_IDS[2:]
REFERENCE_IDS = (
    "retained_ewma_system_stochastic",
    "retained_ewma_system_rolling",
    "retained_ewma_mean_coverage",
)

def validate_exathlon_sequential_config(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the compact experiment specification without creating an approval layer."""

    config = dict(value)
    if config.get("schema") != SCHEMA:
        raise ValueError("Exathlon sequential root-cause schema changed")
    cases = tuple(config.get("cases", ()))
    if tuple(row.get("case_id") for row in cases) != CASE_IDS:
        raise ValueError("Exathlon sequential root-cause case roster changed")
    if tuple(row.get("split") for row in cases) != (
        "development",
        "development",
        *("consumed_transfer_diagnostic" for _ in DIAGNOSTIC_IDS),
    ):
        raise ValueError("Exathlon sequential root-cause split roster changed")
    references = tuple(config.get("references", ()))
    if tuple(row.get("arm_id") for row in references) != REFERENCE_IDS:
        raise ValueError("Exathlon sequential reference roster changed")
    parallel = config.get("parallel_mechanisms", {})
    if tuple(map(float, parallel["reset_page"]["threshold_grid"])) != (6.0, 8.0, 10.0, 12.0):
        raise ValueError("Exathlon reset-Page grid changed")
    if tuple(map(int, parallel["bounded_quantile"]["consecutive_update_cap_grid"])) != (
        8,
        16,
        24,
        28,
    ):
        raise ValueError("Exathlon bounded-quantile grid changed")
    rank = parallel["rank_e_cusum"]
    if tuple(map(float, rank["threshold_grid"])) != (10.0, 100.0, 1000.0, 10000.0):
        raise ValueError("Exathlon rank-e grid changed")
    if config["boundaries"]["all_six_trace_values_and_labels_are_consumed_development_data"] is not True:
        raise ValueError("Exathlon consumed-data boundary changed")
    return config


def load_exathlon_sequential_config(path: str | Path) -> dict[str, Any]:
    return load_exathlon_sequential_config_text(Path(path).read_text(encoding="utf-8"))


def load_exathlon_sequential_config_text(text: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError("Exathlon sequential config must be a mapping")
    return validate_exathlon_sequential_config(value)


def _first_step(commissioning_mask: np.ndarray) -> int:
    mask = np.asarray(commissioning_mask, dtype=bool)
    if mask.ndim != 1 or np.all(mask):
        raise ValueError("Exathlon commissioning mask is invalid")
    first = int(np.flatnonzero(~mask)[0])
    if not np.all(mask[:first]) or np.any(mask[first:]):
        raise ValueError("Exathlon commissioning mask must be one prefix")
    return first


def _page_trace(
    scores: np.ndarray,
    commissioning_mask: np.ndarray,
    *,
    threshold: float,
    reset_after_alarm: bool,
    name: str,
) -> tuple[CalibrationTrace, dict[str, Any]]:
    """Run a repeated Page statistic from a clean evaluation-boundary reset."""

    values = np.asarray(scores, dtype=np.float64)
    first = _first_step(commissioning_mask)
    reference = _higher_quantile(values[:first], 0.99, axis=0)
    state = np.zeros(values.shape[1], dtype=np.float64)
    page = np.zeros_like(values)
    thresholds = np.full_like(values, np.nan)
    reset_count = 0
    contributing_nodes = np.zeros(values.shape[1], dtype=np.int64)
    for step in range(first, len(values)):
        state = np.maximum(0.0, state + values[step] - reference)
        page[step] = state
        thresholds[step] = threshold
        contributing_nodes += state > threshold
        if reset_after_alarm and float(np.max(state)) > threshold:
            state = np.zeros_like(state)
            reset_count += 1
    trace = CalibrationTrace(
        name,
        page,
        thresholds,
        page / threshold,
        len(values) - first,
        0,
        False,
    )
    return trace, {
        "reference_q99_by_node": reference.tolist(),
        "threshold": threshold,
        "reset_after_alarm": reset_after_alarm,
        "system_alarm_resets": reset_count,
        "per_node_threshold_crossings": contributing_nodes.tolist(),
        "evaluation_page_state_summary": _quantiles(page[first:]),
    }


def _bounded_quantile_trace(
    scores: np.ndarray,
    commissioning_mask: np.ndarray,
    *,
    cap: int,
    quantile: float,
    eta: float,
) -> tuple[CalibrationTrace, dict[str, Any]]:
    """Bound the influence of a single uninterrupted upper-tail run on threshold state."""

    values = np.asarray(scores, dtype=np.float64)
    first = _first_step(commissioning_mask)
    system = np.max(values, axis=1)
    log_threshold = float(np.log(_higher_quantile(system[:first], quantile)))
    thresholds = np.full_like(values, np.nan)
    normalized = np.zeros_like(values)
    run = updates = capped = longest = 0
    for step in range(first, len(values)):
        threshold = float(np.exp(log_threshold))
        thresholds[step] = threshold
        normalized[step] = values[step] / threshold
        if system[step] > threshold:
            run += 1
            longest = max(longest, run)
            if run <= cap:
                log_threshold += eta * quantile
                updates += 1
            else:
                capped += 1
        else:
            run = 0
            log_threshold += eta * (quantile - 1.0)
            updates += 1
    trace = CalibrationTrace(
        f"bounded_quantile_cap{cap}",
        values.copy(),
        thresholds,
        normalized,
        updates,
        capped,
        False,
    )
    return trace, {
        "consecutive_upward_update_cap": cap,
        "capped_updates": capped,
        "longest_upper_tail_run": longest,
        "final_system_threshold": float(thresholds[-1, 0]),
    }


def _rank_e_trace(
    scores: np.ndarray,
    commissioning_mask: np.ndarray,
    *,
    window: int,
    power: float,
    threshold: float,
) -> tuple[CalibrationTrace, dict[str, Any]]:
    """Run a literature-inspired empirical-rank power-martingale CUSUM diagnostic."""

    values = np.asarray(scores, dtype=np.float64)
    first = _first_step(commissioning_mask)
    system = np.max(values, axis=1)
    history = list(map(float, system[:first]))
    state = 0.0
    output = np.zeros(len(values), dtype=np.float64)
    p_values = np.ones(len(values), dtype=np.float64)
    resets = 0
    for step in range(first, len(values)):
        prior = np.asarray(history[-window:], dtype=np.float64)
        p_value = float((1 + np.sum(prior >= system[step])) / (len(prior) + 1))
        increment = float(np.log(power) + (power - 1.0) * np.log(p_value))
        state = max(0.0, state + increment)
        output[step] = float(np.exp(min(state, 700.0)) / threshold)
        p_values[step] = p_value
        if output[step] > 1.0:
            state = 0.0
            resets += 1
        history.append(float(system[step]))
    node_output = np.broadcast_to(output[:, None], values.shape).copy()
    thresholds = np.ones_like(node_output)
    thresholds[:first] = np.nan
    trace = CalibrationTrace(
        f"rank_e_power{power:g}_threshold{threshold:g}",
        node_output.copy(),
        thresholds,
        node_output,
        len(values) - first,
        0,
        False,
    )
    return trace, {
        "rolling_window_observations": window,
        "power": power,
        "threshold": threshold,
        "system_alarm_resets": resets,
        "evaluation_p_value_summary": _quantiles(p_values[first:]),
        "valid_e_process_or_arl_guarantee_claimed": False,
    }


def _reference_traces(
    scores: np.ndarray,
    commissioning_mask: np.ndarray,
    config: Mapping[str, Any],
) -> dict[str, CalibrationTrace]:
    parameters = config["reference_parameters"]
    wrapped = {"calibration": parameters}
    return {
        REFERENCE_IDS[0]: new_calibration_trace(
            scores, commissioning_mask, "stochastic_system_max_q99_eta005", wrapped
        ),
        REFERENCE_IDS[1]: new_calibration_trace(
            scores, commissioning_mask, "rolling_system_max_512_q99", wrapped
        ),
        REFERENCE_IDS[2]: legal_calibration_trace(
            scores,
            commissioning_mask,
            "battledim_frozen_stochastic_global_q99_eta005_p1",
            wrapped,
        ),
    }


def _row(
    case: ExathlonCase,
    trace: CalibrationTrace,
    *,
    arm_id: str,
    family: str,
    representation: str,
    split: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    row, blocks = _evaluate_case(case, trace)
    node_false, node_healthy = _node_false_positive_counts(case, trace)
    prevalence = float(np.sum(case.target_mask) / np.sum(case.evaluation_mask))
    row.update(
        arm_id=arm_id,
        family=family,
        representation=representation,
        split=split,
        class_prevalence=prevalence,
        normalized_auprc_lift=_lift(row["system_auprc"], prevalence),
        node_false_positive_observations=node_false,
        healthy_node_observations=node_healthy,
        node_false_positive_rate=float(node_false / node_healthy),
    )
    for block in blocks:
        block.update(arm_id=arm_id, family=family, representation=representation, split=split)
    return row, blocks


def _aggregate_rows(arm_id: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    aggregate = _extended_aggregate(
        str(rows[0]["representation"]), str(rows[0]["mechanism"]), rows
    )
    aggregate.update(arm_id=arm_id, family=str(rows[0]["family"]))
    return aggregate


def _select_page(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]
) -> dict[str, Any]:
    rules = config["selection"]
    reference = {
        row["case_id"]: row
        for row in rows
        if row["arm_id"] == REFERENCE_IDS[0] and row["case_id"] in DEVELOPMENT_IDS
    }
    candidates = []
    for threshold in map(float, config["parallel_mechanisms"]["reset_page"]["threshold_grid"]):
        arm_id = f"fast_reset_page_h{threshold:g}"
        selected = [
            row
            for row in rows
            if row["arm_id"] == arm_id and row["case_id"] in DEVELOPMENT_IDS
        ]
        aggregate = _aggregate_rows(arm_id, selected)
        checks = {
            "each_case_system_fpr": all(
                row["false_positive_observation_rate"]
                <= rules["maximum_each_case_system_fpr"]
                for row in selected
            ),
            "pooled_system_fpr": aggregate["pooled_false_positive_observation_rate"]
            <= rules["maximum_pooled_system_fpr"],
            "interval_recall": aggregate["interval_recall"]
            >= rules["minimum_interval_recall"],
            "delay_noninferior": all(
                row["mean_censored_detection_delay_seconds"]
                <= reference[str(row["case_id"])]["mean_censored_detection_delay_seconds"]
                for row in selected
            ),
        }
        candidates.append(
            {
                "arm_id": arm_id,
                "threshold": threshold,
                "checks": checks,
                "qualified": bool(all(checks.values())),
                "mean_case_system_auprc": aggregate["mean_case_system_auprc"],
                "pooled_system_fpr": aggregate["pooled_false_positive_observation_rate"],
                "mean_detection_delay_seconds": aggregate[
                    "mean_censored_detection_delay_seconds"
                ],
            }
        )
    qualified = [row for row in candidates if row["qualified"]]
    ranked = sorted(
        qualified,
        key=lambda row: (
            -row["mean_case_system_auprc"],
            row["pooled_system_fpr"],
            row["threshold"],
        ),
    )
    return {"selected": ranked[0] if ranked else None, "candidate_rows": candidates}


def _transfer_diagnostic(
    rows: Sequence[Mapping[str, Any]], selected_arm: str, config: Mapping[str, Any]
) -> dict[str, Any]:
    by_key = {(row["arm_id"], row["case_id"]): row for row in rows}
    comparisons = []
    for case_id in DIAGNOSTIC_IDS:
        candidate = by_key[selected_arm, case_id]
        checks = {}
        for reference_id in REFERENCE_IDS:
            reference = by_key[reference_id, case_id]
            checks[reference_id] = {
                "auprc_noninferior": candidate["system_auprc"] >= reference["system_auprc"],
                "system_fpr_noninferior": candidate["false_positive_observation_rate"]
                <= reference["false_positive_observation_rate"],
                "delay_noninferior": candidate["mean_censored_detection_delay_seconds"]
                <= reference["mean_censored_detection_delay_seconds"],
            }
        comparisons.append(
            {
                "case_id": case_id,
                "reference_checks": checks,
                "whole_case_win": all(all(item.values()) for item in checks.values()),
            }
        )
    candidate_rows = [
        by_key[selected_arm, case_id] for case_id in DIAGNOSTIC_IDS
    ]
    candidate_aggregate = _aggregate_rows(selected_arm, candidate_rows)
    aggregate_checks = {}
    for reference_id in REFERENCE_IDS:
        reference = _aggregate_rows(
            reference_id, [by_key[reference_id, case_id] for case_id in DIAGNOSTIC_IDS]
        )
        gain = (
            candidate_aggregate["mean_case_system_auprc"]
            - reference["mean_case_system_auprc"]
        ) / reference["mean_case_system_auprc"]
        aggregate_checks[reference_id] = {
            "relative_auprc_gain": gain,
            "auprc_gain_pass": gain
            >= config["selection"]["minimum_aggregate_auprc_gain_over_each_reference"],
            "system_fpr_noninferior": candidate_aggregate[
                "pooled_false_positive_observation_rate"
            ]
            <= reference["pooled_false_positive_observation_rate"],
            "delay_noninferior": candidate_aggregate[
                "mean_censored_detection_delay_seconds"
            ]
            <= reference["mean_censored_detection_delay_seconds"],
        }
    wins = sum(row["whole_case_win"] for row in comparisons)
    supported = bool(
        wins >= config["selection"]["consumed_transfer_minimum_whole_case_wins"]
        and all(all(v for k, v in checks.items() if k != "relative_auprc_gain") for checks in aggregate_checks.values())
    )
    return {
        "selected_arm": selected_arm,
        "case_comparisons": comparisons,
        "whole_case_wins": wins,
        "candidate_aggregate": candidate_aggregate,
        "aggregate_reference_checks": aggregate_checks,
        "mechanism_supported_on_consumed_values": supported,
        "confirmation_claim_allowed": False,
    }


def run_exathlon_sequential_root_cause(
    data: ExathlonData, config: Mapping[str, Any]
) -> dict[str, Any]:
    config = validate_exathlon_sequential_config(config)
    if tuple(case.case_id for case in data.cases) != CASE_IDS:
        raise ValueError("Exathlon sequential root-cause data roster changed")
    rows: list[dict[str, Any]] = []
    blocks: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    page_grid = tuple(map(float, config["parallel_mechanisms"]["reset_page"]["threshold_grid"]))
    cap_cfg = config["parallel_mechanisms"]["bounded_quantile"]
    rank_cfg = config["parallel_mechanisms"]["rank_e_cusum"]
    for case, case_cfg in zip(data.cases, config["cases"], strict=True):
        split = str(case_cfg["split"])
        slow, slow_fit = representation_scores(case, "causal_ewma_low_idle_alpha010")
        fast, fast_fit = representation_scores(case, "one_sided_low_idle_level")
        for arm_id, trace in _reference_traces(slow, case.commissioning_mask, config).items():
            row, row_blocks = _row(
                case,
                trace,
                arm_id=arm_id,
                family="retained_reference",
                representation="causal_ewma_low_idle_alpha010",
                split=split,
            )
            rows.append(row)
            blocks.extend(row_blocks)
        for threshold in page_grid:
            arm_id = f"fast_reset_page_h{threshold:g}"
            trace, metadata = _page_trace(
                fast,
                case.commissioning_mask,
                threshold=threshold,
                reset_after_alarm=True,
                name=arm_id,
            )
            row, row_blocks = _row(
                case,
                trace,
                arm_id=arm_id,
                family="reset_page_grid",
                representation="one_sided_low_idle_level",
                split=split,
            )
            rows.append(row)
            blocks.extend(row_blocks)
            diagnostics.append({"case_id": case.case_id, "arm_id": arm_id, **metadata})
        for cap in map(int, cap_cfg["consecutive_update_cap_grid"]):
            arm_id = f"bounded_quantile_cap{cap}"
            trace, metadata = _bounded_quantile_trace(
                slow,
                case.commissioning_mask,
                cap=cap,
                quantile=float(cap_cfg["quantile"]),
                eta=float(cap_cfg["eta"]),
            )
            row, row_blocks = _row(
                case,
                trace,
                arm_id=arm_id,
                family="bounded_quantile_grid",
                representation="causal_ewma_low_idle_alpha010",
                split=split,
            )
            rows.append(row)
            blocks.extend(row_blocks)
            diagnostics.append({"case_id": case.case_id, "arm_id": arm_id, **metadata})
        for threshold in map(float, rank_cfg["threshold_grid"]):
            arm_id = f"rank_e_cusum_h{threshold:g}"
            trace, metadata = _rank_e_trace(
                slow,
                case.commissioning_mask,
                window=int(rank_cfg["rolling_window_observations"]),
                power=float(rank_cfg["power"]),
                threshold=threshold,
            )
            row, row_blocks = _row(
                case,
                trace,
                arm_id=arm_id,
                family="rank_e_cusum_grid",
                representation="causal_ewma_low_idle_alpha010",
                split=split,
            )
            rows.append(row)
            blocks.extend(row_blocks)
            diagnostics.append({"case_id": case.case_id, "arm_id": arm_id, **metadata})
        diagnostics.append(
            {
                "case_id": case.case_id,
                "arm_id": "representation_fit",
                "slow_fit": slow_fit,
                "fast_fit": fast_fit,
            }
        )
    page_selection = _select_page(rows, config)
    selected = page_selection["selected"]
    factorial_rows: list[dict[str, Any]] = []
    factorial_diagnostics: list[dict[str, Any]] = []
    if selected is not None:
        threshold = float(selected["threshold"])
        for case, case_cfg in zip(data.cases, config["cases"], strict=True):
            for representation in config["parallel_mechanisms"]["reset_page"][
                "factorial_representations"
            ]:
                scores = representation_scores(case, str(representation))[0]
                for reset in config["parallel_mechanisms"]["reset_page"][
                    "factorial_reset_values"
                ]:
                    arm_id = f"factorial_{'fast' if representation == 'one_sided_low_idle_level' else 'slow'}_{'reset' if reset else 'unreset'}_h{threshold:g}"
                    trace, metadata = _page_trace(
                        scores,
                        case.commissioning_mask,
                        threshold=threshold,
                        reset_after_alarm=bool(reset),
                        name=arm_id,
                    )
                    row, _ = _row(
                        case,
                        trace,
                        arm_id=arm_id,
                        family="page_root_cause_factorial",
                        representation=str(representation),
                        split=str(case_cfg["split"]),
                    )
                    factorial_rows.append(row)
                    factorial_diagnostics.append(
                        {"case_id": case.case_id, "arm_id": arm_id, **metadata}
                    )
    aggregate_rows = [
        _aggregate_rows(arm_id, [row for row in rows if row["arm_id"] == arm_id])
        for arm_id in dict.fromkeys(row["arm_id"] for row in rows)
    ]
    factorial_aggregates = [
        _aggregate_rows(
            arm_id, [row for row in factorial_rows if row["arm_id"] == arm_id]
        )
        for arm_id in dict.fromkeys(row["arm_id"] for row in factorial_rows)
    ]
    transfer = (
        _transfer_diagnostic(rows, str(selected["arm_id"]), config)
        if selected is not None
        else None
    )
    supported = bool(transfer and transfer["mechanism_supported_on_consumed_values"])
    decision = (
        "RESET_FAST_PAGE_SUPPORTED_ON_CONSUMED_VALUES__REQUIRE_FRESH_TASK_BOUNDARY"
        if supported
        else "NO_ROBUST_SEQUENTIAL_SUCCESSOR_ON_CONSUMED_VALUES__PIVOT_OR_REDESIGN"
    )
    return {
        "schema": "autorole.exathlon-sequential-root-cause-development-result.v1",
        "decision": decision,
        "page_selection": page_selection,
        "consumed_transfer_diagnostic": transfer,
        "case_rows": rows,
        "aggregate_rows": aggregate_rows,
        "time_block_rows": blocks,
        "mechanism_diagnostics": diagnostics,
        "page_factorial_rows": factorial_rows,
        "page_factorial_aggregates": factorial_aggregates,
        "page_factorial_diagnostics": factorial_diagnostics,
        "source_manifest": data.source_manifest,
        "boundaries": config["boundaries"],
    }


__all__ = [
    "CASE_IDS", "DEVELOPMENT_IDS", "DIAGNOSTIC_IDS", "REFERENCE_IDS",
    "load_exathlon_sequential_config", "load_exathlon_sequential_config_text",
    "run_exathlon_sequential_root_cause", "validate_exathlon_sequential_config",
]
