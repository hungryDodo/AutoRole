"""Root-cause audit for BattLeDIM data, task, and detection-window semantics."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml

from autorole.data.battledim import BattLeDIMData, LeakEvent
from autorole.data.battledim_matched_detection import (
    calibrated_detection_arm,
    causal_rolling_tail_scores,
    round_robin_mask,
)
from autorole.data.battledim_ordered_graph import exact_top_k_mask
from autorole.data.battledim_reporting_opportunity import causal_seasonal_innovations


SCHEMA = "autorole.battledim-task-semantics-root-cause.v1"
ARMS = (
    "ideal_collision_free_ordered_top4",
    "fit_detection_static_k4",
    "topology_k_center_static_k4",
    "topology_k_median_static_k4",
    "deterministic_round_robin_k4",
)
FIT_IDS = ("p257", "p232", "p461", "p673", "p427", "p628", "p538", "p866")
VALIDATION_IDS = ("p31", "p654", "p183", "p810", "p158", "p369")


def _validate_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM task-semantics schema is unsupported")
    source = value.get("source")
    if source != {
        "dataset_id": "battledim",
        "pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
        "leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
        "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
        "parent_config": "configs/tasks/battledim_matched_detection_pilot.yaml",
        "parent_config_sha256": "20b15b224e960d890a6563f683bba493d9f572ec4e66064d79ccf53addebdb64",
        "parent_evidence_id": "autorole-p1r-battledim-matched-detection-v1-20260902",
        "parent_result": "outputs/p1r_battledim/battledim_matched_detection_pilot_v1.json",
        "parent_result_sha256": "140977437a867a2d5d9e95143018a408b822b4258b59c909e345f467c70adc00",
    }:
        raise ValueError("BattLeDIM task-semantics source identity changed")
    if value.get("split") != {
        "ordering": "ten_percent_onset_then_pipe_id",
        "fit_event_ids": list(FIT_IDS),
        "validation_event_ids": list(VALIDATION_IDS),
        "evaluation_2019_opened": False,
    }:
        raise ValueError("BattLeDIM task-semantics split changed")
    if value.get("frozen_recomputation") != {
        "season_steps": 2016,
        "innovation_alpha": 0.01,
        "minimum_scale_m": 0.01,
        "selected_history_steps": 2016,
        "reports_per_step": 4,
        "pre_start_false_alarm_steps": 72,
        "post_ten_percent_detection_steps": 72,
        "arm_roster": list(ARMS),
    }:
        raise ValueError("BattLeDIM frozen recomputation changed")
    if value.get("structure_audit") != {
        "weekly_residual_lag_steps": 2016,
        "residual_correlation_scope": "all_2018_rows_after_lag",
        "pca_scope": "completely_leak_free_rows_after_lag",
        "pca_cumulative_components": [1, 4, 8],
        "event_overlap_rule": "half_open_positive_rate_intervals",
    }:
        raise ValueError("BattLeDIM structure audit changed")
    metric = value.get("metric_audit")
    if metric != {
        "old_detection_anchor": "ten_percent_onset",
        "diagnostic_anchor": "first_positive_leak_rate",
        "diagnostic_stop": "ten_percent_onset_plus_72_steps",
        "pre_ten_percent_alarm_count": "per_step_any_selected_score_at_or_above_parent_threshold",
        "official_delay_reference": "leak_start_time",
        "official_scoring_source": "https://github.com/KIOS-Research/BattLeDIM",
        "official_challenge_source": "https://battledim.ucy.ac.cy/",
        "diagnostic_start_window_is_not_a_corrected_online_evaluator": True,
    }:
        raise ValueError("BattLeDIM metric audit changed")
    if value.get("action_space_ceiling") != {
        "selector": "per_validation_event_post_outcome_exhaustive_k4",
        "score": "frozen_local_empirical_tail_score",
        "thresholds": "one_fit_false_alarm_calibration_per_subset",
        "window": "old_ten_percent_onset_72_steps",
        "combinations": 40920,
        "legal_or_deployable": False,
    }:
        raise ValueError("BattLeDIM action-space ceiling changed")
    if value.get("decision") != {
        "result": "REWORK_CONTINUOUS_MULTI_EVENT_TASK_BEFORE_MODEL_SELECTION",
        "next_evaluator": "chronological_multi_alarm_start_based_delay_false_alarms_per_year",
        "preserve_old_mechanism_rejection": True,
        "keep_2019_closed": True,
    }:
        raise ValueError("BattLeDIM task-semantics decision changed")
    if value.get("boundaries") != {
        "development_2018_only": True,
        "validation_already_consumed": True,
        "evaluation_2019_opened": False,
        "no_new_model_selected": True,
        "no_training_or_learner": True,
        "no_simulator_firmware_radio_energy_or_hardware": True,
        "nominal_hydraulic_graph_is_not_a_radio_graph": True,
        "illegal_action_oracle_is_diagnostic_only": True,
    }:
        raise ValueError("BattLeDIM task-semantics boundaries changed")
    if value.get("output_json") != (
        "outputs/p1r_battledim/battledim_task_semantics_root_cause_v1.json"
    ):
        raise ValueError("BattLeDIM task-semantics output changed")
    return value


def load_task_semantics_config_text(text: str) -> dict[str, Any]:
    return _validate_config(yaml.safe_load(text))


def load_task_semantics_config(path: str | Path) -> dict[str, Any]:
    return load_task_semantics_config_text(Path(path).read_text(encoding="utf-8"))


def _ordered_events(data: BattLeDIMData) -> tuple[LeakEvent, ...]:
    return tuple(sorted(data.leak_events, key=lambda event: (event.ten_percent_step, event.pipe_id)))


def summarize_leak_structure(data: BattLeDIMData) -> dict[str, Any]:
    events = _ordered_events(data)
    if tuple(event.pipe_id for event in events) != (*FIT_IDS, *VALIDATION_IDS):
        raise ValueError("BattLeDIM event roster changed")
    active = np.sum(np.asarray(data.leak_rates) > 0.0, axis=1)
    unique, counts = np.unique(active, return_counts=True)
    event_rows = []
    overlap_counts = []
    for event in events:
        overlaps = sum(
            other.pipe_id != event.pipe_id
            and event.start_step < other.end_step_exclusive
            and other.start_step < event.end_step_exclusive
            for other in events
        )
        overlap_counts.append(overlaps)
        event_rows.append(
            {
                "pipe_id": event.pipe_id,
                "onset": event.onset,
                "start_step": event.start_step,
                "ten_percent_step": event.ten_percent_step,
                "ramp_steps_to_ten_percent": event.ten_percent_step - event.start_step,
                "peak_step": event.peak_step,
                "end_step_exclusive": event.end_step_exclusive,
                "overlapping_other_events": overlaps,
            }
        )
    train = np.asarray(data.sensors.split.train, dtype=np.int64)
    validation = np.asarray(data.sensors.split.val, dtype=np.int64)
    return {
        "steps": int(len(active)),
        "pressure_nodes": int(data.sensors.x.shape[1]),
        "leak_events": len(events),
        "active_leak_count_histogram": {str(int(key)): int(count) for key, count in zip(unique, counts)},
        "completely_leak_free_steps": int(np.sum(active == 0)),
        "completely_leak_free_fraction": float(np.mean(active == 0)),
        "fit_partition_clean_fraction": float(np.mean(active[train] == 0)),
        "validation_partition_clean_fraction": float(np.mean(active[validation] == 0)),
        "minimum_overlapping_other_events": int(min(overlap_counts)),
        "all_events_overlap_at_least_two_others": bool(min(overlap_counts) >= 2),
        "events": event_rows,
    }


def summarize_residual_structure(
    pressure: np.ndarray, leak_rates: np.ndarray, *, lag_steps: int
) -> dict[str, Any]:
    values = np.asarray(pressure, dtype=np.float64)
    rates = np.asarray(leak_rates, dtype=np.float64)
    if (
        values.ndim != 2
        or rates.ndim != 2
        or len(values) != len(rates)
        or not 0 < lag_steps < len(values)
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(rates))
    ):
        raise ValueError("BattLeDIM residual-structure inputs are invalid")
    residual = values[lag_steps:] - values[:-lag_steps]
    correlation = np.corrcoef(residual, rowvar=False)
    off_diagonal = correlation[np.triu_indices(values.shape[1], 1)]
    clean = np.sum(rates[lag_steps:] > 0.0, axis=1) == 0
    clean_residual = residual[clean]
    if len(clean_residual) < 2 or not np.all(np.isfinite(off_diagonal)):
        raise ValueError("BattLeDIM residual structure lacks a finite clean baseline")
    centered = clean_residual - np.mean(clean_residual, axis=0)
    variance = np.linalg.svd(centered, full_matrices=False, compute_uv=False) ** 2
    explained = variance / np.sum(variance)
    return {
        "residual_rows": int(len(residual)),
        "clean_residual_rows": int(len(clean_residual)),
        "pairwise_correlation_median": float(np.median(off_diagonal)),
        "pairwise_correlation_p90": float(np.quantile(off_diagonal, 0.90)),
        "clean_pca_explained_variance": {
            "pc1": float(explained[0]),
            "first_4": float(np.sum(explained[:4])),
            "first_8": float(np.sum(explained[:8])),
        },
    }


def _fixed_mask(shape: tuple[int, int], subset: Iterable[int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[:, list(subset)] = True
    return mask


def _score_steps(events: Iterable[LeakEvent], pre_steps: int, post_steps: int) -> np.ndarray:
    requested: set[int] = set()
    for event in events:
        requested.update(range(event.start_step - pre_steps, event.ten_percent_step + post_steps))
    result = np.asarray(sorted(requested), dtype=np.int64)
    if result.size == 0 or result[0] < 0:
        raise ValueError("BattLeDIM task-semantics score window is invalid")
    return result


def _parent_arm(parent: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    if name == ARMS[0]:
        row = parent.get("candidate")
    else:
        row = parent.get("controls", {}).get(name)
    if not isinstance(row, Mapping) or row.get("arm") != name:
        raise ValueError(f"BattLeDIM parent arm changed: {name}")
    return row


def _assert_parent_match(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    exact_fields = (
        "validation_detection_delay_steps",
        "validation_detection_failures",
        "validation_false_alarms",
        "validation_false_alarm_denominator",
    )
    float_fields = (
        "threshold",
        "validation_false_alarm_rate",
        "validation_mean_censored_detection_delay_steps",
    )
    if any(actual[field] != expected[field] for field in exact_fields) or any(
        not np.isclose(actual[field], expected[field], rtol=0.0, atol=1e-12)
        for field in float_fields
    ):
        raise ValueError("BattLeDIM parent matched-detection result did not recompute")


def diagnostic_start_window(
    scores: np.ndarray,
    mask: np.ndarray,
    events: Iterable[LeakEvent],
    *,
    threshold: float,
    post_ten_percent_steps: int,
) -> dict[str, Any]:
    rows = []
    for event in events:
        stop = event.ten_percent_step + post_ten_percent_steps
        statistic = np.max(
            np.where(mask[event.start_step:stop], scores[event.start_step:stop], -np.inf), axis=1
        )
        hits = statistic >= threshold
        found = np.flatnonzero(hits)
        delay = int(found[0]) if found.size else int(len(hits) + 1)
        ramp = event.ten_percent_step - event.start_step
        rows.append(
            {
                "pipe_id": event.pipe_id,
                "ramp_steps_to_ten_percent": ramp,
                "first_alarm_delay_from_start_steps": delay,
                "first_alarm_offset_from_ten_percent_steps": delay - ramp if found.size else None,
                "alarm_steps_before_ten_percent": int(np.sum(hits[:ramp])),
                "detected_in_diagnostic_window": bool(found.size),
            }
        )
    return {
        "event_rows": rows,
        "mean_first_alarm_delay_from_start_steps": float(
            np.mean([row["first_alarm_delay_from_start_steps"] for row in rows])
        ),
        "total_alarm_steps_before_ten_percent": int(
            sum(row["alarm_steps_before_ten_percent"] for row in rows)
        ),
    }


def exhaustive_eventwise_k4_ceiling(
    scores: np.ndarray,
    fit_events: Iterable[LeakEvent],
    validation_events: Iterable[LeakEvent],
    *,
    pre_steps: int,
    post_steps: int,
    target_false_alarm_rate: float,
    batch_size: int = 512,
) -> dict[str, Any]:
    fit = tuple(fit_events)
    validation = tuple(validation_events)
    nodes = scores.shape[1]
    pre = np.asarray([scores[event.start_step - pre_steps : event.start_step] for event in fit])
    post = np.asarray(
        [scores[event.ten_percent_step : event.ten_percent_step + post_steps] for event in validation]
    )
    null = pre.reshape(-1, nodes)
    subsets = list(combinations(range(nodes), 4))
    best_delays = np.full(len(validation), post_steps + 1, dtype=np.int64)
    best_subsets: list[tuple[int, ...] | None] = [None] * len(validation)
    for offset in range(0, len(subsets), batch_size):
        batch_tuples = subsets[offset : offset + batch_size]
        batch = np.asarray(batch_tuples, dtype=np.int16)
        thresholds = np.quantile(
            np.max(null[:, batch], axis=2),
            1.0 - target_false_alarm_rate,
            axis=0,
            method="higher",
        )
        statistic = np.max(post[:, :, batch], axis=3)
        hits = statistic >= thresholds[None, None, :]
        observed = np.any(hits, axis=1)
        delays = np.where(observed, np.argmax(hits, axis=1), post_steps + 1)
        for event_index in range(len(validation)):
            choice = int(np.argmin(delays[event_index]))
            if delays[event_index, choice] < best_delays[event_index]:
                best_delays[event_index] = int(delays[event_index, choice])
                best_subsets[event_index] = batch_tuples[choice]
    return {
        "combinations": len(subsets),
        "validation_event_ids": [event.pipe_id for event in validation],
        "best_detection_delay_steps": best_delays.tolist(),
        "mean_censored_detection_delay_steps": float(np.mean(best_delays)),
        "best_post_outcome_subsets": [list(value) if value is not None else None for value in best_subsets],
        "legal_or_deployable": False,
    }


def run_task_semantics_audit(
    data: BattLeDIMData, config: Mapping[str, Any], parent: Mapping[str, Any]
) -> dict[str, Any]:
    if parent.get("schema") != "autorole.battledim-matched-detection-result.v1" or parent.get(
        "gate", {}
    ).get("decision") != "CLOSE_BATTLEDIM_CURRENT_LOCAL_SCORE_REPORTING_FAMILY":
        raise ValueError("BattLeDIM parent result identity or decision changed")
    events = _ordered_events(data)
    fit, validation = events[:8], events[8:]
    frozen = config["frozen_recomputation"]
    steps = _score_steps(
        events,
        int(frozen["pre_start_false_alarm_steps"]),
        int(frozen["post_ten_percent_detection_steps"]),
    )
    innovation = causal_seasonal_innovations(
        data.sensors.x[:, :, 0],
        season_steps=int(frozen["season_steps"]),
        fit_stop=validation[0].ten_percent_step,
        alpha=float(frozen["innovation_alpha"]),
        minimum_scale=float(frozen["minimum_scale_m"]),
    )
    scores = causal_rolling_tail_scores(
        innovation,
        steps=steps,
        history_steps=int(frozen["selected_history_steps"]),
        earliest_history_step=int(frozen["season_steps"]),
    )
    k = int(frozen["reports_per_step"])
    masks = {ARMS[0]: exact_top_k_mask(scores, k)}
    for name in ARMS[1:]:
        row = _parent_arm(parent, name)
        masks[name] = (
            round_robin_mask(scores.shape, k)
            if row.get("subset") is None
            else _fixed_mask(scores.shape, row["subset"])
        )
    arm_rows: dict[str, Any] = {}
    for name in ARMS:
        parent_row = _parent_arm(parent, name)
        recomputed = calibrated_detection_arm(
            name,
            scores,
            masks[name],
            fit,
            validation,
            pre_steps=int(frozen["pre_start_false_alarm_steps"]),
            post_steps=int(frozen["post_ten_percent_detection_steps"]),
            target_false_alarm_rate=0.05,
        )
        _assert_parent_match(recomputed, parent_row)
        arm_rows[name] = {
            "old_ten_percent_window": {
                "validation_detection_delay_steps": recomputed["validation_detection_delay_steps"],
                "mean_censored_detection_delay_steps": recomputed[
                    "validation_mean_censored_detection_delay_steps"
                ],
                "validation_false_alarm_rate": recomputed["validation_false_alarm_rate"],
            },
            "diagnostic_start_window": diagnostic_start_window(
                scores,
                masks[name],
                validation,
                threshold=float(parent_row["threshold"]),
                post_ten_percent_steps=int(frozen["post_ten_percent_detection_steps"]),
            ),
        }
    oracle = exhaustive_eventwise_k4_ceiling(
        scores,
        fit,
        validation,
        pre_steps=int(frozen["pre_start_false_alarm_steps"]),
        post_steps=int(frozen["post_ten_percent_detection_steps"]),
        target_false_alarm_rate=0.05,
    )
    reference = np.asarray(
        arm_rows["fit_detection_static_k4"]["old_ten_percent_window"][
            "validation_detection_delay_steps"
        ],
        dtype=np.float64,
    )
    oracle_delays = np.asarray(oracle["best_detection_delay_steps"], dtype=np.float64)
    gains = np.zeros_like(reference)
    positive = reference > 0
    gains[positive] = 1.0 - oracle_delays[positive] / reference[positive]
    oracle["gain_over_fit_static"] = float(1.0 - np.mean(oracle_delays) / np.mean(reference))
    oracle["event_gains_over_fit_static"] = gains.tolist()
    oracle["events_at_or_above_15_percent_gain"] = int(np.sum(gains >= 0.15))
    structure = summarize_leak_structure(data)
    residual = summarize_residual_structure(
        data.sensors.x[:, :, 0],
        data.leak_rates,
        lag_steps=int(config["structure_audit"]["weekly_residual_lag_steps"]),
    )
    return {
        "schema": "autorole.battledim-task-semantics-root-cause-result.v1",
        "decision": config["decision"]["result"],
        "source_scope": "2018_development_only_2019_unopened",
        "parent_result_exact_recomputation": True,
        "data_and_event_structure": structure,
        "weekly_residual_structure": residual,
        "arm_metric_comparison": arm_rows,
        "illegal_action_space_ceiling": oracle,
        "root_cause": {
            "old_metric_starts_after_long_incipient_ramps": bool(
                max(row["ramp_steps_to_ten_percent"] for row in structure["events"]) > 72
            ),
            "naive_start_rewindow_has_repeated_pre_ten_percent_alarms": bool(
                sum(
                    row["diagnostic_start_window"]["total_alarm_steps_before_ten_percent"]
                    for row in arm_rows.values()
                )
                > 0
            ),
            "validation_has_no_completely_leak_free_rows": (
                structure["validation_partition_clean_fraction"] == 0.0
            ),
            "events_are_persistent_and_overlapping": structure[
                "all_events_overlap_at_least_two_others"
            ],
            "pressure_weekly_residual_is_strongly_common_mode": residual[
                "pairwise_correlation_median"
            ]
            > 0.8,
            "old_dynamic_mechanism_remains_rejected": True,
            "action_space_opportunity_is_heterogeneous_not_a_legal_solution": (
                oracle["events_at_or_above_15_percent_gain"] < len(validation)
            ),
        },
        "interpretation": {
            "task_reframe": (
                "incremental_multi_leak_alarm_and_localization_under_persistent_existing_leaks"
            ),
            "why_naive_rewindow_is_invalid": (
                "A per-step threshold accumulates many alarms over multi-thousand-step ramps; "
                "event-window first-hit scoring cannot label or match a chronological alarm stream."
            ),
            "required_next_step": (
                "Freeze one chronological multi-alarm evaluator from true start times with "
                "alarm-event matching, false alarms per year, misses, start-based delay and localization."
            ),
            "parallel_mechanism_rule": (
                "Only after task repair, cross selectors and decoders on the same stream, cut and budget."
            ),
        },
        "research_basis": {
            "official_scoring": config["metric_audit"]["official_scoring_source"],
            "official_challenge": config["metric_audit"]["official_challenge_source"],
            "official_delay_definition": "detection_time_minus_leak_start_time",
        },
        "boundaries": config["boundaries"],
    }


__all__ = [
    "ARMS",
    "FIT_IDS",
    "VALIDATION_IDS",
    "diagnostic_start_window",
    "exhaustive_eventwise_k4_ceiling",
    "load_task_semantics_config",
    "load_task_semantics_config_text",
    "run_task_semantics_audit",
    "summarize_leak_structure",
    "summarize_residual_structure",
]
