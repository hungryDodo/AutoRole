"""Matched-false-alarm BattLeDIM ordered-detection audit."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

from autorole.data.battledim import BattLeDIMData, LeakEvent
from autorole.data.battledim_ordered_graph import exact_top_k_mask
from autorole.data.battledim_reporting_opportunity import (
    _network_distances,
    _topology_subset,
    causal_seasonal_innovations,
    fit_report_threshold,
)


SCHEMA = "autorole.battledim-matched-detection-pilot.v1"
LEGAL_CONTROLS = (
    "fit_detection_static_k4",
    "topology_k_center_static_k4",
    "topology_k_median_static_k4",
    "deterministic_round_robin_k4",
)


def _validate_matched_detection_config(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM matched-detection schema is unsupported")
    if value.get("source") != {
        "dataset_id": "battledim",
        "pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
        "leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
        "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
        "parent_evidence_id": "autorole-p1r-battledim-ordered-graph-v1-20260902",
        "parent_result_sha256": "8bb5735889aceafb15f28e97d0371aa418ce52f04cb02eaef178e7cc9f44f0dd",
    }:
        raise ValueError("BattLeDIM matched-detection source identity changed")
    if value.get("split") != {
        "unit": "leak_identity_sorted_by_ten_percent_onset_before_windows",
        "fit_events": 8,
        "validation_events": 6,
        "evaluation_2019_opened": False,
    }:
        raise ValueError("BattLeDIM matched-detection split changed")
    if value.get("innovation") != {
        "season_steps": 2016,
        "alpha": 0.01,
        "minimum_scale_m": 0.01,
    }:
        raise ValueError("BattLeDIM matched-detection innovation changed")
    if value.get("local_score") != {
        "rule": "add_one_empirical_upper_tail_probability_current_excluded",
        "history_grid_steps": [288, 2016, 8064],
        "transform": "negative_log10",
        "fit_selection": "minimum_censored_delay_then_failures_then_shortest_history",
    }:
        raise ValueError("BattLeDIM matched-detection local score changed")
    if value.get("detection") != {
        "pre_start_false_alarm_steps": 72,
        "post_ten_percent_detection_steps": 72,
        "target_fit_false_alarm_rate": 0.05,
        "threshold_rule": "per_arm_fit_pre_start_higher_quantile",
        "failure_delay_steps": 73,
    }:
        raise ValueError("BattLeDIM matched-detection metric changed")
    if value.get("reporting") != {
        "reports_per_step": 4,
        "candidate": "ideal_collision_free_continuous_timer_top4",
        "payload": "sensor_id_and_local_tail_score",
        "stop_broadcasts_per_step": 1,
    }:
        raise ValueError("BattLeDIM matched-detection reporting changed")
    if tuple(value.get("controls", ())) != LEGAL_CONTROLS:
        raise ValueError("BattLeDIM matched-detection controls changed")
    if value.get("gate") != {
        "minimum_delay_gain": 0.15,
        "minimum_event_wins": 5,
        "maximum_event_cases": 6,
        "maximum_false_alarm_rate_excess": 0.01,
        "maximum_fit_false_alarm_rate": 0.06,
        "require_no_more_detection_failures": True,
        "required_payload_reports_per_step": 4,
        "minimum_positive_events_for_one_sequential_successor": 3,
    }:
        raise ValueError("BattLeDIM matched-detection gate changed")
    if value.get("output_json") != "outputs/p1r_battledim/battledim_matched_detection_pilot_v1.json":
        raise ValueError("BattLeDIM matched-detection output changed")
    return value


def load_matched_detection_config_text(text: str) -> dict[str, Any]:
    """Parse and validate one immutable UTF-8 configuration snapshot."""

    return _validate_matched_detection_config(yaml.safe_load(text))


def load_matched_detection_config(path: str | Path) -> dict[str, Any]:
    return load_matched_detection_config_text(Path(path).read_text(encoding="utf-8"))


def required_event_steps(
    events: Iterable[LeakEvent], *, pre_steps: int, post_steps: int
) -> np.ndarray:
    steps: set[int] = set()
    for event in events:
        steps.update(range(event.start_step - pre_steps, event.start_step))
        steps.update(range(event.ten_percent_step, event.ten_percent_step + post_steps))
    result = np.asarray(sorted(steps), dtype=np.int64)
    if result.size == 0 or result[0] < 0:
        raise ValueError("BattLeDIM detection windows are invalid")
    return result


def causal_rolling_tail_scores(
    innovations: np.ndarray,
    *,
    steps: np.ndarray,
    history_steps: int,
    earliest_history_step: int,
) -> np.ndarray:
    """Compute local add-one empirical upper-tail scores with current excluded."""

    values = np.asarray(innovations, dtype=np.float64)
    requested = np.asarray(steps, dtype=np.int64)
    if (
        values.ndim != 2
        or not np.all(np.isfinite(values))
        or requested.ndim != 1
        or requested.size == 0
        or not np.all(requested[1:] > requested[:-1])
        or requested[0] <= earliest_history_step
        or history_steps < 1
    ):
        raise ValueError("rolling-tail score inputs are invalid")
    result = np.zeros_like(values)
    for step in requested:
        start = max(earliest_history_step, int(step) - history_steps)
        history = values[start:int(step)]
        if len(history) == 0:
            raise ValueError("rolling-tail score lacks causal history")
        tail = (1.0 + np.sum(history >= values[int(step)], axis=0)) / (len(history) + 1.0)
        result[int(step)] = -np.log10(tail)
    return result


def _blocks(
    scores: np.ndarray,
    mask: np.ndarray,
    events: Iterable[LeakEvent],
    *,
    pre_steps: int,
    post_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(scores, dtype=np.float64)
    selected = np.asarray(mask, dtype=bool)
    if values.shape != selected.shape:
        raise ValueError("detection scores and report mask disagree")
    pre_rows, post_rows = [], []
    for event in events:
        pre = np.where(
            selected[event.start_step - pre_steps : event.start_step],
            values[event.start_step - pre_steps : event.start_step],
            -np.inf,
        )
        post = np.where(
            selected[event.ten_percent_step : event.ten_percent_step + post_steps],
            values[event.ten_percent_step : event.ten_percent_step + post_steps],
            -np.inf,
        )
        pre_rows.append(np.max(pre, axis=1))
        post_rows.append(np.max(post, axis=1))
    return np.asarray(pre_rows), np.asarray(post_rows)


def calibrated_detection_arm(
    name: str,
    scores: np.ndarray,
    mask: np.ndarray,
    fit_events: Iterable[LeakEvent],
    validation_events: Iterable[LeakEvent],
    *,
    pre_steps: int,
    post_steps: int,
    target_false_alarm_rate: float,
) -> dict[str, Any]:
    fit_pre, fit_post = _blocks(
        scores, mask, fit_events, pre_steps=pre_steps, post_steps=post_steps
    )
    validation_pre, validation_post = _blocks(
        scores, mask, validation_events, pre_steps=pre_steps, post_steps=post_steps
    )
    threshold = float(
        np.quantile(
            fit_pre.ravel(),
            1.0 - target_false_alarm_rate,
            method="higher",
        )
    )

    def summarize(post: np.ndarray) -> tuple[list[int], int, float]:
        hits = post >= threshold
        observed = np.any(hits, axis=1)
        delays = np.where(observed, np.argmax(hits, axis=1), post_steps + 1).astype(int)
        return delays.tolist(), int(np.sum(~observed)), float(np.mean(delays))

    fit_delays, fit_failures, fit_mean = summarize(fit_post)
    validation_delays, validation_failures, validation_mean = summarize(validation_post)
    return {
        "arm": name,
        "threshold": threshold,
        "fit_false_alarms": int(np.sum(fit_pre >= threshold)),
        "fit_false_alarm_denominator": int(fit_pre.size),
        "fit_false_alarm_rate": float(np.mean(fit_pre >= threshold)),
        "validation_false_alarms": int(np.sum(validation_pre >= threshold)),
        "validation_false_alarm_denominator": int(validation_pre.size),
        "validation_false_alarm_rate": float(np.mean(validation_pre >= threshold)),
        "fit_detection_delay_steps": fit_delays,
        "fit_detection_failures": fit_failures,
        "fit_mean_censored_detection_delay_steps": fit_mean,
        "validation_detection_delay_steps": validation_delays,
        "validation_detection_failures": validation_failures,
        "validation_mean_censored_detection_delay_steps": validation_mean,
    }


def exact_detection_static_subset(
    scores: np.ndarray,
    fit_events: Iterable[LeakEvent],
    *,
    k: int,
    pre_steps: int,
    post_steps: int,
    target_false_alarm_rate: float,
    batch_size: int = 256,
) -> tuple[int, ...]:
    events = tuple(fit_events)
    nodes = scores.shape[1]
    pre = np.asarray(
        [scores[event.start_step - pre_steps : event.start_step] for event in events]
    )
    post = np.asarray(
        [scores[event.ten_percent_step : event.ten_percent_step + post_steps] for event in events]
    )
    null = pre.reshape(-1, nodes)
    subsets = list(combinations(range(nodes), k))
    best: tuple[float, int, tuple[int, ...]] | None = None
    for offset in range(0, len(subsets), batch_size):
        batch_tuples = subsets[offset : offset + batch_size]
        batch = np.asarray(batch_tuples, dtype=np.int16)
        null_stat = np.max(null[:, batch], axis=2)
        thresholds = np.quantile(
            null_stat,
            1.0 - target_false_alarm_rate,
            axis=0,
            method="higher",
        )
        post_stat = np.max(post[:, :, batch], axis=3)
        hits = post_stat >= thresholds[None, None, :]
        observed = np.any(hits, axis=1)
        delays = np.where(observed, np.argmax(hits, axis=1), post_steps + 1)
        means = np.mean(delays, axis=0)
        failures = np.sum(~observed, axis=0)
        for index, subset in enumerate(batch_tuples):
            key = (float(means[index]), int(failures[index]), subset)
            if best is None or key < best:
                best = key
    if best is None:
        raise AssertionError("static detection search produced no candidate")
    return best[2]


def _fixed_mask(shape: tuple[int, int], subset: tuple[int, ...]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[:, list(subset)] = True
    return mask


def round_robin_mask(shape: tuple[int, int], k: int) -> np.ndarray:
    steps, nodes = shape
    if not 0 < k < nodes:
        raise ValueError("round-robin report budget is invalid")
    mask = np.zeros(shape, dtype=bool)
    for step in range(steps):
        mask[step, [(step * k + offset) % nodes for offset in range(k)]] = True
    return mask


def evaluate_matched_detection_gate(
    candidate: dict[str, Any],
    controls: dict[str, dict[str, Any]],
    *,
    report_counts: np.ndarray,
    gate: dict[str, Any],
) -> dict[str, Any]:
    if set(controls) != set(LEGAL_CONTROLS):
        raise ValueError("matched-detection gate requires every legal control")
    cases = int(gate["maximum_event_cases"])
    rows = (candidate, *controls.values())
    if any(
        len(row["validation_detection_delay_steps"]) != cases
        or row["validation_false_alarm_denominator"] != cases * 72
        for row in rows
    ):
        raise ValueError("matched-detection denominator changed")
    reference_name = min(
        LEGAL_CONTROLS,
        key=lambda name: (
            controls[name]["validation_mean_censored_detection_delay_steps"],
            controls[name]["validation_detection_failures"],
            name,
        ),
    )
    reference = controls[reference_name]
    candidate_mean = candidate["validation_mean_censored_detection_delay_steps"]
    reference_mean = reference["validation_mean_censored_detection_delay_steps"]
    if reference_mean <= 0.0:
        raise ValueError("matched-detection reference delay must be positive")
    gain = 1.0 - candidate_mean / reference_mean
    candidate_delays = np.asarray(candidate["validation_detection_delay_steps"])
    reference_delays = np.asarray(reference["validation_detection_delay_steps"])
    event_gains = np.zeros(cases, dtype=np.float64)
    positive = reference_delays > 0
    event_gains[positive] = 1.0 - candidate_delays[positive] / reference_delays[positive]
    event_gains[~positive & (candidate_delays > 0)] = -np.inf
    wins = int(np.sum(event_gains >= gate["minimum_delay_gain"]))
    positive_events = int(np.sum(candidate_delays < reference_delays))
    false_alarm_ok = candidate["validation_false_alarm_rate"] <= (
        reference["validation_false_alarm_rate"] + gate["maximum_false_alarm_rate_excess"]
    )
    checks = {
        "delay_gain": gain >= gate["minimum_delay_gain"],
        "event_wins": wins >= int(gate["minimum_event_wins"]),
        "false_alarm_rate": false_alarm_ok,
        "fit_false_alarm_rate": candidate["fit_false_alarm_rate"] <= gate["maximum_fit_false_alarm_rate"],
        "detection_failures": (
            not gate["require_no_more_detection_failures"]
            or candidate["validation_detection_failures"] <= reference["validation_detection_failures"]
        ),
        "report_budget": bool(
            np.all(report_counts == int(gate["required_payload_reports_per_step"]))
        ),
    }
    if all(checks.values()):
        decision = "PROMOTE_EXPLICIT_COLLISION_AND_SEQUENTIAL_DETECTION_SUCCESSOR"
    elif false_alarm_ok and positive_events >= int(gate["minimum_positive_events_for_one_sequential_successor"]):
        decision = "REWORK_ONE_SEQUENTIAL_LOCAL_STATISTIC"
    else:
        decision = "CLOSE_BATTLEDIM_CURRENT_LOCAL_SCORE_REPORTING_FAMILY"
    return {
        "decision": decision,
        "strongest_whole_static_or_schedule": reference_name,
        "candidate_delay_gain": float(gain),
        "event_delay_gains": event_gains.tolist(),
        "event_wins": wins,
        "positive_delay_events": positive_events,
        "checks": checks,
    }


def run_matched_detection_pilot(data: BattLeDIMData, config: dict[str, Any]) -> dict[str, Any]:
    events = sorted(data.leak_events, key=lambda event: event.ten_percent_step)
    fit_count = int(config["split"]["fit_events"])
    fit_events, validation_events = events[:fit_count], events[fit_count:]
    if len(fit_events) != 8 or len(validation_events) != 6:
        raise ValueError("BattLeDIM matched-detection event roster changed")
    detection = config["detection"]
    pre_steps = int(detection["pre_start_false_alarm_steps"])
    post_steps = int(detection["post_ten_percent_detection_steps"])
    target_false_alarm_rate = float(detection["target_fit_false_alarm_rate"])
    all_steps = required_event_steps(events, pre_steps=pre_steps, post_steps=post_steps)
    innovation = config["innovation"]
    fit_stop = validation_events[0].ten_percent_step
    raw = causal_seasonal_innovations(
        data.sensors.x[:, :, 0],
        season_steps=int(innovation["season_steps"]),
        fit_stop=fit_stop,
        alpha=float(innovation["alpha"]),
        minimum_scale=float(innovation["minimum_scale_m"]),
    )
    history_rows = []
    score_by_history = {}
    for history in config["local_score"]["history_grid_steps"]:
        scores = causal_rolling_tail_scores(
            raw,
            steps=all_steps,
            history_steps=int(history),
            earliest_history_step=int(innovation["season_steps"]),
        )
        score_by_history[int(history)] = scores
        mask = exact_top_k_mask(scores, int(config["reporting"]["reports_per_step"]))
        arm = calibrated_detection_arm(
            "fit_ideal_ordered",
            scores,
            mask,
            fit_events,
            fit_events,
            pre_steps=pre_steps,
            post_steps=post_steps,
            target_false_alarm_rate=target_false_alarm_rate,
        )
        history_rows.append(
            {
                "history_steps": int(history),
                "fit_mean_censored_detection_delay_steps": arm["fit_mean_censored_detection_delay_steps"],
                "fit_detection_failures": arm["fit_detection_failures"],
                "fit_false_alarm_rate": arm["fit_false_alarm_rate"],
            }
        )
    selected_history = min(
        history_rows,
        key=lambda row: (
            row["fit_mean_censored_detection_delay_steps"],
            row["fit_detection_failures"],
            row["history_steps"],
        ),
    )["history_steps"]
    scores = score_by_history[selected_history]
    k = int(config["reporting"]["reports_per_step"])
    candidate_mask = exact_top_k_mask(scores, k)
    candidate = calibrated_detection_arm(
        "ideal_collision_free_ordered_top4",
        scores,
        candidate_mask,
        fit_events,
        validation_events,
        pre_steps=pre_steps,
        post_steps=post_steps,
        target_false_alarm_rate=target_false_alarm_rate,
    )

    fit_static = exact_detection_static_subset(
        scores,
        fit_events,
        k=k,
        pre_steps=pre_steps,
        post_steps=post_steps,
        target_false_alarm_rate=target_false_alarm_rate,
    )
    network_distances, _ = _network_distances(data)
    subsets = {
        "fit_detection_static_k4": fit_static,
        "topology_k_center_static_k4": _topology_subset(network_distances, k, "center"),
        "topology_k_median_static_k4": _topology_subset(network_distances, k, "median"),
    }
    masks = {name: _fixed_mask(scores.shape, subset) for name, subset in subsets.items()}
    masks["deterministic_round_robin_k4"] = round_robin_mask(scores.shape, k)
    controls = {}
    for name in LEGAL_CONTROLS:
        controls[name] = calibrated_detection_arm(
            name,
            scores,
            masks[name],
            fit_events,
            validation_events,
            pre_steps=pre_steps,
            post_steps=post_steps,
            target_false_alarm_rate=target_false_alarm_rate,
        )
        controls[name]["subset"] = list(subsets[name]) if name in subsets else None

    all_node = calibrated_detection_arm(
        "all_node_tail_score_ceiling",
        scores,
        np.ones_like(scores, dtype=bool),
        fit_events,
        validation_events,
        pre_steps=pre_steps,
        post_steps=post_steps,
        target_false_alarm_rate=target_false_alarm_rate,
    )
    raw_threshold = fit_report_threshold(
        raw,
        start=int(innovation["season_steps"]),
        stop=fit_stop,
        target_reports=k,
    )
    raw_mask = exact_top_k_mask(raw, k)
    raw_unmatched = _blocks(
        raw, raw_mask, validation_events, pre_steps=pre_steps, post_steps=post_steps
    )[1]
    raw_delays = []
    for row in raw_unmatched:
        hits = np.flatnonzero(row >= raw_threshold)
        raw_delays.append(int(hits[0]) if hits.size else post_steps + 1)

    relevant_counts = np.sum(candidate_mask[all_steps], axis=1)
    gate = evaluate_matched_detection_gate(
        candidate,
        controls,
        report_counts=relevant_counts,
        gate=config["gate"],
    )
    return {
        "schema": "autorole.battledim-matched-detection-result.v1",
        "source_scope": "2018_development_only_2019_unopened",
        "fit_event_ids": [event.pipe_id for event in fit_events],
        "validation_event_ids": [event.pipe_id for event in validation_events],
        "selected_history_steps": selected_history,
        "history_fit_rows": history_rows,
        "fit_detection_static_subset": list(fit_static),
        "candidate": candidate,
        "controls": controls,
        "diagnostics": {
            "all_node_tail_score_ceiling": all_node,
            "raw_unmatched_threshold": raw_threshold,
            "raw_unmatched_validation_detection_delay_steps": raw_delays,
            "raw_unmatched_mean_censored_detection_delay_steps": float(np.mean(raw_delays)),
            "ideal_ordered_equals_all_node_detection_statistic": (
                candidate["validation_detection_delay_steps"]
                == all_node["validation_detection_delay_steps"]
            ),
        },
        "reporting": {
            "mean_payload_reports_per_relevant_step": float(np.mean(relevant_counts)),
            "p95_payload_reports_per_relevant_step": float(np.quantile(relevant_counts, 0.95)),
            "maximum_payload_reports_per_relevant_step": int(np.max(relevant_counts)),
            "stop_broadcasts_per_step": int(config["reporting"]["stop_broadcasts_per_step"]),
        },
        "gate": gate,
        "boundaries": config["boundaries"],
    }


__all__ = [
    "LEGAL_CONTROLS",
    "calibrated_detection_arm",
    "causal_rolling_tail_scores",
    "evaluate_matched_detection_gate",
    "exact_detection_static_subset",
    "load_matched_detection_config",
    "load_matched_detection_config_text",
    "required_event_steps",
    "round_robin_mask",
    "run_matched_detection_pilot",
]
