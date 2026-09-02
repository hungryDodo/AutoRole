"""Bounded 2018 BattLeDIM dynamic-reporting opportunity pilot."""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

from autorole.data.battledim import BattLeDIMData, LeakEvent


SCHEMA = "autorole.battledim-reporting-opportunity-pilot.v1"
LEGAL_CONTROLS = (
    "train_event_static_k4",
    "topology_k_center_static_k4",
    "topology_k_median_static_k4",
)


def load_reporting_config(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM reporting config schema is unsupported")
    source = value.get("source", {})
    if source != {
        "dataset_id": "battledim",
        "adapter": "autorole.data.battledim.load_battledim_dataset",
        "pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
        "leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
        "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
    }:
        raise ValueError("BattLeDIM reporting source identity changed")
    split = value.get("split", {})
    if split != {
        "unit": "leak_identity_sorted_by_ten_percent_onset_before_windows",
        "fit_events": 8,
        "validation_events": 6,
        "evaluation_2019_opened": False,
    }:
        raise ValueError("BattLeDIM event split changed")
    predictor = value.get("predictor", {})
    if predictor != {
        "season_steps": 2016,
        "alpha_grid": [0.005, 0.01, 0.02, 0.05, 0.1],
        "scale": "fit_prefix_per_sensor_mad_times_1.4826",
        "minimum_scale_m": 0.01,
    }:
        raise ValueError("BattLeDIM causal predictor changed")
    reporting = value.get("reporting", {})
    if reporting.get("target_mean_reports_per_step") != 4 or reporting.get(
        "threshold_rule"
    ) != "fit_prefix_global_higher_quantile" or reporting.get(
        "event_window_steps"
    ) != 72:
        raise ValueError("BattLeDIM reporting budget changed")
    if tuple(value.get("controls", ())) != (*LEGAL_CONTROLS, "illegal_current_all_node", "one_week_earlier_placebo"):
        raise ValueError("BattLeDIM strong-control roster changed")
    if value.get("output_json") != "outputs/p1r_battledim/battledim_reporting_opportunity_v1.json":
        raise ValueError("BattLeDIM reporting output path changed")
    gate = value.get("gate", {})
    if gate != {
        "minimum_localization_gain_over_every_legal_static": 0.15,
        "minimum_event_wins": 5,
        "maximum_event_cases": 6,
        "maximum_mean_report_ratio": 1.10,
        "maximum_p95_report_multiplier": 2.0,
        "maximum_peak_report_multiplier": 4.0,
        "minimum_true_minus_placebo_gain": 0.10,
        "require_no_detection_regression": True,
    }:
        raise ValueError("BattLeDIM reporting gate changed")
    return value


def causal_seasonal_innovations(
    values: np.ndarray,
    *,
    season_steps: int,
    fit_stop: int,
    alpha: float,
    minimum_scale: float,
) -> np.ndarray:
    """Return positive local pressure-drop innovations with fit-prefix scaling."""

    source = np.asarray(values, dtype=np.float64)
    if (
        source.ndim != 2
        or season_steps < 1
        or not season_steps < fit_stop <= len(source)
        or not 0.0 < alpha < 1.0
        or not minimum_scale > 0.0
        or not np.all(np.isfinite(source))
    ):
        raise ValueError("causal seasonal innovation inputs are invalid")
    raw = np.zeros_like(source)
    bias = np.zeros(source.shape[1], dtype=np.float64)
    for step in range(season_steps, len(source)):
        seasonal = source[step - season_steps]
        raw[step] = seasonal + bias - source[step]
        bias = (1.0 - alpha) * bias + alpha * (source[step] - seasonal)
    fit = raw[season_steps:fit_stop]
    center = np.median(fit, axis=0)
    scale = np.maximum(
        np.median(np.abs(fit - center), axis=0) * 1.4826,
        float(minimum_scale),
    )
    return np.maximum(0.0, raw / scale)


def fit_report_threshold(
    scores: np.ndarray, *, start: int, stop: int, target_reports: int
) -> float:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or not 0 <= start < stop <= len(values):
        raise ValueError("report-threshold range is invalid")
    nodes = values.shape[1]
    if not 0 < target_reports < nodes:
        raise ValueError("target reports must be between zero and node count")
    return float(
        np.quantile(
            values[start:stop].ravel(),
            1.0 - float(target_reports) / float(nodes),
            method="higher",
        )
    )


def _network_distances(data: BattLeDIMData) -> tuple[np.ndarray, dict[str, int]]:
    node_ids = list(data.hydraulic_nodes)
    lookup = {node: index for index, node in enumerate(node_ids)}
    graph: dict[str, set[str]] = defaultdict(set)
    for link in data.hydraulic_links:
        graph[link.node_a].add(link.node_b)
        graph[link.node_b].add(link.node_a)
    distances = np.empty((len(data.sensors.node_ids), len(node_ids)), dtype=np.int16)
    for sensor_index, sensor in enumerate(data.sensors.node_ids):
        found = {sensor: 0}
        queue = deque([sensor])
        while queue:
            node = queue.popleft()
            for neighbor in graph[node]:
                if neighbor not in found:
                    found[neighbor] = found[node] + 1
                    queue.append(neighbor)
        if len(found) != len(node_ids):
            raise ValueError("nominal hydraulic network is disconnected")
        distances[sensor_index] = [found[node] for node in node_ids]
    return distances, lookup


def _leak_hops(
    data: BattLeDIMData,
    events: Iterable[LeakEvent],
    distances: np.ndarray,
    node_lookup: dict[str, int],
) -> np.ndarray:
    links = {link.link_id: link for link in data.hydraulic_links}
    rows = []
    for event in events:
        link = links[event.pipe_id]
        rows.append(
            np.minimum(
                distances[:, node_lookup[link.node_a]],
                distances[:, node_lookup[link.node_b]],
            )
        )
    return np.asarray(rows, dtype=np.int16)


def _event_maxima(
    scores: np.ndarray, events: Iterable[LeakEvent], window: int, *, shift: int = 0
) -> np.ndarray:
    rows = []
    for event in events:
        start = event.ten_percent_step + shift
        stop = min(start + window, len(scores))
        if start < 0 or stop <= start:
            raise ValueError("event window is outside the source")
        rows.append(np.max(scores[start:stop], axis=0))
    return np.asarray(rows, dtype=np.float64)


def _reported_event_maxima(
    scores: np.ndarray,
    events: Iterable[LeakEvent],
    window: int,
    threshold: float,
    *,
    shift: int = 0,
) -> np.ndarray:
    maxima = _event_maxima(scores, events, window, shift=shift)
    return np.where(maxima >= threshold, maxima, -np.inf)


def _detection_summary(
    scores: np.ndarray,
    events: Iterable[LeakEvent],
    *,
    window: int,
    threshold: float,
    subset: tuple[int, ...] | None,
) -> dict[str, Any]:
    delays = []
    for event in events:
        block = scores[event.ten_percent_step : event.ten_percent_step + window]
        if subset is not None:
            block = block[:, list(subset)]
        detected = np.flatnonzero(np.any(block >= threshold, axis=1))
        delays.append(int(detected[0]) if detected.size else window + 1)
    failures = int(np.sum(np.asarray(delays) > window))
    return {
        "detection_delay_steps": delays,
        "mean_censored_detection_delay_steps": float(np.mean(delays)),
        "detection_failures": failures,
    }


def _static_event_subset(maxima: np.ndarray, leak_hops: np.ndarray, k: int) -> tuple[int, ...]:
    if maxima.shape != leak_hops.shape:
        raise ValueError("event maxima and leak distances disagree")
    return min(
        combinations(range(maxima.shape[1]), k),
        key=lambda subset: (
            float(
                np.mean(
                    [
                        leak_hops[row, list(subset)[int(np.argmax(maxima[row, list(subset)]))]]
                        for row in range(len(maxima))
                    ]
                )
            ),
            subset,
        ),
    )


def _topology_subset(distances: np.ndarray, k: int, objective: str) -> tuple[int, ...]:
    if objective not in {"center", "median"}:
        raise ValueError("unknown topology placement objective")
    def key(subset: tuple[int, ...]) -> tuple[float, float, tuple[int, ...]]:
        nearest = np.min(distances[list(subset)], axis=0)
        mean, peak = float(np.mean(nearest)), float(np.max(nearest))
        return (peak, mean, subset) if objective == "center" else (mean, peak, subset)
    return min(combinations(range(distances.shape[0]), k), key=key)


def _arm_rows(
    name: str,
    maxima: np.ndarray,
    leak_hops: np.ndarray,
    subset: tuple[int, ...] | None,
    *,
    failure_hops: int,
) -> dict[str, Any]:
    selected_hops = []
    selected_sensors = []
    for row in range(len(maxima)):
        candidates = list(range(maxima.shape[1])) if subset is None else list(subset)
        values = maxima[row, candidates]
        if not np.any(np.isfinite(values)):
            selected_sensors.append(-1)
            selected_hops.append(int(failure_hops))
        else:
            sensor = candidates[int(np.argmax(values))]
            selected_sensors.append(int(sensor))
            selected_hops.append(int(leak_hops[row, sensor]))
    return {
        "arm": name,
        "subset": None if subset is None else list(subset),
        "selected_sensors": selected_sensors,
        "localization_hops": selected_hops,
        "mean_localization_hops": float(np.mean(selected_hops)),
    }


def evaluate_reporting_gate(
    *,
    candidate: dict[str, Any],
    controls: dict[str, dict[str, Any]],
    placebo_candidate: dict[str, Any],
    placebo_controls: dict[str, dict[str, Any]],
    reporting: dict[str, float],
    gate: dict[str, float],
) -> dict[str, Any]:
    if set(controls) != set(LEGAL_CONTROLS) or set(placebo_controls) != set(LEGAL_CONTROLS):
        raise ValueError("reporting gate requires every legal static control")
    case_count = len(candidate["localization_hops"])
    if case_count != int(gate["maximum_event_cases"]) or any(
        len(row["localization_hops"]) != case_count
        for row in (*controls.values(), placebo_candidate, *placebo_controls.values())
    ):
        raise ValueError("reporting gate event denominator changed")
    reference_name = min(
        LEGAL_CONTROLS,
        key=lambda name: (controls[name]["mean_localization_hops"], name),
    )
    reference = controls[reference_name]
    candidate_loss = float(candidate["mean_localization_hops"])
    reference_loss = float(reference["mean_localization_hops"])
    gain = 1.0 - candidate_loss / reference_loss
    case_reference = np.min(
        np.asarray([controls[name]["localization_hops"] for name in LEGAL_CONTROLS]),
        axis=0,
    )
    case_candidate = np.asarray(candidate["localization_hops"])
    wins = int(np.sum(case_candidate <= (1.0 - gate["minimum_localization_gain_over_every_legal_static"]) * case_reference))
    placebo_reference_loss = float(placebo_controls[reference_name]["mean_localization_hops"])
    placebo_gain = 1.0 - float(placebo_candidate["mean_localization_hops"]) / placebo_reference_loss
    target = float(reporting["target_reports_per_step"])
    checks = {
        "localization_gain": gain >= gate["minimum_localization_gain_over_every_legal_static"],
        "event_wins": wins >= int(gate["minimum_event_wins"]),
        "mean_reports": reporting["mean_reports_per_step"] <= gate["maximum_mean_report_ratio"] * target,
        "p95_reports": reporting["p95_reports_per_step"] <= gate["maximum_p95_report_multiplier"] * target,
        "peak_reports": reporting["maximum_reports_per_step"] <= gate["maximum_peak_report_multiplier"] * target,
        "placebo_specificity": gain - placebo_gain >= gate["minimum_true_minus_placebo_gain"],
        "detection": (
            not gate["require_no_detection_regression"]
            or (
                candidate["detection_failures"] <= reference["detection_failures"]
                and candidate["mean_censored_detection_delay_steps"]
                <= reference["mean_censored_detection_delay_steps"]
            )
        ),
    }
    return {
        "decision": "PROMOTE_CORRELATED_NOISE_BOUNDED_REPORTING" if all(checks.values()) else "REJECT_LOCAL_INNOVATION_DIAGNOSE_COMMON_MODE",
        "strongest_legal_static": reference_name,
        "candidate_gain": gain,
        "event_wins": wins,
        "placebo_gain": placebo_gain,
        "true_minus_placebo_gain": gain - placebo_gain,
        "checks": checks,
    }


def run_reporting_opportunity(data: BattLeDIMData, config: dict[str, Any]) -> dict[str, Any]:
    events = sorted(data.leak_events, key=lambda event: event.ten_percent_step)
    fit_count = int(config["split"]["fit_events"])
    fit_events, validation_events = events[:fit_count], events[fit_count:]
    if len(fit_events) != 8 or len(validation_events) != 6:
        raise ValueError("BattLeDIM event roster changed")
    fit_stop = validation_events[0].ten_percent_step
    predictor = config["predictor"]
    reporting_config = config["reporting"]
    window = int(reporting_config["event_window_steps"])
    values = data.sensors.x[:, :, 0]
    network_distances, node_lookup = _network_distances(data)
    fit_hops = _leak_hops(data, fit_events, network_distances, node_lookup)

    alpha_rows = []
    score_by_alpha: dict[float, np.ndarray] = {}
    for alpha_value in predictor["alpha_grid"]:
        alpha = float(alpha_value)
        scores = causal_seasonal_innovations(
            values,
            season_steps=int(predictor["season_steps"]),
            fit_stop=fit_stop,
            alpha=alpha,
            minimum_scale=float(predictor["minimum_scale_m"]),
        )
        score_by_alpha[alpha] = scores
        maxima = _event_maxima(scores, fit_events, window)
        dynamic = _arm_rows(
            "dynamic",
            maxima,
            fit_hops,
            None,
            failure_hops=int(np.max(network_distances)) + 1,
        )
        alpha_rows.append({"alpha": alpha, "fit_mean_localization_hops": dynamic["mean_localization_hops"]})
    selected_alpha = min(alpha_rows, key=lambda row: (row["fit_mean_localization_hops"], row["alpha"]))["alpha"]
    scores = score_by_alpha[selected_alpha]
    k = int(reporting_config["target_mean_reports_per_step"])
    threshold = fit_report_threshold(
        scores,
        start=int(predictor["season_steps"]),
        stop=fit_stop,
        target_reports=k,
    )
    fit_maxima = _event_maxima(scores, fit_events, window)
    validation_maxima = _event_maxima(scores, validation_events, window)
    candidate_maxima = _reported_event_maxima(
        scores, validation_events, window, threshold
    )
    placebo_maxima = _event_maxima(
        scores,
        validation_events,
        window,
        shift=-int(predictor["season_steps"]),
    )
    validation_hops = _leak_hops(data, validation_events, network_distances, node_lookup)
    failure_hops = int(np.max(network_distances)) + 1
    train_static = _static_event_subset(fit_maxima, fit_hops, k)
    topology_center = _topology_subset(network_distances, k, "center")
    topology_median = _topology_subset(network_distances, k, "median")
    subsets = {
        "train_event_static_k4": train_static,
        "topology_k_center_static_k4": topology_center,
        "topology_k_median_static_k4": topology_median,
    }
    candidate = _arm_rows(
        "causal_local_innovation",
        candidate_maxima,
        validation_hops,
        None,
        failure_hops=failure_hops,
    )
    candidate.update(
        _detection_summary(
            scores,
            validation_events,
            window=window,
            threshold=threshold,
            subset=None,
        )
    )
    controls = {
        name: _arm_rows(
            name,
            validation_maxima,
            validation_hops,
            subset,
            failure_hops=failure_hops,
        )
        for name, subset in subsets.items()
    }
    for name, subset in subsets.items():
        controls[name].update(
            _detection_summary(
                scores,
                validation_events,
                window=window,
                threshold=threshold,
                subset=subset,
            )
        )
    placebo_candidate = _arm_rows(
        "causal_local_innovation",
        np.where(placebo_maxima >= threshold, placebo_maxima, -np.inf),
        validation_hops,
        None,
        failure_hops=failure_hops,
    )
    placebo_controls = {
        name: _arm_rows(
            name,
            placebo_maxima,
            validation_hops,
            subset,
            failure_hops=failure_hops,
        )
        for name, subset in subsets.items()
    }
    illegal_all_node = _arm_rows(
        "illegal_current_all_node",
        validation_maxima,
        validation_hops,
        None,
        failure_hops=failure_hops,
    )
    triggered = scores[fit_stop:] >= threshold
    report_counts = np.sum(triggered, axis=1)
    report_summary = {
        "target_reports_per_step": float(k),
        "fit_mean_reports_per_step": float(np.mean(np.sum(scores[int(predictor["season_steps"]):fit_stop] >= threshold, axis=1))),
        "mean_reports_per_step": float(np.mean(report_counts)),
        "p95_reports_per_step": float(np.quantile(report_counts, 0.95)),
        "maximum_reports_per_step": float(np.max(report_counts)),
    }
    gate = evaluate_reporting_gate(
        candidate=candidate,
        controls=controls,
        placebo_candidate=placebo_candidate,
        placebo_controls=placebo_controls,
        reporting=report_summary,
        gate=config["gate"],
    )
    return {
        "schema": "autorole.battledim-reporting-opportunity-result.v1",
        "source_scope": "2018_development_only_2019_unopened",
        "selected_alpha": selected_alpha,
        "alpha_fit_rows": alpha_rows,
        "report_threshold": threshold,
        "fit_event_ids": [event.pipe_id for event in fit_events],
        "validation_event_ids": [event.pipe_id for event in validation_events],
        "sensor_ids": list(data.sensors.node_ids),
        "candidate": candidate,
        "controls": controls,
        "placebo_candidate": placebo_candidate,
        "placebo_controls": placebo_controls,
        "diagnostics": {"illegal_current_all_node": illegal_all_node},
        "reporting": report_summary,
        "gate": gate,
        "boundaries": {
            "all_nodes_sense_each_step": True,
            "only_reporting_is_adaptive": True,
            "nominal_hydraulic_graph_is_not_radio": True,
            "work_is_report_count_not_measured_energy_or_bytes": True,
            "validation_is_consumed_development_evidence": True,
            "evaluation_2019_opened": False,
        },
    }


__all__ = [
    "LEGAL_CONTROLS",
    "causal_seasonal_innovations",
    "evaluate_reporting_gate",
    "fit_report_threshold",
    "load_reporting_config",
    "run_reporting_opportunity",
]
