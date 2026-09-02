"""Ordered-reporting and graph-signature BattLeDIM development pilot."""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

from autorole.data.battledim import BattLeDIMData, LeakEvent
from autorole.data.battledim_reporting_opportunity import (
    _detection_summary,
    _leak_hops,
    _network_distances,
    _topology_subset,
    causal_seasonal_innovations,
    fit_report_threshold,
)


SCHEMA = "autorole.battledim-ordered-graph-pilot.v1"
LEGAL_STATIC_CONTROLS = (
    "decoder_fit_static_k4",
    "topology_k_center_static_k4",
    "topology_k_median_static_k4",
)


def load_ordered_graph_config(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM ordered-graph config schema is unsupported")
    if value.get("source") != {
        "dataset_id": "battledim",
        "pressure_sha256": "7782d890a7195699be94ddc01cba392da7ca285908afff619065a9616e04dcae",
        "leakage_sha256": "e1abd9d549a18880d8ae704dc90c06c8a3d5aecbd2541fa091548ef392084ba6",
        "network_sha256": "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436",
        "parent_evidence_id": "autorole-p1r-battledim-reporting-opportunity-v1-20260902",
        "parent_result_sha256": "dc867dd284ee1b254d44865b372a206dce3e8f430dbbf47abad49d3f1d455832",
    }:
        raise ValueError("BattLeDIM ordered-graph source identity changed")
    if value.get("split") != {
        "unit": "leak_identity_sorted_by_ten_percent_onset_before_windows",
        "fit_events": 8,
        "validation_events": 6,
        "evaluation_2019_opened": False,
    }:
        raise ValueError("BattLeDIM ordered-graph split changed")
    if value.get("predictor") != {
        "season_steps": 2016,
        "alpha": 0.01,
        "scale": "fit_prefix_per_sensor_mad_times_1.4826",
        "minimum_scale_m": 0.01,
    }:
        raise ValueError("BattLeDIM ordered-graph predictor changed")
    reporting = value.get("ordered_reporting")
    if reporting != {
        "reports_per_step": 4,
        "priority_bin_grid": [4, 8, 16],
        "priority_edges": "fit_prefix_empirical_higher_quantiles",
        "timer_rule": "high_bin_then_rotating_node_id_micro_slot",
        "stop_rule": "sink_broadcast_after_four_successful_reports",
        "unique_micro_slots": True,
        "collision_model": "none_in_analytic_unique_slot_protocol",
        "event_window_steps": 72,
        "report_payload": "sensor_id_and_standardized_positive_pressure_drop",
    }:
        raise ValueError("BattLeDIM ordered-reporting protocol changed")
    decoder = value.get("decoder", {})
    if decoder != {
        "response": "exp_negative_hydraulic_hops_over_length_scale",
        "length_scale_grid_hops": [2.0, 4.0, 8.0],
        "fit_rule": "all_sensor_fit_event_localization_only",
        "per_candidate_model": "free_common_offset_plus_nonnegative_response_amplitude",
        "objective": "centered_least_squares_sse",
        "candidates": "every_nominal_hydraulic_link",
        "event_summary": "per_sensor_maximum_received_score_in_truth_aligned_six_hour_window",
        "minimum_distinct_sensors": 3,
    }:
        raise ValueError("BattLeDIM graph decoder changed")
    if tuple(value.get("controls", ())) != (*LEGAL_STATIC_CONTROLS, "prior_independent_local_threshold"):
        raise ValueError("BattLeDIM ordered-graph controls changed")
    if value.get("gate") != {
        "minimum_localization_gain_over_every_legal_static": 0.15,
        "minimum_event_wins": 5,
        "maximum_event_cases": 6,
        "required_reports_per_step": 4,
        "maximum_payload_reports_p95": 4,
        "maximum_payload_reports_peak": 4,
        "maximum_stop_broadcasts_per_step": 1,
        "minimum_true_minus_placebo_gain": 0.10,
        "require_no_detection_regression": True,
    }:
        raise ValueError("BattLeDIM ordered-graph gate changed")
    if value.get("output_json") != "outputs/p1r_battledim/battledim_ordered_graph_pilot_v1.json":
        raise ValueError("BattLeDIM ordered-graph output path changed")
    return value


def fit_priority_edges(scores: np.ndarray, *, start: int, stop: int, bins: int) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or not 0 <= start < stop <= len(values) or bins < 2:
        raise ValueError("priority-edge inputs are invalid")
    return np.asarray(
        np.quantile(
            values[start:stop].ravel(),
            np.arange(1, bins, dtype=np.float64) / float(bins),
            method="higher",
        ),
        dtype=np.float64,
    )


def ordered_report_mask(
    scores: np.ndarray, *, priority_edges: np.ndarray, reports_per_step: int
) -> tuple[np.ndarray, np.ndarray]:
    """Select reports through public quantized timers without reading peer values."""

    values = np.asarray(scores, dtype=np.float64)
    edges = np.asarray(priority_edges, dtype=np.float64)
    if (
        values.ndim != 2
        or not np.all(np.isfinite(values))
        or edges.ndim != 1
        or edges.size < 1
        or not np.all(np.isfinite(edges))
        or np.any(edges[1:] < edges[:-1])
        or not 0 < reports_per_step < values.shape[1]
    ):
        raise ValueError("ordered-report inputs are invalid")
    steps, nodes = values.shape
    bins = edges.size + 1
    selected = np.zeros((steps, nodes), dtype=bool)
    completion_slots = np.empty(steps, dtype=np.int32)
    node_ids = np.arange(nodes)
    for step in range(steps):
        priority = np.searchsorted(edges, values[step], side="right")
        rotating_micro_slot = (node_ids - step) % nodes
        timers = (bins - 1 - priority) * nodes + rotating_micro_slot
        winners = np.argsort(timers, kind="stable")[:reports_per_step]
        selected[step, winners] = True
        completion_slots[step] = int(np.max(timers[winners])) + 1
    return selected, completion_slots


def exact_top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or not 0 < k < values.shape[1]:
        raise ValueError("exact top-k inputs are invalid")
    order = np.argsort(-values, axis=1, kind="stable")[:, :k]
    mask = np.zeros_like(values, dtype=bool)
    np.put_along_axis(mask, order, True, axis=1)
    return mask


def _graph(data: BattLeDIMData) -> dict[str, set[str]]:
    graph: dict[str, set[str]] = defaultdict(set)
    for link in data.hydraulic_links:
        graph[link.node_a].add(link.node_b)
        graph[link.node_b].add(link.node_a)
    return graph


def _multi_source_hops(graph: dict[str, set[str]], sources: tuple[str, str]) -> dict[str, int]:
    found = {source: 0 for source in sources}
    queue = deque(sources)
    while queue:
        node = queue.popleft()
        for neighbor in graph[node]:
            if neighbor not in found:
                found[neighbor] = found[node] + 1
                queue.append(neighbor)
    if len(found) != len(graph):
        raise ValueError("nominal hydraulic graph is disconnected")
    return found


def graph_dictionary(
    data: BattLeDIMData,
    events: Iterable[LeakEvent],
    *,
    length_scale: float,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    if not np.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("graph length scale must be positive")
    sensor_node_hops, node_lookup = _network_distances(data)
    links = tuple(data.hydraulic_links)
    sensor_link_hops = np.asarray(
        [
            np.minimum(
                sensor_node_hops[:, node_lookup[link.node_a]],
                sensor_node_hops[:, node_lookup[link.node_b]],
            )
            for link in links
        ],
        dtype=np.float64,
    )
    signatures = np.exp(-sensor_link_hops / float(length_scale))
    graph = _graph(data)
    link_lookup = {link.link_id: link for link in links}
    event_errors = []
    for event in events:
        truth = link_lookup[event.pipe_id]
        hops = _multi_source_hops(graph, (truth.node_a, truth.node_b))
        event_errors.append(
            [min(hops[link.node_a], hops[link.node_b]) for link in links]
        )
    return signatures, np.asarray(event_errors, dtype=np.int16), tuple(
        link.link_id for link in links
    )


def received_event_maxima(
    scores: np.ndarray,
    mask: np.ndarray,
    events: Iterable[LeakEvent],
    *,
    window: int,
    shift: int = 0,
) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    selected = np.asarray(mask, dtype=bool)
    if values.shape != selected.shape or values.ndim != 2 or window < 1:
        raise ValueError("received-event inputs are invalid")
    rows = []
    for event in events:
        start = event.ten_percent_step + shift
        stop = min(start + window, len(values))
        if start < 0 or stop <= start:
            raise ValueError("event window is outside the source")
        rows.append(np.max(np.where(selected[start:stop], values[start:stop], -np.inf), axis=0))
    return np.asarray(rows, dtype=np.float64)


def decode_graph_signatures(
    maxima: np.ndarray,
    signatures: np.ndarray,
    *,
    minimum_sensors: int,
) -> np.ndarray:
    values = np.asarray(maxima, dtype=np.float64)
    dictionary = np.asarray(signatures, dtype=np.float64)
    if values.ndim != 2 or dictionary.ndim != 2 or values.shape[1] != dictionary.shape[1]:
        raise ValueError("graph-decoder shapes disagree")
    predictions = []
    for row in values:
        finite = np.isfinite(row)
        if int(np.sum(finite)) < minimum_sensors:
            predictions.append(-1)
            continue
        y = row[finite]
        x = dictionary[:, finite]
        y_centered = y - np.mean(y)
        x_centered = x - np.mean(x, axis=1, keepdims=True)
        denominator = np.sum(x_centered * x_centered, axis=1)
        numerator = x_centered @ y_centered
        amplitude = np.maximum(
            0.0,
            np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0.0),
        )
        residual = y_centered[None, :] - amplitude[:, None] * x_centered
        predictions.append(int(np.argmin(np.sum(residual * residual, axis=1))))
    return np.asarray(predictions, dtype=np.int32)


def graph_arm(
    name: str,
    maxima: np.ndarray,
    signatures: np.ndarray,
    event_errors: np.ndarray,
    link_ids: tuple[str, ...],
    *,
    minimum_sensors: int,
) -> dict[str, Any]:
    predictions = decode_graph_signatures(maxima, signatures, minimum_sensors=minimum_sensors)
    failure = int(np.max(event_errors)) + 1
    losses = [
        failure if prediction < 0 else int(event_errors[row, prediction])
        for row, prediction in enumerate(predictions)
    ]
    return {
        "arm": name,
        "predicted_links": [None if index < 0 else link_ids[index] for index in predictions],
        "localization_hops": losses,
        "mean_localization_hops": float(np.mean(losses)),
        "distinct_sensors": [int(np.sum(np.isfinite(row))) for row in maxima],
    }


def exact_decoder_static_subset(
    maxima: np.ndarray,
    signatures: np.ndarray,
    event_errors: np.ndarray,
    *,
    k: int,
    batch_size: int = 128,
) -> tuple[int, ...]:
    """Exhaustively select K sensors under the frozen graph decoder."""

    values = np.asarray(maxima, dtype=np.float64)
    dictionary = np.asarray(signatures, dtype=np.float64)
    errors = np.asarray(event_errors)
    if values.ndim != 2 or dictionary.shape[1] != values.shape[1] or errors.shape[0] != values.shape[0]:
        raise ValueError("static decoder selection shapes disagree")
    subsets = list(combinations(range(values.shape[1]), k))
    best_subset: tuple[int, ...] | None = None
    best_loss = float("inf")
    for offset in range(0, len(subsets), batch_size):
        batch_tuples = subsets[offset : offset + batch_size]
        batch = np.asarray(batch_tuples, dtype=np.int16)
        x = dictionary[:, batch]
        x_centered = x - np.mean(x, axis=2, keepdims=True)
        denominator = np.sum(x_centered * x_centered, axis=2)
        y = values[:, batch]
        y_centered = y - np.mean(y, axis=2, keepdims=True)
        numerator = np.einsum("lbk,ebk->elb", x_centered, y_centered, optimize=True)
        amplitude = np.maximum(
            0.0,
            np.divide(
                numerator,
                denominator[None, :, :],
                out=np.zeros_like(numerator),
                where=denominator[None, :, :] > 0.0,
            ),
        )
        y_norm = np.sum(y_centered * y_centered, axis=2)
        sse = (
            y_norm[:, None, :]
            - 2.0 * amplitude * numerator
            + amplitude * amplitude * denominator[None, :, :]
        )
        predictions = np.argmin(sse, axis=1)
        losses = errors[np.arange(len(values))[:, None], predictions]
        means = np.mean(losses, axis=0)
        local = int(np.argmin(means))
        if float(means[local]) < best_loss:
            best_loss = float(means[local])
            best_subset = batch_tuples[local]
    if best_subset is None:
        raise AssertionError("static subset search produced no candidate")
    return best_subset


def _mask_detection(
    scores: np.ndarray,
    mask: np.ndarray,
    events: Iterable[LeakEvent],
    *,
    window: int,
    threshold: float,
) -> dict[str, Any]:
    delays = []
    for event in events:
        start = event.ten_percent_step
        block = np.where(mask[start : start + window], scores[start : start + window], -np.inf)
        detected = np.flatnonzero(np.any(block >= threshold, axis=1))
        delays.append(int(detected[0]) if detected.size else window + 1)
    return {
        "detection_delay_steps": delays,
        "mean_censored_detection_delay_steps": float(np.mean(delays)),
        "detection_failures": int(np.sum(np.asarray(delays) > window)),
    }


def evaluate_ordered_graph_gate(
    *,
    candidate: dict[str, Any],
    controls: dict[str, dict[str, Any]],
    placebo_candidate: dict[str, Any],
    placebo_controls: dict[str, dict[str, Any]],
    protocol: dict[str, float],
    gate: dict[str, Any],
) -> dict[str, Any]:
    if set(controls) != set(LEGAL_STATIC_CONTROLS) or set(placebo_controls) != set(LEGAL_STATIC_CONTROLS):
        raise ValueError("ordered-graph gate requires every legal static control")
    cases = int(gate["maximum_event_cases"])
    if any(len(row["localization_hops"]) != cases for row in (candidate, *controls.values(), placebo_candidate, *placebo_controls.values())):
        raise ValueError("ordered-graph event denominator changed")
    reference_name = min(LEGAL_STATIC_CONTROLS, key=lambda name: (controls[name]["mean_localization_hops"], name))
    reference = controls[reference_name]
    if reference["mean_localization_hops"] <= 0.0:
        raise ValueError("ordered-graph aggregate reference must be positive")
    gain = 1.0 - candidate["mean_localization_hops"] / reference["mean_localization_hops"]
    per_case_reference = np.min([controls[name]["localization_hops"] for name in LEGAL_STATIC_CONTROLS], axis=0)
    case_candidate = np.asarray(candidate["localization_hops"])
    case_gain = np.zeros(cases, dtype=np.float64)
    positive = per_case_reference > 0
    case_gain[positive] = 1.0 - case_candidate[positive] / per_case_reference[positive]
    case_gain[~positive & (case_candidate > 0)] = -np.inf
    wins = int(np.sum(case_gain >= gate["minimum_localization_gain_over_every_legal_static"]))
    placebo_reference = placebo_controls[reference_name]["mean_localization_hops"]
    if placebo_reference <= 0.0:
        raise ValueError("ordered-graph placebo reference must be positive")
    placebo_gain = 1.0 - placebo_candidate["mean_localization_hops"] / placebo_reference
    checks = {
        "localization_gain": gain >= gate["minimum_localization_gain_over_every_legal_static"],
        "event_wins": wins >= int(gate["minimum_event_wins"]),
        "mean_reports": protocol["mean_payload_reports_per_step"] == gate["required_reports_per_step"],
        "p95_reports": protocol["p95_payload_reports_per_step"] <= gate["maximum_payload_reports_p95"],
        "peak_reports": protocol["maximum_payload_reports_per_step"] <= gate["maximum_payload_reports_peak"],
        "stop_broadcasts": protocol["maximum_stop_broadcasts_per_step"] <= gate["maximum_stop_broadcasts_per_step"],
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
    decoder_improves = candidate["mean_localization_hops"] < candidate["maximum_sensor_mean_hops"]
    decision = (
        "PROMOTE_EXPLICIT_CONTENTION_AND_CENSORED_GRAPH_ESTIMATOR"
        if all(checks.values())
        else "REWORK_PAID_COMMON_FACTOR" if decoder_improves else "PIVOT_MATCHED_BUDGET_LEAK_DETECTION"
    )
    return {
        "decision": decision,
        "strongest_legal_static": reference_name,
        "candidate_gain": float(gain),
        "event_case_gains": case_gain.tolist(),
        "event_wins": wins,
        "placebo_gain": float(placebo_gain),
        "true_minus_placebo_gain": float(gain - placebo_gain),
        "decoder_improves_candidate": decoder_improves,
        "checks": checks,
    }


def run_ordered_graph_pilot(data: BattLeDIMData, config: dict[str, Any]) -> dict[str, Any]:
    events = sorted(data.leak_events, key=lambda event: event.ten_percent_step)
    fit_count = int(config["split"]["fit_events"])
    fit_events, validation_events = events[:fit_count], events[fit_count:]
    if len(fit_events) != 8 or len(validation_events) != 6:
        raise ValueError("BattLeDIM ordered-graph event roster changed")
    predictor = config["predictor"]
    reporting = config["ordered_reporting"]
    decoder = config["decoder"]
    values = data.sensors.x[:, :, 0]
    fit_stop = validation_events[0].ten_percent_step
    season = int(predictor["season_steps"])
    scores = causal_seasonal_innovations(
        values,
        season_steps=season,
        fit_stop=fit_stop,
        alpha=float(predictor["alpha"]),
        minimum_scale=float(predictor["minimum_scale_m"]),
    )
    window = int(reporting["event_window_steps"])
    k = int(reporting["reports_per_step"])
    all_mask = np.ones_like(scores, dtype=bool)
    fit_all_maxima = received_event_maxima(scores, all_mask, fit_events, window=window)
    scale_rows = []
    scale_payloads = {}
    for length_scale in decoder["length_scale_grid_hops"]:
        signatures, fit_errors, link_ids = graph_dictionary(data, fit_events, length_scale=float(length_scale))
        arm = graph_arm("fit_all_node", fit_all_maxima, signatures, fit_errors, link_ids, minimum_sensors=int(decoder["minimum_distinct_sensors"]))
        scale_rows.append({"length_scale_hops": float(length_scale), "fit_mean_localization_hops": arm["mean_localization_hops"]})
        scale_payloads[float(length_scale)] = (signatures, link_ids)
    selected_scale = min(scale_rows, key=lambda row: (row["fit_mean_localization_hops"], row["length_scale_hops"]))["length_scale_hops"]
    signatures, link_ids = scale_payloads[selected_scale]
    _, fit_errors, _ = graph_dictionary(data, fit_events, length_scale=selected_scale)
    _, validation_errors, _ = graph_dictionary(data, validation_events, length_scale=selected_scale)
    minimum_sensors = int(decoder["minimum_distinct_sensors"])

    static_subset = exact_decoder_static_subset(fit_all_maxima, signatures, fit_errors, k=k)
    network_distances, _ = _network_distances(data)
    topology_center = _topology_subset(network_distances, k, "center")
    topology_median = _topology_subset(network_distances, k, "median")
    subsets = {
        "decoder_fit_static_k4": static_subset,
        "topology_k_center_static_k4": topology_center,
        "topology_k_median_static_k4": topology_median,
    }

    bin_rows = []
    bin_payloads = {}
    for bins in reporting["priority_bin_grid"]:
        edges = fit_priority_edges(scores, start=season, stop=fit_stop, bins=int(bins))
        mask, completion = ordered_report_mask(scores, priority_edges=edges, reports_per_step=k)
        maxima = received_event_maxima(scores, mask, fit_events, window=window)
        arm = graph_arm("fit_ordered", maxima, signatures, fit_errors, link_ids, minimum_sensors=minimum_sensors)
        row = {
            "priority_bins": int(bins),
            "fit_mean_localization_hops": arm["mean_localization_hops"],
            "fit_mean_completion_slots": float(np.mean(completion[season:fit_stop])),
        }
        bin_rows.append(row)
        bin_payloads[int(bins)] = (edges, mask, completion)
    selected_bins = min(bin_rows, key=lambda row: (row["fit_mean_localization_hops"], row["fit_mean_completion_slots"], row["priority_bins"]))["priority_bins"]
    edges, candidate_mask, completion_slots = bin_payloads[selected_bins]
    candidate_maxima = received_event_maxima(scores, candidate_mask, validation_events, window=window)
    candidate = graph_arm("ordered_priority_graph", candidate_maxima, signatures, validation_errors, link_ids, minimum_sensors=minimum_sensors)

    static_masks = {}
    controls = {}
    placebo_controls = {}
    for name, subset in subsets.items():
        mask = np.zeros_like(scores, dtype=bool)
        mask[:, list(subset)] = True
        static_masks[name] = mask
        maxima = received_event_maxima(scores, mask, validation_events, window=window)
        controls[name] = graph_arm(name, maxima, signatures, validation_errors, link_ids, minimum_sensors=minimum_sensors)
        placebo = received_event_maxima(scores, mask, validation_events, window=window, shift=-season)
        placebo_controls[name] = graph_arm(name, placebo, signatures, validation_errors, link_ids, minimum_sensors=minimum_sensors)
        controls[name]["subset"] = list(subset)
        placebo_controls[name]["subset"] = list(subset)

    threshold = fit_report_threshold(scores, start=season, stop=fit_stop, target_reports=k)
    candidate.update(_mask_detection(scores, candidate_mask, validation_events, window=window, threshold=threshold))
    for name, mask in static_masks.items():
        controls[name].update(_mask_detection(scores, mask, validation_events, window=window, threshold=threshold))
    placebo_maxima = received_event_maxima(scores, candidate_mask, validation_events, window=window, shift=-season)
    placebo_candidate = graph_arm("ordered_priority_graph", placebo_maxima, signatures, validation_errors, link_ids, minimum_sensors=minimum_sensors)

    validation_sensor_hops = _leak_hops(data, validation_events, network_distances, {node: index for index, node in enumerate(data.hydraulic_nodes)})
    max_sensor_losses = []
    for row, maxima in enumerate(candidate_maxima):
        sensor = int(np.nanargmax(maxima))
        max_sensor_losses.append(int(validation_sensor_hops[row, sensor]))
    candidate["maximum_sensor_localization_hops"] = max_sensor_losses
    candidate["maximum_sensor_mean_hops"] = float(np.mean(max_sensor_losses))

    illegal_mask = exact_top_k_mask(scores, k)
    illegal_maxima = received_event_maxima(scores, illegal_mask, validation_events, window=window)
    illegal_top_k = graph_arm("illegal_exact_current_top_k4", illegal_maxima, signatures, validation_errors, link_ids, minimum_sensors=minimum_sensors)
    all_node_maxima = received_event_maxima(scores, all_mask, validation_events, window=window)
    illegal_all = graph_arm("illegal_all_node_graph_decoder", all_node_maxima, signatures, validation_errors, link_ids, minimum_sensors=minimum_sensors)
    local_mask = scores >= threshold
    local_maxima = received_event_maxima(scores, local_mask, validation_events, window=window)
    local_threshold = graph_arm("prior_independent_local_threshold", local_maxima, signatures, validation_errors, link_ids, minimum_sensors=minimum_sensors)

    protocol = {
        "reports_per_step": k,
        "mean_payload_reports_per_step": float(np.mean(np.sum(candidate_mask[fit_stop:], axis=1))),
        "p95_payload_reports_per_step": float(np.quantile(np.sum(candidate_mask[fit_stop:], axis=1), 0.95)),
        "maximum_payload_reports_per_step": int(np.max(np.sum(candidate_mask[fit_stop:], axis=1))),
        "stop_broadcasts_per_step": 1,
        "maximum_stop_broadcasts_per_step": 1,
        "mean_completion_slots": float(np.mean(completion_slots[fit_stop:])),
        "p95_completion_slots": float(np.quantile(completion_slots[fit_stop:], 0.95)),
        "maximum_completion_slots": int(np.max(completion_slots[fit_stop:])),
        "collisions": 0,
    }
    gate = evaluate_ordered_graph_gate(
        candidate=candidate,
        controls=controls,
        placebo_candidate=placebo_candidate,
        placebo_controls=placebo_controls,
        protocol=protocol,
        gate=config["gate"],
    )
    return {
        "schema": "autorole.battledim-ordered-graph-result.v1",
        "source_scope": "2018_development_only_2019_unopened",
        "fit_event_ids": [event.pipe_id for event in fit_events],
        "validation_event_ids": [event.pipe_id for event in validation_events],
        "selected_length_scale_hops": selected_scale,
        "decoder_scale_fit_rows": scale_rows,
        "selected_priority_bins": selected_bins,
        "priority_bin_fit_rows": bin_rows,
        "priority_edges": edges.tolist(),
        "detection_threshold": threshold,
        "candidate": candidate,
        "controls": controls,
        "prior_local_threshold": local_threshold,
        "placebo_candidate": placebo_candidate,
        "placebo_controls": placebo_controls,
        "diagnostics": {
            "illegal_exact_current_top_k4": illegal_top_k,
            "illegal_all_node_graph_decoder": illegal_all,
        },
        "protocol": protocol,
        "gate": gate,
        "boundaries": config["boundaries"],
    }


__all__ = [
    "LEGAL_STATIC_CONTROLS",
    "decode_graph_signatures",
    "evaluate_ordered_graph_gate",
    "exact_decoder_static_subset",
    "exact_top_k_mask",
    "fit_priority_edges",
    "graph_dictionary",
    "load_ordered_graph_config",
    "ordered_report_mask",
    "received_event_maxima",
    "run_ordered_graph_pilot",
]
