"""Metrics and matched comparisons for the EPA persistent-slot pilot."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping

import numpy as np

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import LabelData, average_precision
from autorole.data.epa_aqs_pm25_priority_access_experiment import _monthly_ap
from autorole.data.epa_aqs_pm25_sentinel_model import full_onset_risk
from autorole.data.epa_aqs_pm25_task_conflict_slots import replay_fixed_slots


MECHANISMS = ("fit_task_conflict", "geometry_far", "public_hash", "unique_ceiling")
MATCHED_CONTROLS = ("geometry_far", "public_hash")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _score_vector(length: int, indices: np.ndarray, values: np.ndarray) -> np.ndarray:
    result = np.full(length, np.nan)
    result[indices] = values
    return result


def complete_observed_event_episodes(
    event: np.ndarray, complete: np.ndarray,
) -> tuple[tuple[tuple[int, int], ...], int]:
    """Return fully observed episodes with observable onsets and censor count.

    An episode starts only after an observed complete non-event hour. A gap or
    end-of-trace before an observed negative hour right-censors that episode;
    a post-gap continuation is never relabeled as a new independent episode.
    """
    event = np.asarray(event)
    complete = np.asarray(complete)
    if (
        event.dtype != np.bool_
        or complete.dtype != np.bool_
        or event.ndim != 1
        or event.shape != complete.shape
    ):
        raise ValueError("EPA task-conflict episode masks must be aligned bool vectors")
    starts = np.flatnonzero(
        event[1:] & complete[1:] & complete[:-1] & ~event[:-1]
    ) + 1
    episodes: list[tuple[int, int]] = []
    censored = 0
    for start in starts.tolist():
        stop = start
        while stop < len(event) and complete[stop] and event[stop]:
            stop += 1
        if stop < len(event) and complete[stop] and not event[stop]:
            episodes.append((start, stop))
        else:
            censored += 1
    return tuple(episodes), censored


def _paired_interval(values: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or len(values) < 3 or not np.isfinite(values).all():
        raise ValueError("EPA task-conflict paired month vector is invalid")
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(samples, len(values)))].mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _seed(base: int, field: str, control: str) -> int:
    return base + int.from_bytes(
        hashlib.sha256(f"{field}/{control}".encode()).digest()[:4], "big"
    )


def replay_row(
    field: str,
    role: str,
    mechanism: str,
    trace: EPAAQSFieldTrace,
    label: LabelData,
    assignment: np.ndarray,
    assignment_sha256: str,
    config: Mapping[str, object],
) -> tuple[dict[str, object], np.ndarray]:
    task = _mapping(config["task"], "task")
    access = _mapping(config["access"], "access")
    statistics = _mapping(config["statistics"], "statistics")
    indices = np.flatnonzero(label.node_valid.all(axis=1))
    severity = label.severity[indices]
    if not np.isfinite(severity).all():
        raise ValueError("EPA task-conflict replay read unavailable severity")
    high = np.asarray(
        severity >= float(task["semantic_crossing_threshold"]), dtype=np.bool_
    )
    replay = replay_fixed_slots(
        high, assignment, max_reports=int(task["maximum_useful_reports"])
    )
    scores = np.asarray([
        min(float(severity[row, node]) for node in delivered)
        if len(delivered) == 2 else 0.0
        for row, delivered in enumerate(replay.delivered_nodes)
    ])
    full_scores = _score_vector(len(trace.timestamps_gmt), indices, scores)
    state_valid = label.node_valid.all(axis=1) & np.isfinite(full_scores)
    risk, onset = full_onset_risk(label)
    onset_valid = risk & np.isfinite(full_scores)
    triggered = full_scores >= 1.0
    episodes, censored_episodes = complete_observed_event_episodes(
        label.field_event, state_valid
    )
    delays = []
    for start, stop in episodes:
        seen = np.flatnonzero(triggered[start:stop])
        delays.append(None if not len(seen) else int(seen[0]))

    nodes = len(trace.node_ids)
    frame_bytes = int(task["score_and_value_payload_bytes"]) + int(
        access["frame_overhead_bytes"]
    )
    close_bytes = int(access["frame_overhead_bytes"]) + math.ceil(nodes / 8)
    attempted = delivered = collided = suppressed = peer_receives = 0
    per_attempted = np.zeros(nodes, dtype=np.int64)
    per_delivered = np.zeros(nodes, dtype=np.int64)
    per_listener = np.zeros(nodes, dtype=np.int64)
    per_rx = np.zeros(nodes, dtype=np.int64)
    digest = hashlib.sha256(assignment_sha256.encode())
    for row, high_row in enumerate(high):
        delivered_nodes = replay.delivered_nodes[row]
        collided_nodes = replay.collided_nodes[row]
        attempted_nodes = delivered_nodes + collided_nodes
        attempted += len(attempted_nodes)
        delivered += len(delivered_nodes)
        collided += len(collided_nodes)
        per_attempted[list(attempted_nodes)] += 1
        per_delivered[list(delivered_nodes)] += 1
        elapsed = int(replay.elapsed_slots[row])
        high_nodes = np.flatnonzero(high_row)
        per_listener[high_nodes] += np.minimum(assignment[high_nodes], elapsed)
        suppressed_nodes = tuple(
            int(node) for node in high_nodes if int(assignment[node]) >= elapsed
        )
        suppressed += len(suppressed_nodes)
        if suppressed_nodes:
            per_rx[list(suppressed_nodes)] += close_bytes
        for node in delivered_nodes:
            later = np.flatnonzero(high_row & (assignment > assignment[node]))
            per_rx[later] += frame_bytes
            peer_receives += len(later)
        digest.update(json.dumps(
            [int(indices[row]), list(delivered_nodes), list(collided_nodes),
             suppressed_nodes, elapsed, int(replay.early_close[row]), float(scores[row])],
            separators=(",", ":"), allow_nan=False,
        ).encode())
    close_rounds = int(replay.early_close.sum())
    event_positive = label.field_event & state_valid
    onset_positive = onset & onset_valid
    state_triggered = triggered & state_valid
    onset_triggered = triggered & onset_valid
    runtime_bytes = (
        attempted * frame_bytes + delivered * frame_bytes + peer_receives * frame_bytes
        + close_rounds * close_bytes + suppressed * close_bytes
    )
    row = {
        "field": field,
        "role": role,
        "mechanism": mechanism,
        "assignment": assignment.tolist(),
        "assignment_sha256": assignment_sha256,
        "slots": int(assignment.max()) + 1,
        "slot_loads": np.bincount(assignment).tolist(),
        "trace_sha256": digest.hexdigest(),
        "decision_hours": len(indices),
        "event_positive_hours": int(event_positive.sum()),
        "onsets": int(onset_positive.sum()),
        "event_state_average_precision": average_precision(
            label.field_event, full_scores, state_valid
        ),
        "onset_average_precision": average_precision(onset, full_scores, onset_valid),
        "event_precision_at_semantic_threshold": float(
            np.sum(state_triggered & label.field_event) / max(int(state_triggered.sum()), 1)
        ),
        "event_recall_at_semantic_threshold": float(
            np.sum(state_triggered & label.field_event) / int(event_positive.sum())
        ),
        "event_false_alarm_rate_at_semantic_threshold": float(
            np.sum(state_triggered & ~label.field_event)
            / int(np.sum(state_valid & ~label.field_event))
        ),
        "onset_precision_at_semantic_threshold": float(
            np.sum(onset_triggered & onset) / max(int(onset_triggered.sum()), 1)
        ),
        "onset_recall_at_semantic_threshold": float(
            np.sum(onset_triggered & onset) / int(onset_positive.sum())
        ),
        "onset_false_alarm_rate_at_semantic_threshold": float(
            np.sum(onset_triggered & ~onset) / int(np.sum(onset_valid & ~onset))
        ),
        "complete_onset_episodes": len(episodes),
        "right_censored_onset_episodes": censored_episodes,
        "complete_episodes_detected_at_hours": {
            str(hour): sum(delay is not None and delay <= hour for delay in delays)
            for hour in statistics["onset_detection_hours"]  # type: ignore[index]
        },
        "complete_episodes_never_detected": sum(delay is None for delay in delays),
        "high_node_rounds": int(high.sum()),
        "data_frame_bytes": frame_bytes,
        "close_frame_bytes": close_bytes,
        "attempted_frames": attempted,
        "delivered_frames": delivered,
        "collided_frames": collided,
        "collision_slots": int(replay.collision_slots.sum()),
        "access_underfilled_event_steps": int(replay.underfill.sum()),
        "early_close_rounds": close_rounds,
        "suppressed_high_nodes": suppressed,
        "elapsed_minislots": int(replay.elapsed_slots.sum()),
        "sensor_listener_minislots": int(replay.sensor_listener_node_slots.sum()),
        "gateway_listener_minislots": int(replay.gateway_listener_slots.sum()),
        "sensor_data_tx_bytes": attempted * frame_bytes,
        "gateway_data_rx_bytes": delivered * frame_bytes,
        "peer_data_rx_bytes": peer_receives * frame_bytes,
        "gateway_close_tx_bytes": close_rounds * close_bytes,
        "sensor_close_rx_bytes": suppressed * close_bytes,
        "runtime_endpoint_bytes": runtime_bytes,
        "setup_role_bytes": replay.setup_role_bytes,
        "total_endpoint_bytes_including_setup": runtime_bytes + replay.setup_role_bytes,
        "role_switches": replay.role_switches,
        "maximum_sensor_tx_bytes": int(per_attempted.max()) * frame_bytes,
        "maximum_sensor_rx_bytes": int(per_rx.max()),
        "maximum_sensor_listener_minislots": int(per_listener.max()),
        "per_node_attempted_frames": per_attempted.tolist(),
        "per_node_delivered_frames": per_delivered.tolist(),
        "per_node_listener_minislots": per_listener.tolist(),
        "all_node_sensing_ops": nodes * len(indices),
        "all_node_priority_compute_ops": nodes * len(indices),
        "task_admission_eligible": False,
    }
    return row, full_scores


def compare_field(
    field: str,
    trace: EPAAQSFieldTrace,
    label: LabelData,
    rows: Mapping[str, Mapping[str, object]],
    scores: Mapping[str, np.ndarray],
    parent_reproduction: Mapping[str, object],
    config: Mapping[str, object],
) -> dict[str, object]:
    statistics = _mapping(config["statistics"], "statistics")
    decision = _mapping(config["decision"], "decision")
    candidate = "fit_task_conflict"
    months = {
        name: _monthly_ap(
            trace, label, scores[name], int(statistics["minimum_onsets_per_month"])
        )
        for name in MECHANISMS
    }
    if len({tuple(value) for value in months.values()}) != 1:
        raise ValueError("EPA task-conflict month comparisons are not paired")
    if parent_reproduction.get("reproduced") is not True:
        raise ValueError("EPA task-conflict parent control was not reproduced")
    reference_ap = float(parent_reproduction["onset_average_precision"])
    unique_ap = float(rows["unique_ceiling"]["onset_average_precision"])
    candidate_ap = float(rows[candidate]["onset_average_precision"])
    if unique_ap <= reference_ap:
        raise ValueError("EPA task-conflict unique ceiling does not exceed parent control")
    gap = (candidate_ap - reference_ap) / (unique_ap - reference_ap)
    controls = {}
    for control in MATCHED_CONTROLS:
        common = tuple(months[candidate])
        differences = np.asarray([
            months[candidate][month] - months[control][month] for month in common
        ])
        interval = _paired_interval(
            differences,
            int(statistics["paired_month_bootstrap_samples"]),
            _seed(int(statistics["bootstrap_seed"]), field, control),
        )
        controls[control] = {
            "candidate_minus_control_onset_ap": candidate_ap
            - float(rows[control]["onset_average_precision"]),
            "paired_month_mean_difference": float(differences.mean()),
            "paired_month_difference_bootstrap_95": list(interval),
            "positive_months": int(np.sum(differences > 0)),
            "months": len(differences),
            "positive_month_fraction": float(np.mean(differences > 0)),
            "candidate_underfill": int(rows[candidate]["access_underfilled_event_steps"]),
            "control_underfill": int(rows[control]["access_underfilled_event_steps"]),
            "passes": bool(
                candidate_ap > float(rows[control]["onset_average_precision"])
                and interval[0] > 0
                and int(rows[candidate]["access_underfilled_event_steps"])
                <= int(rows[control]["access_underfilled_event_steps"])
            ),
        }
    return {
        "reference_onset_average_precision": reference_ap,
        "unique_onset_average_precision": unique_ap,
        "candidate_onset_average_precision": candidate_ap,
        "candidate_fraction_of_unique_gap_recovered": gap,
        "minimum_required_fraction": float(
            decision["minimum_fraction_of_unique_gap_recovered"]
        ),
        "controls": controls,
        "candidate_beats_both_controls": all(
            bool(value["passes"]) for value in controls.values()
        ),
    }


__all__ = [
    "MATCHED_CONTROLS", "MECHANISMS", "compare_field",
    "complete_observed_event_episodes", "replay_row",
]
