"""Circular label-location diagnostics for the BATADAL K=4 oracle gap.

The alarm traces are frozen before this module sees attack locations.  Rotating
the seven windows therefore measures accidental temporal alignment without
refitting a detector, threshold, subset, persistence rule, or alarm trace.
It is an exploratory anti-alignment diagnostic, not a confirmatory randomization
test: the consumed trace is seasonal and circular exchangeability is unproven.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from autorole.data.batadal import BatadalAttackInterval


def _circular_window_mask(
    length: int, starts: np.ndarray, durations: np.ndarray
) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    for start, duration in zip(starts, durations, strict=True):
        indices = (int(start) + np.arange(int(duration), dtype=np.int64)) % length
        if np.any(mask[indices]):
            raise ValueError("BATADAL circular attack windows overlap")
        mask[indices] = True
    return mask


def _distance_to_next_circular_event(events: np.ndarray) -> np.ndarray:
    traces = np.asarray(events, dtype=bool)
    if traces.ndim != 2 or traces.shape[1] < 1:
        raise ValueError("BATADAL circular event traces are invalid")
    candidates, length = traces.shape
    result = np.full((candidates, length), length, dtype=np.int32)
    positions = np.arange(length, dtype=np.int64)
    for candidate in range(candidates):
        observed = np.flatnonzero(traces[candidate])
        if not observed.size:
            continue
        insertion = np.searchsorted(observed, positions, side="left")
        following = np.empty(length, dtype=np.int64)
        present = insertion < len(observed)
        following[present] = observed[insertion[present]]
        following[~present] = observed[0] + length
        result[candidate] = (following - positions).astype(np.int32)
    return result


def _circular_window_sums(traces: np.ndarray, starts: np.ndarray, width: int) -> np.ndarray:
    values = np.asarray(traces, dtype=np.int32)
    if values.ndim != 2 or width < 1 or width > values.shape[1]:
        raise ValueError("BATADAL circular window-sum inputs are invalid")
    doubled = np.concatenate((values, values), axis=1)
    prefix = np.concatenate(
        (
            np.zeros((len(values), 1), dtype=np.int32),
            np.cumsum(doubled, axis=1, dtype=np.int32),
        ),
        axis=1,
    )
    return prefix[:, starts + width] - prefix[:, starts]


def circular_oracle_gap_diagnostic(
    active_traces: np.ndarray,
    emitted_traces: np.ndarray,
    subsets: Iterable[tuple[int, ...]],
    thresholds: np.ndarray,
    intervals: Iterable[BatadalAttackInterval],
) -> dict[str, Any]:
    """Evaluate actual and all nonzero common circular window rotations.

    Candidate rows must already be in lexical subset order.  Offset zero is the
    observed schedule; offsets 1..T-1 form the frozen anti-alignment reference.
    """

    active = np.asarray(active_traces, dtype=bool)
    emitted = np.asarray(emitted_traces, dtype=bool)
    roster = tuple(subsets)
    limits = np.asarray(thresholds, dtype=np.float64)
    attacks = tuple(intervals)
    if (
        active.ndim != 2
        or emitted.shape != active.shape
        or len(roster) != active.shape[0]
        or limits.shape != (active.shape[0],)
        or len(attacks) != 7
        or not np.all(np.isfinite(limits))
        or roster != tuple(sorted(roster))
        or len(set(roster)) != len(roster)
    ):
        raise ValueError("BATADAL circular oracle inputs are invalid")
    candidate_count, length = active.shape
    starts = np.asarray([event.start_step for event in attacks], dtype=np.int64)
    durations = np.asarray([event.duration_hours for event in attacks], dtype=np.int32)
    if (
        np.any(starts < 0)
        or np.any(starts >= length)
        or np.any(durations < 1)
        or np.any(durations > length)
    ):
        raise ValueError("BATADAL circular attack schedule is invalid")
    _circular_window_mask(length, starts, durations)

    offsets = np.arange(length, dtype=np.int64)
    next_event = _distance_to_next_circular_event(emitted)
    event_count = len(attacks)
    delays = np.empty((event_count, candidate_count, length), dtype=np.int32)
    hits = np.empty_like(delays, dtype=bool)
    active_hours = np.empty_like(delays, dtype=np.int32)
    emitted_inside = np.zeros((candidate_count, length), dtype=np.int32)
    for event_index, (start, duration) in enumerate(
        zip(starts, durations, strict=True)
    ):
        shifted_starts = (start + offsets) % length
        distance = next_event[:, shifted_starts]
        hits[event_index] = distance < duration
        delays[event_index] = np.minimum(distance, duration)
        active_hours[event_index] = _circular_window_sums(
            active, shifted_starts, int(duration)
        )
        emitted_inside += _circular_window_sums(
            emitted, shifted_starts, int(duration)
        )
    false_events = np.sum(emitted, axis=1, dtype=np.int32)[:, None] - emitted_inside
    if np.any(false_events < 0):
        raise ValueError("BATADAL shifted windows double-count emitted alarms")

    lexical = np.broadcast_to(
        np.arange(candidate_count, dtype=np.int32)[:, None],
        (candidate_count, length),
    )
    selected_by_event = np.empty((event_count, length), dtype=np.int32)
    selected_delays = np.empty((event_count, length), dtype=np.int32)
    for event_index in range(event_count):
        ordering = np.lexsort(
            (
                lexical,
                false_events,
                -active_hours[event_index],
                delays[event_index],
                ~hits[event_index],
            ),
            axis=0,
        )
        selected_by_event[event_index] = ordering[0]
        selected_delays[event_index] = np.take_along_axis(
            delays[event_index], ordering[:1], axis=0
        )[0]

    misses = np.sum(~hits, axis=0, dtype=np.int32)
    delay_sum = np.sum(delays, axis=0, dtype=np.int32)
    total_active = np.sum(active_hours, axis=0, dtype=np.int32)
    global_order = np.lexsort(
        (lexical, false_events, -total_active, delay_sum, misses), axis=0
    )
    global_selected = global_order[0]
    global_delays = np.empty((event_count, length), dtype=np.int32)
    for event_index in range(event_count):
        global_delays[event_index] = np.take_along_axis(
            delays[event_index], global_order[:1], axis=0
        )[0]

    normalized_gap = np.mean(
        (global_delays - selected_delays) / durations[:, None], axis=0
    )
    observed_gap = float(normalized_gap[0])
    null = normalized_gap[1:]
    p_value = float((1 + np.sum(null >= observed_gap)) / length)
    null_p95 = float(np.quantile(null, 0.95, method="higher"))

    actual_global = int(global_selected[0])
    actual_event_candidates = selected_by_event[:, 0]
    global_hits = hits[:, actual_global, 0]
    global_active = active_hours[:, actual_global, 0]
    global_false = int(false_events[actual_global, 0])
    selected_rows = []
    for event_index, (event, candidate) in enumerate(
        zip(attacks, actual_event_candidates, strict=True)
    ):
        index = int(candidate)
        selected_rows.append(
            {
                "attack_id": event.attack_id,
                "subset": list(roster[index]),
                "threshold": float(limits[index]),
                "hit": bool(hits[event_index, index, 0]),
                "operational_censored_delay_hours": int(
                    delays[event_index, index, 0]
                ),
                "active_hours_within_interval": int(
                    active_hours[event_index, index, 0]
                ),
                "global_nonattack_emitted_alarms": int(false_events[index, 0]),
            }
        )
    selected_actual_delays = selected_delays[:, 0]
    selected_actual_hits = np.asarray(
        [row["hit"] for row in selected_rows], dtype=bool
    )
    return {
        "subsets_evaluated": candidate_count,
        "best_global_fixed": {
            "subset": list(roster[actual_global]),
            "threshold": float(limits[actual_global]),
            "operational_episode_hits": global_hits.tolist(),
            "operational_censored_delay_hours": global_delays[:, 0].tolist(),
            "operational_mean_censored_delay_hours": float(
                np.mean(global_delays[:, 0])
            ),
            "detection_failures": int(np.sum(~global_hits)),
            "active_hours_within_intervals": global_active.tolist(),
            "global_nonattack_emitted_alarms": global_false,
            "deployable": False,
        },
        "selected_per_attack": selected_rows,
        "operational_episode_hits": selected_actual_hits.tolist(),
        "operational_episode_recall": float(np.mean(selected_actual_hits)),
        "operational_censored_delay_hours": selected_actual_delays.tolist(),
        "operational_mean_censored_delay_hours": float(
            np.mean(selected_actual_delays)
        ),
        "detection_failures": int(np.sum(~selected_actual_hits)),
        "observed_normalized_delay_advantage": observed_gap,
        "shift_diagnostic": {
            "interpretation": "exploratory_circular_label_location_anti_alignment_only",
            "offset_zero_is_observed": True,
            "nonzero_common_offsets_evaluated": length - 1,
            "add_one_p_value": p_value,
            "null_p95_higher": null_p95,
            "observed_exceeds_null_p95": bool(observed_gap > null_p95),
            "gap_by_common_offset": normalized_gap.tolist(),
        },
    }


__all__ = ["circular_oracle_gap_diagnostic"]
