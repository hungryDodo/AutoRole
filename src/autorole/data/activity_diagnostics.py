"""Pure descriptive diagnostics for frozen DiPCo occupancy and feature support."""
from __future__ import annotations

import numpy as np

from autorole.data.dipco_annotations import _half_microseconds, _union


_SECOND = 2_000_000
_CLOSE_MINUS_ONE_SAMPLE = 125


def _key(active):
    return "|".join(active) if active else "none"


def occupancy_diagnostics(records, *, speakers, seconds=180):
    """Describe exact interval occupancy without changing the frozen target."""
    if not isinstance(records, list) or not speakers or not isinstance(seconds, int) or seconds <= 0:
        raise ValueError("records, speakers, and positive seconds are required")
    prefix_end = seconds * _SECOND
    intervals = {speaker: [] for speaker in speakers}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("normalized rows must be dictionaries")
        start, end = _half_microseconds(row.get("start")), _half_microseconds(row.get("end"))
        if start >= end:
            raise ValueError("row requires start < end")
        if end <= 0 or start >= prefix_end:
            continue
        speaker = row.get("speaker")
        if speaker not in intervals:
            raise ValueError("prefix-intersecting row has disallowed PID")
        intervals[speaker].append((max(0, start), min(prefix_end, end)))
    merged = {speaker: _union(value) for speaker, value in intervals.items()}
    endpoints = {0, prefix_end}
    for value in merged.values():
        for start, end in value:
            endpoints.update((start, end))
    endpoints = sorted(endpoints)
    segments = []
    for start, end in zip(endpoints, endpoints[1:]):
        active = tuple(speaker for speaker, value in merged.items() if any(left <= start < right for left, right in value))
        segments.append((start, end, active))
    close = np.arange(1, seconds + 1, dtype=np.int64) * _SECOND - _CLOSE_MINUS_ONE_SAMPLE
    counts = np.zeros(seconds, dtype=np.int16)
    for index, tick in enumerate(close):
        counts[index] = sum(any(start <= tick < end for start, end in value) for value in merged.values())
    target_ids = np.minimum(counts, 2).astype(np.int16)
    events = []
    for point in endpoints[1:-1]:
        before = next(active for start, end, active in segments if end == point)
        after = next(active for start, end, active in segments if start == point)
        if min(len(before), 2) != min(len(after), 2):
            events.append(point)
    changing = np.zeros(seconds, dtype=bool)
    for index, tick in enumerate(close):
        window_start = index * _SECOND
        changing[index] = any(window_start < event <= tick for event in events)
    episodes = []
    run = None
    for start, end, active in segments:
        if len(active) >= 2:
            if run is None:
                run = [start, end, set([active])]
            else:
                run[1] = end; run[2].add(active)
        elif run is not None:
            episodes.append(run); run = None
    if run is not None:
        episodes.append(run)
    episode_rows = []
    for start, end, combinations in episodes:
        ticks = np.flatnonzero((close >= start) & (close < end)).astype(int).tolist()
        episode_rows.append({"start_half_microseconds": start, "end_half_microseconds": end,
                             "duration_seconds": (end - start) / _SECOND, "close_tick_indices": ticks,
                             "active_speaker_combinations": [list(value) for value in sorted(combinations)]})
    combinations = {}
    for start, end, active in segments:
        key = _key(active)
        row = combinations.setdefault(key, {"speakers": list(active), "segments": 0,
                                            "duration_half_microseconds": 0, "close_tick_count": 0,
                                            "episode_count": 0})
        row["segments"] += 1; row["duration_half_microseconds"] += end - start
        row["close_tick_count"] += int(np.count_nonzero((close >= start) & (close < end)))
    for episode in episode_rows:
        combinations_seen = {tuple(value) for value in episode["active_speaker_combinations"]}
        for active in combinations_seen:
            combinations[_key(active)]["episode_count"] += 1
    for row in combinations.values():
        row["duration_seconds"] = row["duration_half_microseconds"] / _SECOND
    classes = {str(label): int(np.count_nonzero(target_ids == label)) for label in range(3)}
    stable_classes = {str(label): int(np.count_nonzero((target_ids == label) & ~changing)) for label in range(3)}
    changing_classes = {str(label): int(np.count_nonzero((target_ids == label) & changing)) for label in range(3)}
    return {"target_ids": target_ids, "changing_window_mask": changing, "reference_counts": counts,
            "union_intervals": merged, "cap_change_events_half_microseconds": events,
            "continuous_overlap_episodes": episode_rows, "combination_segments": combinations,
            "stable_window_count": int(np.count_nonzero(~changing)), "changing_window_count": int(changing.sum()),
            "class_counts": classes, "stable_class_counts": stable_classes, "changing_class_counts": changing_classes,
            "all_annotation_tags_ignored_as_features_but_rows_included": True,
            "target_semantics": "close_minus_one_sample capped occupancy; changing mask is any in-window cap transition"}


def _nearest(query, candidates, candidate_ids=None, query_ids=None):
    distances, indices = [], []
    for start in range(0, len(query), 256):
        chunk = query[start:start + 256]
        squared = np.sum((chunk[:, None, :] - candidates[None, :, :]) ** 2, axis=2)
        if candidate_ids is not None:
            allowed = query_ids[start:start + len(chunk), None] != candidate_ids[None, :]
            squared = np.where(allowed, squared, np.inf)
        chosen = np.argmin(squared, axis=1)
        values = squared[np.arange(len(chunk)), chosen]
        if not np.isfinite(values).all():
            raise ValueError("each FIT query needs another tick")
        distances.append(np.sqrt(values)); indices.append(chosen)
    return np.concatenate(distances), np.concatenate(indices)


def nearest_support(fit, dev, fit_tick_ids, *, quantile=.95):
    """Describe nearest frozen FIT support, excluding every same-tick FIT row."""
    fit, dev, ids = np.asarray(fit, dtype=np.float64), np.asarray(dev, dtype=np.float64), np.asarray(fit_tick_ids)
    if (fit.ndim != 2 or dev.ndim != 2 or not len(fit) or not len(dev) or fit.shape[1] != dev.shape[1]
            or ids.shape != (len(fit),) or not np.isfinite(fit).all() or not np.isfinite(dev).all()
            or not np.isfinite(quantile) or not 0 <= quantile <= 1):
        raise ValueError("finite nonempty two-dimensional inputs and quantile are required")
    fit_distance, fit_index = _nearest(fit, fit, ids, ids)
    dev_distance, dev_index = _nearest(dev, fit)
    threshold = float(np.quantile(fit_distance, quantile, method="linear"))
    def stats(values, outside):
        return {"median": float(np.median(values)), "p90": float(np.quantile(values, .9, method="linear")),
                "max": float(values.max()), "outside_fraction": float(np.mean(outside))}
    return {"FIT_leave_tick_out_distance": fit_distance, "FIT_nearest_indices": fit_index,
            "DEV_distance": dev_distance, "DEV_nearest_indices": dev_index, "threshold": threshold,
            "DEV_outside_mask": dev_distance > threshold, "FIT_statistics": stats(fit_distance, fit_distance > threshold),
            "DEV_statistics": stats(dev_distance, dev_distance > threshold),
            "interpretation": "descriptive support distance, not a probability or label-based threshold"}


__all__ = ["nearest_support", "occupancy_diagnostics"]
