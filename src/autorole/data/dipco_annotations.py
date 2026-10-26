"""Evaluator-private preparation of provided DiPCo utterance interval occupancy."""
from __future__ import annotations

import re

import numpy as np

_TIME = re.compile(r"^(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?$")
_HALF_US_PER_SAMPLE = 125  # 62.5 microseconds at 16 kHz


def _half_microseconds(text: str) -> int:
    if not isinstance(text, str) or not (match := _TIME.fullmatch(text)):
        raise ValueError("timestamp must be HH:MM:SS.fraction (at most 6 digits)")
    hour, minute, second = (int(match.group(i)) for i in range(1, 4))
    if hour >= 24 or minute >= 60 or second >= 60:
        raise ValueError("timestamp outside day")
    fraction = (match.group(4) or "").ljust(6, "0")
    return 2 * ((hour * 3600 + minute * 60 + second) * 1_000_000 + int(fraction))


def _node_time(record: dict, node: str, edge: str) -> str | None:
    direct = record.get(f"{node}_{edge}")
    nested = record.get(node)
    if direct is not None:
        return direct
    return nested.get(edge) if isinstance(nested, dict) else None


def _union(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def prepare_reference_intervals(
    records: list[dict], seconds: int = 180, sample_rate: int = 16_000,
    speakers: tuple[str, ...] = ("P05", "P06", "P07", "P08"),
    nodes: tuple[str, ...] = ("U01", "U02", "U03"),
) -> dict[str, object]:
    """Build 1 s evaluator-only occupancy at close-minus-one-sample reference times.

    Each row has ``speaker``, ``start``, and ``end`` close-talk timestamps. All
    requested node endpoints are required for prefix rows, as direct or nested fields.
    Word, sex, language, noise, laugh, and intelligibility fields are intentionally ignored.
    """
    if not isinstance(records, list) or seconds <= 0 or sample_rate != 16_000:
        raise ValueError("records list, positive seconds, and fixed 16 kHz clock required")
    prefix_end = seconds * 2_000_000
    by_speaker = {speaker: [] for speaker in speakers}
    parsed_rows = union_rows = node_endpoint_rows = 0
    deltas: list[int] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("annotation row must be a dictionary")
        start, end = _half_microseconds(record.get("start")), _half_microseconds(record.get("end"))
        if start >= end:
            raise ValueError("utterance interval must have start < end")
        if end <= 0 or start >= prefix_end:
            continue
        speaker = record.get("speaker")
        if speaker not in by_speaker:
            raise ValueError("prefix-intersecting row has disallowed speaker")
        parsed_rows += 1
        by_speaker[speaker].append((max(start, 0), min(end, prefix_end)))
        for node in nodes:
            values = [_node_time(record,node,edge) for edge in ("start","end")]
            if any(value is None for value in values):
                raise ValueError("complete node endpoints required for every prefix row")
            node_start,node_end=(_half_microseconds(value) for value in values)
            if node_start>=node_end:raise ValueError("node interval must have start < end")
            deltas.extend((abs(node_start-start),abs(node_end-end)));node_endpoint_rows+=2
    merged = {speaker: _union(intervals) for speaker, intervals in by_speaker.items()}
    union_rows = sum(len(intervals) for intervals in merged.values())
    close_ticks = np.arange(1, seconds + 1, dtype=np.int64) * sample_rate - 1
    close_ticks *= _HALF_US_PER_SAMPLE
    counts = np.zeros(seconds, dtype=np.int16)
    for intervals in merged.values():
        for start, end in intervals:
            counts += ((close_ticks >= start) & (close_ticks < end)).astype(np.int16)
    targets = np.minimum(counts, 2).astype(np.int16)
    classes = {str(label): int(np.count_nonzero(targets == label)) for label in range(3)}
    return {
        "reference_count": counts, "target_ids": targets,
        "metadata": {
            "label": "provided utterance-interval occupancy",
            "target_cap": "2plus", "ticks": seconds, "sample_rate_hz": sample_rate,
            "reference_tick": "close_minus_one_sample", "interval_semantics": "half_open",
            "provided_rows_prefix_intersecting": parsed_rows, "union_rows": union_rows,
            "class_counts": classes, "allowed_speakers": list(speakers), "nodes": list(nodes),
            "node_endpoint_rows": node_endpoint_rows,
            "max_abs_node_delta_half_microseconds": max(deltas, default=0),
            "max_abs_node_delta_seconds": max(deltas, default=0) / 2_000_000,
            "whole_fine_JSON_access": "opened_by_caller_required; caller declares source session; no blind-access claim",
            "not_instantaneous_speech_truth": True, "actor_labels_or_history_used": False,
            "word_sex_language_noise_laugh_unintelligible_features_used": False,
            "all_provided_utterance_rows_included_regardless_of_tags": True,
        },
    }


__all__ = ["prepare_reference_intervals"]
