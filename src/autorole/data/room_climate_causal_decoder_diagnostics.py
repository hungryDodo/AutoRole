"""Outcome-only diagnostics for fixed Room Climate report traces."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from autorole.data.room_climate_event_code import encode_event_code
from autorole.data.room_climate_timing_content import SparseReportTrace


def trace_transition_diagnostic(
    traces: Sequence[SparseReportTrace], horizon_s: float
) -> dict:
    transitions = covered = first_correct = 0
    up = down = up_covered = down_covered = up_correct = down_correct = 0
    delays = []
    mark_counts = {
        key: np.zeros(6, dtype=np.int64)
        for key in ("stable_0", "stable_1", "after_up", "after_down")
    }
    for trace in traces:
        labels = trace.labels.astype(bool)
        regimes = np.asarray(
            ["stable_1" if value else "stable_0" for value in labels], dtype=object
        )
        indices = np.arange(len(labels))
        for start in np.flatnonzero(labels[1:] != labels[:-1]) + 1:
            target = bool(labels[start])
            stop = np.searchsorted(
                trace.absolute_time_ms,
                int(trace.absolute_time_ms[start] + horizon_s * 1000.0),
            )
            regimes[start:stop] = "after_up" if target else "after_down"
            reports = np.flatnonzero(
                trace.reports & (indices >= start) & (indices < stop)
            )
            transitions += 1
            up += int(target)
            down += int(not target)
            if len(reports):
                covered += 1
                up_covered += int(target)
                down_covered += int(not target)
                row = int(reports[0])
                correct = (trace.payload_values[row, 0] > 0.0) == target
                first_correct += int(correct)
                up_correct += int(correct and target)
                down_correct += int(correct and not target)
                delays.append(
                    (trace.absolute_time_ms[row] - trace.absolute_time_ms[start]) / 1000.0
                )
        for row in np.flatnonzero(trace.reports):
            state, change = (float(value) for value in trace.payload_values[row])
            mark_counts[str(regimes[row])][encode_event_code(state, change)] += 1
    return {
        "transitions": transitions,
        "report_coverage": covered / max(transitions, 1),
        "first_mark_state_agreement": first_correct / max(covered, 1),
        "up_report_coverage": up_covered / max(up, 1),
        "down_report_coverage": down_covered / max(down, 1),
        "up_first_mark_agreement": up_correct / max(up_covered, 1),
        "down_first_mark_agreement": down_correct / max(down_covered, 1),
        "mean_first_report_delay_seconds": float(np.mean(delays)) if delays else None,
        "mark_counts_by_regime": {
            key: value.tolist() for key, value in mark_counts.items()
        },
    }


__all__ = ["trace_transition_diagnostic"]
