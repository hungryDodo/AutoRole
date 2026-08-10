"""Fail-closed interpretation of a bounded PPK2 marker probe.

The digital trace can show that framing was observed or that it was not.  It
cannot, by itself, distinguish wiring, target-reset, logic-reference, firmware
execution, and channel-hold faults.  This module keeps that attribution boundary
explicit so a failed probe is not automatically turned into a human rewiring
request.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from autorole.hardware.ppk2_trace import (
    summarize_ppk2_probe_markers,
    summarize_ppk2_words,
)


@dataclass(frozen=True)
class MarkerProbeDiagnosis:
    classification: str
    marker_valid: bool
    wiring_error_proven: bool
    retry_long_capture: bool
    sample_count: int
    digital_high_sample_counts: tuple[int, ...]
    digital_edge_counts: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def diagnose_marker_probe_words(words: np.ndarray) -> MarkerProbeDiagnosis:
    """Classify one short trace without over-attributing a missing marker."""

    values = np.asarray(words, dtype=np.uint32).reshape(-1)
    trace = summarize_ppk2_words(values)
    markers = summarize_ppk2_probe_markers(values)
    high = trace.digital_high_sample_counts
    edges = trace.digital_edge_counts

    if markers.valid:
        classification = "valid_probe"
    elif high[0] == trace.sample_count and edges[0] == 0 and not any(high[1:]):
        classification = "gate_open_before_capture_or_d0_held_high"
    elif not any(high):
        classification = "marker_firmware_or_digital_activity_not_observed"
    else:
        classification = "unexpected_marker_pattern_requires_agent_diagnosis"

    return MarkerProbeDiagnosis(
        classification=classification,
        marker_valid=markers.valid,
        wiring_error_proven=False,
        retry_long_capture=markers.valid,
        sample_count=trace.sample_count,
        digital_high_sample_counts=high,
        digital_edge_counts=edges,
    )


def diagnose_marker_probe_raw_file(path: str | Path) -> MarkerProbeDiagnosis:
    source = Path(path)
    size = source.stat().st_size
    if size == 0:
        raise ValueError("PPK2 raw trace is empty")
    if size % 4:
        raise ValueError("PPK2 raw trace byte count is not divisible by four")
    return diagnose_marker_probe_words(np.memmap(source, mode="r", dtype="<u4"))


__all__ = [
    "MarkerProbeDiagnosis",
    "diagnose_marker_probe_raw_file",
    "diagnose_marker_probe_words",
]
