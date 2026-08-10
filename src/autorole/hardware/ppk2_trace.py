"""Independent decoding and integrity checks for PPK2 USB raw sample words."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


SAMPLE_RATE_HZ = 100_000
_ADC_MASK = (1 << 14) - 1
_RANGE_MASK = (1 << 3) - 1
_COUNTER_MASK = (1 << 6) - 1
_DIGITAL_MASK = (1 << 8) - 1
_MAX_VALID_RANGE = 4
_SATURATED_ADC = _ADC_MASK
MIN_MARKER_PULSE_SAMPLES = 10
MAX_PREAMBLE_PULSE_SAMPLES = 1000


@dataclass(frozen=True)
class PPK2TraceSummary:
    sample_count: int
    duration_s: float
    counter_gap_count: int
    counter_gap_word_indices: tuple[int, ...]
    invalid_range_sample_count: int
    saturated_adc_sample_count: int
    range_sample_counts: tuple[int, ...]
    digital_high_sample_counts: tuple[int, ...]
    digital_edge_counts: tuple[int, ...]

    @property
    def valid(self) -> bool:
        return (
            self.sample_count > 0
            and self.counter_gap_count == 0
            and self.invalid_range_sample_count == 0
            and self.saturated_adc_sample_count == 0
        )

    def as_dict(self) -> dict:
        return {**asdict(self), "valid": self.valid}


@dataclass(frozen=True)
class PPK2MarkerSummary:
    trial_gate_rise_count: int
    trial_gate_fall_count: int
    trial_gate_starts_low: bool
    trial_gate_ends_low: bool
    preamble_ends_low: bool
    preamble_high_pulse_widths: tuple[int, ...]
    preamble_low_gap_widths: tuple[int, ...]
    short_high_pulse_count: int
    trial_gate_start_index: int | None
    trial_gate_end_index: int | None
    preamble_start_index: int | None
    preamble_end_index: int | None
    ignored_prefix_gate_run_count: int
    ignored_framed_prefix_gate_run_count: int
    ignored_nonprefix_gate_run_count: int

    @property
    def valid(self) -> bool:
        return (
            self.trial_gate_rise_count == 1
            and self.trial_gate_fall_count == 1
            and self.trial_gate_starts_low
            and self.trial_gate_ends_low
            and self.preamble_ends_low
            and len(self.preamble_high_pulse_widths) == 4
            and all(width >= MIN_MARKER_PULSE_SAMPLES for width in self.preamble_high_pulse_widths)
            and len(self.preamble_low_gap_widths) == 3
            and all(width >= MIN_MARKER_PULSE_SAMPLES for width in self.preamble_low_gap_widths)
            and self.short_high_pulse_count == 0
            and self.ignored_nonprefix_gate_run_count == 0
        )

    def as_dict(self) -> dict:
        return {**asdict(self), "valid": self.valid}


@dataclass(frozen=True)
class PPK2ProbeMarkerSummary:
    """Short bring-up framing with a complete preamble and an intentionally open gate."""

    trial_gate_rise_count: int
    trial_gate_fall_count: int
    trial_gate_starts_low: bool
    trial_gate_ends_high: bool
    preamble_ends_low: bool
    preamble_high_pulse_widths: tuple[int, ...]
    preamble_low_gap_widths: tuple[int, ...]
    short_high_pulse_count: int
    trial_gate_start_index: int | None
    preamble_start_index: int | None
    preamble_end_index: int | None
    ignored_prefix_gate_run_count: int
    ignored_framed_prefix_gate_run_count: int
    ignored_nonprefix_gate_run_count: int

    @property
    def valid(self) -> bool:
        return (
            self.trial_gate_rise_count == 1
            and self.trial_gate_fall_count == 0
            and self.trial_gate_starts_low
            and self.trial_gate_ends_high
            and self.preamble_ends_low
            and len(self.preamble_high_pulse_widths) == 4
            and all(width >= MIN_MARKER_PULSE_SAMPLES for width in self.preamble_high_pulse_widths)
            and len(self.preamble_low_gap_widths) == 3
            and all(width >= MIN_MARKER_PULSE_SAMPLES for width in self.preamble_low_gap_widths)
            and self.short_high_pulse_count == 0
            and self.ignored_nonprefix_gate_run_count == 0
        )

    def as_dict(self) -> dict:
        return {**asdict(self), "valid": self.valid}


def _word_array(payload: bytes | bytearray | memoryview) -> np.ndarray:
    if len(payload) == 0:
        raise ValueError("PPK2 raw trace is empty")
    if len(payload) % 4:
        raise ValueError("PPK2 raw trace byte count is not divisible by four")
    return np.frombuffer(payload, dtype="<u4")


def summarize_ppk2_words(words: np.ndarray) -> PPK2TraceSummary:
    """Summarize packed words and expose any modulo-64 counter discontinuity."""
    values = np.asarray(words, dtype=np.uint32).reshape(-1)
    if values.size == 0:
        raise ValueError("PPK2 raw trace is empty")

    ranges = (values >> 14) & _RANGE_MASK
    adc = values & _ADC_MASK
    counters = (values >> 18) & _COUNTER_MASK
    digital = (values >> 24) & _DIGITAL_MASK
    expected = (counters[:-1] + 1) & _COUNTER_MASK
    gap_indices = np.flatnonzero(counters[1:] != expected) + 1

    range_counts = np.bincount(ranges, minlength=8)
    high_counts = []
    edge_counts = []
    for bit in range(8):
        states = ((digital >> bit) & 1).astype(np.uint8)
        high_counts.append(int(states.sum()))
        edge_counts.append(int(np.count_nonzero(states[1:] != states[:-1])))

    return PPK2TraceSummary(
        sample_count=int(values.size),
        duration_s=float(values.size / SAMPLE_RATE_HZ),
        counter_gap_count=int(gap_indices.size),
        counter_gap_word_indices=tuple(int(index) for index in gap_indices[:100]),
        invalid_range_sample_count=int(np.count_nonzero(ranges > _MAX_VALID_RANGE)),
        saturated_adc_sample_count=int(np.count_nonzero(adc == _SATURATED_ADC)),
        range_sample_counts=tuple(int(value) for value in range_counts),
        digital_high_sample_counts=tuple(high_counts),
        digital_edge_counts=tuple(edge_counts),
    )


def summarize_ppk2_raw(payload: bytes | bytearray | memoryview) -> PPK2TraceSummary:
    return summarize_ppk2_words(_word_array(payload))


def summarize_ppk2_raw_file(path: str | Path) -> PPK2TraceSummary:
    source = Path(path)
    size = source.stat().st_size
    if size == 0:
        raise ValueError("PPK2 raw trace is empty")
    if size % 4:
        raise ValueError("PPK2 raw trace byte count is not divisible by four")
    return summarize_ppk2_words(np.memmap(source, mode="r", dtype="<u4"))


def _high_runs(states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.pad(np.asarray(states, dtype=np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return starts, ends


def _find_framed_gate(
    packed: np.ndarray, require_closed: bool
) -> tuple[tuple[int, int, np.ndarray, np.ndarray] | None, int, int, int]:
    """Locate the unique D0 run immediately preceded by the bounded four-pulse D7 preamble."""
    gate = ((packed >> 0) & 1).astype(np.uint8)
    gate_starts, gate_ends = _high_runs(gate)
    sync = ((packed >> 7) & 1).astype(np.uint8)
    sync_starts, sync_ends = _high_runs(sync)
    candidates: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    for gate_start, gate_end in zip(gate_starts, gate_ends):
        closed = int(gate_end) < gate.size
        if closed != require_closed:
            continue
        prior = np.flatnonzero(sync_ends <= gate_start)
        if prior.size < 4:
            continue
        selected = prior[-4:]
        preamble_starts = sync_starts[selected]
        preamble_ends = sync_ends[selected]
        widths = preamble_ends - preamble_starts
        gaps = preamble_starts[1:] - preamble_ends[:-1]
        bounded = (
            np.all((widths >= MIN_MARKER_PULSE_SAMPLES) & (widths <= MAX_PREAMBLE_PULSE_SAMPLES))
            and np.all((gaps >= MIN_MARKER_PULSE_SAMPLES) & (gaps <= MAX_PREAMBLE_PULSE_SAMPLES))
            and MIN_MARKER_PULSE_SAMPLES <= gate_start - preamble_ends[-1] <= MAX_PREAMBLE_PULSE_SAMPLES
        )
        gate_was_low = bool(np.all(gate[preamble_starts[0] : gate_start] == 0))
        if bounded and gate_was_low:
            candidates.append(
                (int(gate_start), int(gate_end), preamble_starts, preamble_ends)
            )

    if not candidates:
        return None, 0, int(gate_starts.size), 0
    candidate = candidates[-1]
    prefix_count = int(np.count_nonzero(gate_ends <= candidate[2][0]))
    nonprefix_count = int(gate_starts.size - prefix_count - 1)
    return candidate, prefix_count, nonprefix_count, len(candidates) - 1


def _short_schedule_pulse_count(packed: np.ndarray) -> int:
    """Count undersampled D5 role-boundary pulses, not workload intervals.

    D0 and D7 are validated by the framing parser. D1--D4 mark the exact duration of
    work and may legitimately be shorter than 100 us; rejecting those intervals would
    make a faster implementation fail the capture-integrity gate.
    """
    starts, ends = _high_runs((packed >> 5) & 1)
    return int(np.count_nonzero((ends - starts) < MIN_MARKER_PULSE_SAMPLES))


def summarize_ppk2_markers(words: np.ndarray) -> PPK2MarkerSummary:
    """Validate the documented D0 trial gate and D7 four-pulse preamble."""
    values = np.asarray(words, dtype=np.uint32).reshape(-1)
    if values.size == 0:
        raise ValueError("PPK2 raw trace is empty")
    packed = (values >> 24) & _DIGITAL_MASK
    framed, prefix_count, nonprefix_count, framed_prefix_count = _find_framed_gate(
        packed, require_closed=True
    )
    gate_start, gate_end, preamble_starts, preamble_ends = framed or (
        0,
        0,
        np.array([], dtype=np.intp),
        np.array([], dtype=np.intp),
    )
    preamble_widths = preamble_ends - preamble_starts
    preamble_gaps = preamble_starts[1:] - preamble_ends[:-1]

    short_high_count = _short_schedule_pulse_count(packed)

    return PPK2MarkerSummary(
        trial_gate_rise_count=int(framed is not None),
        trial_gate_fall_count=int(framed is not None),
        trial_gate_starts_low=bool(framed is not None),
        trial_gate_ends_low=bool(framed is not None and gate_end < packed.size),
        preamble_ends_low=bool(framed is not None),
        preamble_high_pulse_widths=tuple(int(width) for width in preamble_widths),
        preamble_low_gap_widths=tuple(int(width) for width in preamble_gaps),
        short_high_pulse_count=short_high_count,
        trial_gate_start_index=gate_start if framed is not None else None,
        trial_gate_end_index=gate_end if framed is not None else None,
        preamble_start_index=int(preamble_starts[0]) if framed is not None else None,
        preamble_end_index=int(preamble_ends[-1]) if framed is not None else None,
        ignored_prefix_gate_run_count=prefix_count,
        ignored_framed_prefix_gate_run_count=framed_prefix_count,
        ignored_nonprefix_gate_run_count=nonprefix_count,
    )


def summarize_ppk2_probe_markers(words: np.ndarray) -> PPK2ProbeMarkerSummary:
    """Validate a bounded probe that stops while the D0 trial gate remains high."""
    values = np.asarray(words, dtype=np.uint32).reshape(-1)
    if values.size == 0:
        raise ValueError("PPK2 raw trace is empty")
    packed = (values >> 24) & _DIGITAL_MASK
    framed, prefix_count, nonprefix_count, framed_prefix_count = _find_framed_gate(
        packed, require_closed=False
    )
    gate_start, _, preamble_starts, preamble_ends = framed or (
        0,
        0,
        np.array([], dtype=np.intp),
        np.array([], dtype=np.intp),
    )
    preamble_widths = preamble_ends - preamble_starts
    preamble_gaps = preamble_starts[1:] - preamble_ends[:-1]
    short_high_count = _short_schedule_pulse_count(packed)

    return PPK2ProbeMarkerSummary(
        trial_gate_rise_count=int(framed is not None),
        trial_gate_fall_count=0,
        trial_gate_starts_low=bool(framed is not None),
        trial_gate_ends_high=bool(framed is not None),
        preamble_ends_low=bool(framed is not None),
        preamble_high_pulse_widths=tuple(int(width) for width in preamble_widths),
        preamble_low_gap_widths=tuple(int(width) for width in preamble_gaps),
        short_high_pulse_count=short_high_count,
        trial_gate_start_index=gate_start if framed is not None else None,
        preamble_start_index=int(preamble_starts[0]) if framed is not None else None,
        preamble_end_index=int(preamble_ends[-1]) if framed is not None else None,
        ignored_prefix_gate_run_count=prefix_count,
        ignored_framed_prefix_gate_run_count=framed_prefix_count,
        ignored_nonprefix_gate_run_count=nonprefix_count,
    )


def summarize_ppk2_marker_raw_file(path: str | Path) -> PPK2MarkerSummary:
    source = Path(path)
    size = source.stat().st_size
    if size == 0:
        raise ValueError("PPK2 raw trace is empty")
    if size % 4:
        raise ValueError("PPK2 raw trace byte count is not divisible by four")
    return summarize_ppk2_markers(np.memmap(source, mode="r", dtype="<u4"))


def summarize_ppk2_probe_marker_raw_file(path: str | Path) -> PPK2ProbeMarkerSummary:
    source = Path(path)
    size = source.stat().st_size
    if size == 0:
        raise ValueError("PPK2 raw trace is empty")
    if size % 4:
        raise ValueError("PPK2 raw trace byte count is not divisible by four")
    return summarize_ppk2_probe_markers(np.memmap(source, mode="r", dtype="<u4"))


def unpack_ppk2_words(
    payload: bytes | bytearray | memoryview,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ADC, range, counter, and eight digital bits for short analysis fixtures."""
    values = _word_array(payload)
    adc = values & _ADC_MASK
    ranges = (values >> 14) & _RANGE_MASK
    counters = (values >> 18) & _COUNTER_MASK
    packed_digital = (values >> 24) & _DIGITAL_MASK
    digital = np.stack([(packed_digital >> bit) & 1 for bit in range(8)], axis=1)
    return adc, ranges, counters, digital


__all__ = [
    "MIN_MARKER_PULSE_SAMPLES",
    "MAX_PREAMBLE_PULSE_SAMPLES",
    "PPK2MarkerSummary",
    "PPK2ProbeMarkerSummary",
    "PPK2TraceSummary",
    "SAMPLE_RATE_HZ",
    "summarize_ppk2_raw",
    "summarize_ppk2_raw_file",
    "summarize_ppk2_marker_raw_file",
    "summarize_ppk2_markers",
    "summarize_ppk2_probe_marker_raw_file",
    "summarize_ppk2_probe_markers",
    "summarize_ppk2_words",
    "unpack_ppk2_words",
]
