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


def summarize_ppk2_markers(words: np.ndarray) -> PPK2MarkerSummary:
    """Validate the documented D0 trial gate and D7 four-pulse preamble."""
    values = np.asarray(words, dtype=np.uint32).reshape(-1)
    if values.size == 0:
        raise ValueError("PPK2 raw trace is empty")
    packed = (values >> 24) & _DIGITAL_MASK
    gate = ((packed >> 0) & 1).astype(np.uint8)
    gate_starts, gate_ends = _high_runs(gate)
    first_gate = int(gate_starts[0]) if gate_starts.size else 0

    sync = ((packed >> 7) & 1).astype(np.uint8)
    preamble_starts, preamble_ends = _high_runs(sync[:first_gate])
    preamble_widths = preamble_ends - preamble_starts
    preamble_gaps = preamble_starts[1:] - preamble_ends[:-1]

    short_high_count = 0
    for bit in range(8):
        starts, ends = _high_runs((packed >> bit) & 1)
        short_high_count += int(np.count_nonzero((ends - starts) < MIN_MARKER_PULSE_SAMPLES))

    return PPK2MarkerSummary(
        trial_gate_rise_count=int(gate_starts.size),
        trial_gate_fall_count=int(gate_ends.size),
        trial_gate_starts_low=bool(gate[0] == 0),
        trial_gate_ends_low=bool(gate[-1] == 0),
        preamble_ends_low=bool(first_gate > 0 and sync[first_gate - 1] == 0),
        preamble_high_pulse_widths=tuple(int(width) for width in preamble_widths),
        preamble_low_gap_widths=tuple(int(width) for width in preamble_gaps),
        short_high_pulse_count=short_high_count,
    )


def summarize_ppk2_marker_raw_file(path: str | Path) -> PPK2MarkerSummary:
    source = Path(path)
    size = source.stat().st_size
    if size == 0:
        raise ValueError("PPK2 raw trace is empty")
    if size % 4:
        raise ValueError("PPK2 raw trace byte count is not divisible by four")
    return summarize_ppk2_markers(np.memmap(source, mode="r", dtype="<u4"))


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
    "PPK2MarkerSummary",
    "PPK2TraceSummary",
    "SAMPLE_RATE_HZ",
    "summarize_ppk2_raw",
    "summarize_ppk2_raw_file",
    "summarize_ppk2_marker_raw_file",
    "summarize_ppk2_markers",
    "summarize_ppk2_words",
    "unpack_ppk2_words",
]
