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


@dataclass(frozen=True)
class PPK2TraceSummary:
    sample_count: int
    duration_s: float
    counter_gap_count: int
    counter_gap_word_indices: tuple[int, ...]
    range_sample_counts: tuple[int, ...]
    digital_high_sample_counts: tuple[int, ...]
    digital_edge_counts: tuple[int, ...]

    @property
    def valid(self) -> bool:
        return self.sample_count > 0 and self.counter_gap_count == 0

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
    "PPK2TraceSummary",
    "SAMPLE_RATE_HZ",
    "summarize_ppk2_raw",
    "summarize_ppk2_raw_file",
    "summarize_ppk2_words",
    "unpack_ppk2_words",
]
