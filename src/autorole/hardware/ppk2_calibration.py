"""PPK2 metadata calibration parsing and raw-word current conversion."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np


_RANGE_COUNT = 5
_ADC_MULTIPLIER = 1.8 / 163_840.0
_ADC_MASK = (1 << 14) - 1
_RANGE_MASK = (1 << 3) - 1


def _metadata_series(fields: Mapping[str, str], prefix: str) -> tuple[float, ...]:
    normalized = {key.upper(): value for key, value in fields.items()}
    values = []
    for index in range(_RANGE_COUNT):
        key = f"{prefix}{index}"
        if key not in normalized:
            raise ValueError(f"PPK2 metadata is missing calibration field {key}")
        value = float(normalized[key])
        if not math.isfinite(value):
            raise ValueError(f"PPK2 calibration field {key} is not finite")
        values.append(value)
    return tuple(values)


@dataclass(frozen=True)
class PPK2Calibration:
    """Five-range calibration emitted by the PPK2 firmware metadata command."""

    resistance: tuple[float, ...]
    gain_square: tuple[float, ...]
    gain_linear: tuple[float, ...]
    offset: tuple[float, ...]
    supply_slope: tuple[float, ...]
    intercept: tuple[float, ...]
    user_gain: tuple[float, ...]
    calibrated_flag: bool

    @classmethod
    def from_metadata(cls, fields: Mapping[str, str]) -> "PPK2Calibration":
        normalized = {key.upper(): value for key, value in fields.items()}
        calibrated = normalized.get("CALIBRATED", "0").strip() == "1"
        result = cls(
            resistance=_metadata_series(fields, "R"),
            gain_square=_metadata_series(fields, "GS"),
            gain_linear=_metadata_series(fields, "GI"),
            offset=_metadata_series(fields, "O"),
            supply_slope=_metadata_series(fields, "S"),
            intercept=_metadata_series(fields, "I"),
            user_gain=_metadata_series(fields, "UG"),
            calibrated_flag=calibrated,
        )
        if any(value == 0.0 for value in result.resistance):
            raise ValueError("PPK2 calibration contains a zero range resistance")
        return result

    def current_ua(self, words: np.ndarray, voltage_mv: int) -> np.ndarray:
        """Convert packed USB words to unfiltered calibrated current in microamps.

        The conversion follows the public Power Profiler application contract. Its UI applies a
        short range-transition display filter separately; raw evidence remains the primary artifact.
        """
        if not 800 <= voltage_mv <= 5000:
            raise ValueError("PPK2 conversion voltage must be between 800 and 5000 mV")
        values = np.asarray(words, dtype=np.uint32).reshape(-1)
        ranges = ((values >> 14) & _RANGE_MASK).astype(np.intp)
        if np.any(ranges >= _RANGE_COUNT):
            raise ValueError("PPK2 word contains an invalid current range")

        adc = ((values & _ADC_MASK).astype(np.float64)) * 4.0
        resistance = np.asarray(self.resistance)[ranges]
        base = (adc - np.asarray(self.offset)[ranges]) * (_ADC_MULTIPLIER / resistance)
        current_a = np.asarray(self.user_gain)[ranges] * (
            base
            * (np.asarray(self.gain_square)[ranges] * base + np.asarray(self.gain_linear)[ranges])
            + np.asarray(self.supply_slope)[ranges] * (voltage_mv / 1000.0)
            + np.asarray(self.intercept)[ranges]
        )
        return current_a * 1_000_000.0


__all__ = ["PPK2Calibration"]
