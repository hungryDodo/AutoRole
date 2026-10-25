"""Date-scoped Ta extraction after caller verifies the retained member identity."""
from __future__ import annotations

from datetime import date
import math

import numpy as np

from autorole.data.sensorscope_clock import _parse_metadata, _tokens_prefix_and_count


def aggregate_temperature_records(raw: bytes, station_id: int, dates: list[str],
                                  lower_celsius: float = -20, upper_celsius: float = 60) -> dict:
    """Materialize Ta field 9 only for the exact permitted calendar dates.

    Other weather fields are counted structurally, never decoded. An admissible
    record is finite and within the declared conservative instrument range; this
    does not discover a provider missing-value encoding or certify physical truth.
    """
    if not isinstance(raw, bytes) or len(raw) > 4 << 20:
        raise ValueError("bounded raw member bytes required")
    if len(set(dates)) != len(dates) or not dates or not all(date.fromisoformat(day).isoformat() == day for day in dates):
        raise ValueError("unique explicit source-calendar dates required")
    if not math.isfinite(lower_celsius) or not math.isfinite(upper_celsius) or lower_celsius >= upper_celsius:
        raise ValueError("declared finite temperature range required")
    positions = {day: i for i, day in enumerate(dates)}
    shape = len(dates), 144
    sums = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.int64)
    valid = np.zeros(shape, dtype=np.int64)
    invalid_numeric = np.zeros(shape, dtype=np.int64)
    out_of_range = np.zeros(shape, dtype=np.int64)
    metadata_rows = allowed_rows = 0
    for line in raw.split(b"\n"):
        line = line.removesuffix(b"\r")
        if not line.strip() or line.lstrip().startswith(b"#"):
            continue
        if len(line) > 4096:
            raise ValueError("record line cap")
        first, fields = _tokens_prefix_and_count(line, 8)
        if fields != 17:
            raise ValueError("St Bernard requires seventeen fields")
        clock, *_ = _parse_metadata(first, station_id, False)
        metadata_rows += 1
        day = f"{clock['year']:04d}-{clock['month']:02d}-{clock['day']:02d}"
        if day not in positions:
            continue  # Do not even materialize the ninth field on a closed date.
        index = positions[day], clock["hour"] * 6 + clock["minute"] // 10
        counts[index] += 1
        allowed_rows += 1
        tokens, _ = _tokens_prefix_and_count(line, 9)
        token = tokens[8]
        if len(token) > 128:
            invalid_numeric[index] += 1
            continue
        try:
            value = float(token.decode("ascii"))
        except (UnicodeDecodeError, ValueError, OverflowError):
            invalid_numeric[index] += 1
            continue
        if not math.isfinite(value):
            invalid_numeric[index] += 1
        elif not lower_celsius <= value <= upper_celsius:
            out_of_range[index] += 1
        else:
            sums[index] += value
            valid[index] += 1
    means = np.full(shape, np.nan, dtype=np.float64)
    np.divide(sums, valid, out=means, where=valid > 0)
    return {"means": means.reshape(-1), "raw_counts": counts.reshape(-1),
            "valid_counts": valid.reshape(-1), "invalid_numeric_counts": invalid_numeric.reshape(-1),
            "out_of_range_counts": out_of_range.reshape(-1), "metadata_rows": metadata_rows,
            "permitted_temperature_rows": allowed_rows, "temperature_parsed_columns_1based": [9],
            "other_weather_field_text_decoded": False}
