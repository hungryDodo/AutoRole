"""Causal transformation of an explicitly selected FIT/development member.

Importing this module performs no I/O. Native use still requires the project
implementation-admission gates; generated fixtures do not establish a schema.
"""
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import zipfile

import numpy as np

from .gas_catalogue import MAX_MEMBER_BYTES, require_value_access
from .gas_frontend import I64_MAX, provider_kohm_to_microkohm, quantize_ratio


def resistance_columns(fields, expected_width=None):
    """Validate every marker in one of the two documented candidate layouts."""
    width = len(fields)
    if width not in (91, 92) or expected_width is not None and width != expected_width:
        raise ValueError("unresolved or changed nine-board row layout")
    markers = [11 + 9 * node for node in range(9)] if width == 92 else [10 + 9 * node for node in range(1, 9)]
    try:
        if any(Decimal(fields[index]) != 1 for index in markers):
            raise ValueError("gas board marker is not one")
    except InvalidOperation as error:
        raise ValueError("invalid gas board marker") from error
    starts = [12 + 9 * node for node in range(9)] if width == 92 else [11 + 9 * node for node in range(9)]
    return [[fields[start + channel] for channel in range(8)] for start in starts]


def _time(token):
    try:
        value = Decimal(token)
    except InvalidOperation as error:
        raise ValueError("invalid time_ms") from error
    if (not value.is_finite() or value < 0 or value > 1_000_000
            or len(value.as_tuple().digits) > 32 or value.as_tuple().exponent < -6):
        raise ValueError("time_ms exceeds the exact timestamp parser bounds")
    return Fraction(value)


def transform_lines(lines, *, expected_width=None):
    """Transform already selected/authorized rows, never future-input features.

    All rows are consumed for schema/ordering checks (and ZIP CRC at the caller).
    Only rows with time_ms <80000 enter sums or the returned model features.
    """
    sums = [[[0] * 8 for _ in range(9)] for _ in range(80)]
    counts = [0] * 80
    previous, width, rows = None, expected_width, 0
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("ascii")
        if len(line) > 8192:
            raise ValueError("gas row exceeds the bounded text schema")
        fields = line.split()
        channels = resistance_columns(fields, width)
        width = len(fields)
        time_ms = _time(fields[0])
        if previous is not None:
            if time_ms <= previous:
                raise ValueError("duplicate or nonincreasing timestamp")
            if previous < 80000 and time_ms - previous > 20:
                raise ValueError("used-interval adjacent timestamp gap exceeds20ms")
        previous = time_ms
        rows += 1
        values = [[provider_kohm_to_microkohm(token) for token in node] for node in channels]
        if time_ms < 80000:
            second = time_ms.numerator // (1000 * time_ms.denominator)
            counts[second] += 1
            for node in range(9):
                for channel in range(8):
                    updated = sums[second][node][channel] + values[node][channel]
                    if updated > I64_MAX:
                        raise OverflowError("one-second resistance sum exceeds int64")
                    sums[second][node][channel] = updated
    if any(not 90 <= count <= 110 for count in counts):
        raise ValueError("used one-second bin lacks90to110samples")
    baseline_count = sum(counts[:20])
    baseline = [[sum(sums[s][n][c] for s in range(20)) for c in range(8)] for n in range(9)]
    if any(not 0 < value <= I64_MAX for node in baseline for value in node):
        raise OverflowError("causal baseline sum is not positive signed int64")
    code_bins = np.empty((80, 9, 8), dtype=np.int8)
    continuous_bins = np.empty((80, 9, 8), dtype=np.float64)
    for second in range(80):
        for node in range(9):
            for channel in range(8):
                S, n, B, N = sums[second][node][channel], counts[second], baseline[node][channel], baseline_count
                code_bins[second, node, channel] = quantize_ratio(S, n, B, N)
                continuous_bins[second, node, channel] = np.clip(float(Fraction(S*N - n*B, 2*n*B)), -1, 1)
    features = np.stack([code_bins[t-4:t].transpose(1, 0, 2).reshape(9, 32) for t in range(21, 81)])
    continuous = np.stack([continuous_bins[t-4:t].transpose(1, 0, 2).reshape(9, 32) for t in range(21, 81)])
    return {"features": features, "continuous_clipped_features": continuous,
            "prestimulus_features": code_bins[16:20].transpose(1, 0, 2).reshape(9, 32),
            "prestimulus_continuous_clipped_features": continuous_bins[16:20].transpose(1, 0, 2).reshape(9, 32),
            "layout_width": width, "parsed_rows": rows, "samples_per_bin": counts,
            "last_recorded_ms": str(previous), "physical_clock_bound_verified": False}


def transform_selected_member(archive_path, selection, name, *, expected_width=None):
    """Check selection and member identity before opening any sensor body."""
    row = require_value_access(selection, name)
    with zipfile.ZipFile(archive_path) as archive:
        info = archive.getinfo(name)
        if ((info.compress_size, info.file_size, info.CRC) !=
                (row["compressed_size"], row["uncompressed_size"], row["crc32"])
                or info.file_size > MAX_MEMBER_BYTES or info.flag_bits & 1):
            raise ValueError("selected member identity/cap/encryption mismatch")
        with archive.open(info) as member:
            result = transform_lines(member, expected_width=expected_width)
    return result
