"""Causal transformation of an explicitly selected FIT/development member.

Importing this module performs no I/O. Native use still requires the project
implementation-admission gates; generated fixtures do not establish a schema.
"""
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import chain, islice
import ctypes
import os
from pathlib import Path
import zipfile

import numpy as np

from .gas_catalogue import MAX_MEMBER_BYTES, require_value_access
from .gas_frontend import I64_MAX, provider_kohm_to_microkohm, quantize_ratio


_NATIVE_UNAVAILABLE = object()
_native_library = None


def _native_parser():
    """Load only an explicitly installed host library; never build at import."""
    global _native_library
    if _native_library is _NATIVE_UNAVAILABLE:
        return None
    if _native_library is not None:
        return _native_library
    configured = os.environ.get("AUTOROLE_GAS_RECORDS_FAST_PATH")
    path = Path(configured) if configured else Path(__file__).with_name("gas_records_fast.so")
    if configured and not path.is_absolute():
        _native_library = _NATIVE_UNAVAILABLE
        return None
    try:
        library = ctypes.CDLL(str(path))
        parser = library.autorole_gas_records_parse
        parser.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t,
                           ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
                           ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int64)]
        parser.restype = ctypes.c_int
    except (OSError, AttributeError):
        _native_library = _NATIVE_UNAVAILABLE
        return None
    _native_library = parser
    return parser


def _native_sums(lines, expected_width):
    if expected_width is not None and (type(expected_width) is not int or expected_width not in (91, 92)):
        return None
    parser = _native_parser()
    if parser is None:
        return None
    payload = []
    for line in lines:
        if type(line) is bytes:
            payload.append(line)
        elif type(line) is str:
            try:
                payload.append(line.encode("ascii"))
            except UnicodeEncodeError:
                return None
        else:
            return None
    pointers = (ctypes.c_char_p * len(payload))(*payload)
    lengths = (ctypes.c_size_t * len(payload))(*(len(line) for line in payload))
    sums = (ctypes.c_int64 * (80 * 9 * 8))()
    counts = (ctypes.c_int * 80)()
    width, last = ctypes.c_int(), ctypes.c_int64()
    if not parser(pointers, lengths, len(payload), expected_width or 0, sums, counts,
                  ctypes.byref(width), ctypes.byref(last)):
        return None
    return np.ctypeslib.as_array(sums).reshape(80, 9, 8), list(counts), width.value, len(payload), str(last.value)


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


def _result(code_bins, continuous_bins, width, rows, counts, last_recorded_ms):
    features = np.stack([code_bins[t-4:t].transpose(1, 0, 2).reshape(9, 32) for t in range(21, 81)])
    continuous = np.stack([continuous_bins[t-4:t].transpose(1, 0, 2).reshape(9, 32) for t in range(21, 81)])
    return {"features": features, "continuous_clipped_features": continuous,
            "prestimulus_features": code_bins[16:20].transpose(1, 0, 2).reshape(9, 32),
            "prestimulus_continuous_clipped_features": continuous_bins[16:20].transpose(1, 0, 2).reshape(9, 32),
            "layout_width": width, "parsed_rows": rows, "samples_per_bin": counts,
            "last_recorded_ms": last_recorded_ms, "physical_clock_bound_verified": False}


def _fast_finish(sums, counts, baseline, baseline_count, width, rows, last_recorded_ms):
    """Vectorize only when every integer intermediate is exactly representable."""
    limit = 1 << 53
    matrix = np.asarray(sums, dtype=np.int64)
    base = np.asarray(baseline, dtype=np.int64)
    count = np.asarray(counts, dtype=np.int64)[:, None, None]
    # These bounds cover the integer operations below before conversion to
    # float64; otherwise the Fraction-based implementation remains authority.
    if int(matrix.max()) * baseline_count > limit or int(base.max()) * int(count.max()) > limit:
        return None
    difference = matrix * baseline_count - count * base
    denominator = 2 * count * base
    if int(np.abs(difference).max()) * 127 > limit or denominator.max() > limit:
        return None
    magnitude, remainder = np.divmod(np.abs(difference) * 127, denominator)
    rounded = magnitude + ((remainder > denominator - remainder) |
                           ((remainder == denominator - remainder) & ((magnitude & 1) != 0)))
    codes = np.clip(np.where(difference < 0, -rounded, rounded), -127, 127).astype(np.int8)
    continuous = np.clip(difference.astype(np.float64) / denominator.astype(np.float64), -1, 1)
    return _result(codes, continuous, width, rows, counts, last_recorded_ms)


def _finish(sums, counts, width, rows, last_recorded_ms):
    """Apply the shared exact aggregation and feature contract."""
    if any(not 90 <= count <= 110 for count in counts):
        raise ValueError("used one-second bin lacks90to110samples")
    baseline_count = sum(counts[:20])
    # Accumulate as Python integers even for native arrays. A baseline may
    # overflow int64 although all one-second sums fit individually.
    baseline = np.sum(np.asarray(sums[:20], dtype=object), axis=0).tolist()
    if any(not 0 < value <= I64_MAX for node in baseline for value in node):
        raise OverflowError("causal baseline sum is not positive signed int64")
    accelerated = _fast_finish(sums, counts, baseline, baseline_count, width, rows, last_recorded_ms)
    if accelerated is not None:
        return accelerated
    if isinstance(sums, np.ndarray):
        sums = sums.tolist()
    code_bins = np.empty((80, 9, 8), dtype=np.int8)
    continuous_bins = np.empty((80, 9, 8), dtype=np.float64)
    for second in range(80):
        for node in range(9):
            for channel in range(8):
                S, n, B, N = sums[second][node][channel], counts[second], baseline[node][channel], baseline_count
                code_bins[second, node, channel] = quantize_ratio(S, n, B, N)
                continuous_bins[second, node, channel] = np.clip(float(Fraction(S*N - n*B, 2*n*B)), -1, 1)
    return _result(code_bins, continuous_bins, width, rows, counts, last_recorded_ms)


def _transform_lines_python(lines, *, expected_width=None):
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
    return _finish(sums, counts, width, rows, str(previous))


def transform_lines(lines, *, expected_width=None):
    """Transform already selected/authorized rows, never future-input features.

    All rows are consumed for schema/ordering checks (and ZIP CRC at the caller).
    Only rows with time_ms <80000 enter sums or the returned model features.
    """
    if type(lines) in (list, tuple) and len(lines) <= 20000 and _native_parser() is not None:
        parsed = _native_sums(lines, expected_width)
        if parsed is not None:
            return _finish(*parsed)
    return _transform_lines_python(lines, expected_width=expected_width)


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
            # Member bytes are capped above. Bound the number of Python objects
            # separately for corrupt files containing millions of empty lines.
            lines = member
            if _native_parser() is not None:
                batch = list(islice(member, 20001))
                lines = batch if len(batch) <= 20000 else chain(batch, member)
            result = transform_lines(lines, expected_width=expected_width)
    return result
