"""Value-blind clock auditing for selected SensorScope station members."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from hashlib import sha256
from typing import Any

MAX_SOURCE_BYTES = 1 << 20
MAX_STBERNARD_SOURCE_BYTES = 4 << 20
MAX_LINE_BYTES = 4096
MAX_METADATA_TOKEN_BYTES = 128
DIAGNOSTIC_DECIMAL_PRECISION = 128
_ASCII_WHITESPACE = b" \t\n\r\v\f"


def _is_ascii_whitespace(value: int) -> bool:
    return value in _ASCII_WHITESPACE


def _tokens_prefix_and_count(line: bytes, permitted: int) -> tuple[list[bytes], int]:
    """Count all tokens while materializing only the permitted metadata prefix."""
    tokens: list[bytes] = []
    count = 0
    start: int | None = None
    for index, value in enumerate(line):
        if _is_ascii_whitespace(value):
            if start is not None:
                count += 1
                if len(tokens) < permitted:
                    tokens.append(line[start:index])
                start = None
        elif start is None:
            start = index
    if start is not None:
        count += 1
        if len(tokens) < permitted:
            tokens.append(line[start:])
    return tokens, count


def _first_non_whitespace(line: bytes) -> int | None:
    for index, value in enumerate(line):
        if not _is_ascii_whitespace(value):
            return index
    return None


def _decimal(token: bytes, field: str) -> Decimal:
    try:
        value = Decimal(token.decode("ascii"))
    except (UnicodeDecodeError, InvalidOperation, ValueError) as exc:
        raise ValueError(f"invalid_{field}") from exc
    if not value.is_finite():
        raise ValueError(f"nonfinite_{field}")
    return value


def _unsigned_integer(token: bytes, field: str) -> int:
    if not token or any(value < ord("0") or value > ord("9") for value in token):
        raise ValueError(f"invalid_{field}")
    return int(token)


def _parse_metadata(tokens: list[bytes], station_id: int, sequence_present: bool) -> tuple[dict[str, Any], Decimal, tuple[int, int, int, int, int, Decimal], int, Decimal]:
    if any(len(token) > MAX_METADATA_TOKEN_BYTES for token in tokens):
        raise ValueError("metadata_token_too_long")
    observed_id, year, month, day, hour, minute = (
        _unsigned_integer(token, field)
        for token, field in zip(tokens[:6], ("station_id", "year", "month", "day", "hour", "minute"))
    )
    if observed_id != station_id:
        raise ValueError("station_id_mismatch")
    if not 1 <= year <= 9999:
        raise ValueError("year_out_of_range")
    second = _decimal(tokens[6], "second")
    if not Decimal(0) <= second < Decimal(60):
        raise ValueError("second_out_of_range")
    try:
        calendar = datetime(year, month, day, hour, minute, 0, tzinfo=timezone.utc)
    except (OverflowError, ValueError) as exc:
        raise ValueError("invalid_calendar") from exc
    epoch = _decimal(tokens[7], "epoch_seconds")
    if epoch.copy_abs() > Decimal("1e12"):
        raise ValueError("epoch_seconds_out_of_range")
    row = {
        "station_id": observed_id,
        "year": year, "month": month, "day": day, "hour": hour, "minute": minute,
        "second": str(second), "epoch_seconds": str(epoch),
    }
    if sequence_present:
        sequence = _unsigned_integer(tokens[8], "sequence_number")
        if sequence > 2**64 - 1:
            raise ValueError("sequence_number_out_of_range")
        row["sequence_number"] = sequence
    return row, epoch, (year, month, day, hour, minute, second), int(calendar.timestamp()), second


def _invalid(line_number: int, line: bytes, reason: str) -> dict[str, Any]:
    """Hash a physical record after its CR/LF record terminator was removed."""
    return {"line_number": line_number, "sha256": sha256(line).hexdigest(), "reason": reason}


def _decimal_key(value: Decimal) -> str:
    """Serialize numerical bins independently of source decimal formatting."""
    with localcontext() as context:
        context.prec = DIAGNOSTIC_DECIMAL_PRECISION
        if value == value.to_integral_value():
            return str(int(value))
        return str(value.normalize())


def _calendar_offset(epoch: Decimal, calendar_epoch_seconds: int, second: Decimal) -> Decimal:
    with localcontext() as context:
        context.prec = DIAGNOSTIC_DECIMAL_PRECISION
        return epoch - (Decimal(calendar_epoch_seconds) + second)


def _epoch_deltas(epochs: list[Decimal]) -> list[Decimal]:
    with localcontext() as context:
        context.prec = DIAGNOSTIC_DECIMAL_PRECISION
        return [later - earlier for earlier, later in zip(epochs, epochs[1:])]


def audit_clock_bytes(raw: bytes, station_id: int, *, layout: str = "plaine_morte") -> dict[str, Any]:
    """Audit bounded station text without decoding or parsing weather fields.

    UTC is used only to calculate a calendar/epoch comparison diagnostic; it
    does not establish an epoch origin, timezone, or physical synchronization.
    """
    if not isinstance(raw, bytes):
        raise TypeError("raw must be bytes")
    layouts = {
        "plaine_morte": (18, 9, True, MAX_SOURCE_BYTES),
        "stbernard": (17, 8, False, MAX_STBERNARD_SOURCE_BYTES),
    }
    if layout not in layouts:
        raise ValueError("unsupported layout")
    expected_fields, permitted, sequence_present, source_cap = layouts[layout]
    if len(raw) > source_cap:
        raise ValueError("source exceeds MAX_SOURCE_BYTES")
    if not isinstance(station_id, int) or station_id < 0:
        raise ValueError("station_id must be a nonnegative integer")

    raw_lines = [] if not raw else raw.split(b"\n")
    if raw.endswith(b"\n"):
        raw_lines.pop()
    rows: list[dict[str, Any]] = []
    invalid_rows: list[dict[str, Any]] = []
    blank_lines = comment_lines = row_count = 0
    epochs: list[Decimal] = []
    calendar_keys: list[tuple[int, int, int, int, int, Decimal]] = []
    offsets: list[str] = []
    for line_number, line in enumerate(raw_lines, start=1):
        if line.endswith(b"\r"):
            line = line[:-1]
        first = _first_non_whitespace(line)
        if first is None:
            blank_lines += 1
            continue
        if line[first] == ord("#"):
            comment_lines += 1
            continue
        row_count += 1
        if len(line) > MAX_LINE_BYTES:
            invalid_rows.append(_invalid(line_number, line, "line_too_long"))
            continue
        tokens, field_count = _tokens_prefix_and_count(line, permitted)
        if field_count != expected_fields:
            invalid_rows.append(_invalid(line_number, line, f"field_count_not_{expected_fields}"))
            continue
        try:
            row, epoch, calendar_key, calendar_epoch_seconds, second = _parse_metadata(tokens, station_id, sequence_present)
        except ValueError as exc:
            invalid_rows.append(_invalid(line_number, line, str(exc)))
            continue
        row["source_line"] = line_number
        rows.append(row)
        epochs.append(epoch)
        calendar_keys.append(calendar_key)
        offsets.append(_decimal_key(_calendar_offset(epoch, calendar_epoch_seconds, second)))

    deltas = _epoch_deltas(epochs)
    seen: set[int] = set(); duplicate_lines: list[int] = []
    if sequence_present:
        for row in rows:
            if row["sequence_number"] in seen: duplicate_lines.append(row["source_line"])
            seen.add(row["sequence_number"])
        backward_lines = [rows[index]["source_line"] for index in range(1, len(rows)) if rows[index]["sequence_number"] < rows[index - 1]["sequence_number"]]
    else:
        backward_lines = []
    epoch_seen: set[Decimal] = set()
    epoch_duplicates = []
    for row, epoch in zip(rows, epochs, strict=True):
        if epoch in epoch_seen:
            epoch_duplicates.append(row["source_line"])
        epoch_seen.add(epoch)
    bounds: dict[str, Any] = {}
    if rows:
        low, high = min(calendar_keys), max(calendar_keys)
        bounds[str(station_id)] = {
            "source_calendar_bounds": {
                "min": {"year": low[0], "month": low[1], "day": low[2], "hour": low[3], "minute": low[4], "second": str(low[5])},
                "max": {"year": high[0], "month": high[1], "day": high[2], "hour": high[3], "minute": high[4], "second": str(high[5])},
            },
            "epoch_bounds": {"min": str(min(epochs)), "max": str(max(epochs))},
        }
    summary = {
        "line_count": len(raw_lines),
        "row_count": row_count, "valid_row_count": len(rows), "invalid_row_count": len(invalid_rows),
        "blank_line_count": blank_lines, "comment_line_count": comment_lines,
        "sequence_duplicate_source_lines": duplicate_lines,
        "sequence_backward_source_lines": backward_lines,
        "epoch_duplicate_source_lines": epoch_duplicates,
        "epoch_backward_source_lines": [rows[i + 1]["source_line"] for i, delta in enumerate(deltas) if delta < 0],
        "epoch_delta_histogram_signed": {_decimal_key(k): n for k, n in sorted(Counter(deltas).items())},
        "epoch_delta_histogram_positive": {_decimal_key(k): n for k, n in sorted(Counter(delta for delta in deltas if delta > 0).items())},
        "epoch_minus_calendar_interpreted_as_utc_offsets": offsets,
        "calendar_epoch_offset_label": "diagnostic_not_physical_sync",
        "diagnostic_decimal_precision": DIAGNOSTIC_DECIMAL_PRECISION,
        "diagnostic_precision_note": "decimal diagnostic precision is not physical accuracy",
        "per_station_bounds": bounds,
    }
    if layout == "stbernard":
        summary.update(parsed_columns_1based=list(range(1, 9)), sequence_number_present=False)
    return {
        "rows": rows,
        "invalid_rows": invalid_rows,
        "summary": summary,
    }
