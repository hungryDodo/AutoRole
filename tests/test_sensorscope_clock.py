from hashlib import sha256
import json

from autorole.data.sensorscope_clock import audit_clock_bytes


def row(prefix=b"2 2007 3 12 1 2 3 1173661323 7", weather=b" a b c d e f g h i"):
    return prefix + weather


def test_value_blind_weather_poison_has_identical_clock_output():
    clean = row()
    poison_weather = b" " + b" ".join(bytes([value]) for value in (255, 128, 254, 0, 255, 129, 130, 131, 132))
    poison = row(weather=poison_weather)
    clean_result = audit_clock_bytes(clean, 2)
    poison_result = audit_clock_bytes(poison, 2)
    assert clean_result["rows"] == poison_result["rows"]
    assert clean_result["summary"] == poison_result["summary"]


def test_invalid_metadata_is_hashed_without_raw_text_and_blanks_comments_count():
    bad = b"2 2007 2 30 1 2 3 1 7 a b c d e f g h i"
    result = audit_clock_bytes(b"\n # ignored\n" + bad, 2)
    assert result["summary"]["blank_line_count"] == 1
    assert result["summary"]["comment_line_count"] == 1
    assert result["summary"]["line_count"] == result["summary"]["valid_row_count"] + result["summary"]["invalid_row_count"] + result["summary"]["blank_line_count"] + result["summary"]["comment_line_count"]
    assert result["invalid_rows"] == [{"line_number": 3, "sha256": sha256(bad).hexdigest(), "reason": "invalid_calendar"}]
    assert b"2 2007" not in str(result).encode()


def test_field_id_and_finite_validation_are_retained():
    raw = b"\n".join((
        row(prefix=b"3 2007 3 12 1 2 3 1 7"),
        row(prefix=b"2 2007 3 12 1 2 nan 1 7"),
        row(prefix=b"2 2007 3 12 1 2 3 NaN 7"),
        row(prefix=b"2 10000 3 12 1 2 3 1 7"),
        row(prefix=b"2 2007 3 12 1 2 3 1e9999999 7"),
        row(prefix=b"2 " + b"9" * 129 + b" 3 12 1 2 3 1 7"),
        b"2 2007 3",
    ))
    result = audit_clock_bytes(raw, 2)
    assert [entry["reason"] for entry in result["invalid_rows"]] == ["station_id_mismatch", "nonfinite_second", "nonfinite_epoch_seconds", "year_out_of_range", "epoch_seconds_out_of_range", "metadata_token_too_long", "field_count_not_18"]
    assert all(set(entry) == {"line_number", "sha256", "reason"} for entry in result["invalid_rows"])


def test_source_order_duplicates_backsteps_fractional_offsets_and_no_period_assumption():
    raw = b"\n".join((
        row(prefix=b"2 1970 1 1 0 0 0.5 1.25 10"),
        row(prefix=b"2 1970 1 1 0 0 1.5 4.25 10"),
        row(prefix=b"2 1970 1 1 0 0 2.5 5.25 9"),
    ))
    result = audit_clock_bytes(raw, 2)
    assert [r["sequence_number"] for r in result["rows"]] == [10, 10, 9]
    assert result["summary"]["sequence_duplicate_source_lines"] == [2]
    assert result["summary"]["sequence_backward_source_lines"] == [3]
    assert result["summary"]["epoch_delta_histogram_positive"] == {"1": 1, "3": 1}
    assert result["summary"]["epoch_minus_calendar_interpreted_as_utc_offsets"] == ["0.75", "2.75", "2.75"]
    assert set(result["rows"][0]) == {"source_line", "station_id", "year", "month", "day", "hour", "minute", "second", "epoch_seconds", "sequence_number"}
    assert 120 not in result["summary"]["epoch_delta_histogram_positive"]
    json.dumps(result)


def test_equal_fractional_cadences_share_a_numeric_bin():
    raw = b"\n".join(row(prefix=x) for x in (
        b"2 1970 1 1 0 0 0 0 1", b"2 1970 1 1 0 0 1 1.0 2", b"2 1970 1 1 0 0 2 2.00 3"))
    result = audit_clock_bytes(raw, 2)
    assert result["summary"]["epoch_delta_histogram_signed"] == {"1": 2}
    assert result["summary"]["epoch_minus_calendar_interpreted_as_utc_offsets"] == ["0", "0", "0"]


def stbernard(prefix=b"32 2007 3 12 1 2 3 1173661323", weather=b" a b c d e f g h i"):
    return prefix + weather


def test_stbernard_reads_only_eight_metadata_columns_with_weather_poison():
    clean = stbernard()
    poison = stbernard(weather=b" " + b" ".join(bytes([value]) for value in (255, 128, 254, 0, 255, 129, 130, 131, 132)))
    clean_result = audit_clock_bytes(clean, 32, layout="stbernard")
    poison_result = audit_clock_bytes(poison, 32, layout="stbernard")
    assert clean_result["rows"] == poison_result["rows"]
    assert clean_result["summary"] == poison_result["summary"]
    assert "sequence_number" not in clean_result["rows"][0]
    assert clean_result["summary"]["parsed_columns_1based"] == list(range(1, 9))
    assert clean_result["summary"]["sequence_number_present"] is False


def test_stbernard_validates_17_fields_and_metadata_without_weather_decode():
    raw = b"\n".join((
        stbernard(weather=b" a b c d e f g h i j"),
        stbernard(prefix=b"31 2007 3 12 1 2 3 1", weather=b" a b c d e f g h i"),
        stbernard(prefix=b"32 2007 2 30 1 2 3 1", weather=b" a b c d e f g h i"),
        stbernard(prefix=b"32 2007 3 12 1 2 3 NaN", weather=b" a b c d e f g h i"),
    ))
    result = audit_clock_bytes(raw, 32, layout="stbernard")
    assert [item["reason"] for item in result["invalid_rows"]] == ["field_count_not_17", "station_id_mismatch", "invalid_calendar", "nonfinite_epoch_seconds"]


def test_stbernard_four_mib_cap_does_not_change_default_cap():
    oversized_for_default = b"#" + b"x" * ((1 << 20) + 1)
    try:
        audit_clock_bytes(oversized_for_default, 2)
    except ValueError as error:
        assert str(error) == "source exceeds MAX_SOURCE_BYTES"
    else: raise AssertionError("legacy cap accepted an oversized source")
    # Comment-only synthetic content exercises the separate 4 MiB source gate without weather parsing.
    assert audit_clock_bytes(b"#" + b"x" * ((1 << 20) + 1), 32, layout="stbernard")["summary"]["comment_line_count"] == 1
