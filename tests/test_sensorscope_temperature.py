import numpy as np
import pytest

from autorole.data.sensorscope_temperature import aggregate_temperature_records


def row(day, minute, ta, tail=None, station=3, second='0'):
    weather = tail or [b'opaque'] * 8
    return b' '.join([str(station).encode(), b'2007', b'9', str(day).encode(), b'0', str(minute).encode(), second.encode(), b'1190000000', ta, *weather]) + b'\n'


def test_closed_dates_and_other_weather_are_opaque_even_non_utf8():
    opened = row(29, 0, b'2')
    closed = row(28, 0, b'\xffsecret')
    expected = aggregate_temperature_records(opened + closed, 3, ['2007-09-29'])
    poisoned = row(29, 0, b'2', [b'\xff\xfe'] * 8) + row(28, 0, b'not-a-number', [b'\xff'] * 8)
    actual = aggregate_temperature_records(poisoned, 3, ['2007-09-29'])
    for key in ('means', 'raw_counts', 'valid_counts', 'invalid_numeric_counts', 'out_of_range_counts'):
        np.testing.assert_equal(actual[key], expected[key])
    assert actual['metadata_rows'] == 2 and actual['permitted_temperature_rows'] == 1


def test_range_is_declared_filter_not_finite_sentinel_or_clipping():
    raw = b''.join(row(29, 0, value) for value in (b'-9999', b'NaN', b'Inf', b'\xff', b'-20', b'60', b'10'))
    result = aggregate_temperature_records(raw, 3, ['2007-09-29'])
    assert result['raw_counts'][0] == 7 and result['valid_counts'][0] == 3
    assert result['out_of_range_counts'][0] == 1 and result['invalid_numeric_counts'][0] == 3
    assert result['means'][0] == pytest.approx(50 / 3)
    assert np.isnan(result['means'][1])


def test_calendar_bins_raw_duplicates_and_date_order_are_explicit():
    raw = row(29, 9, b'1', second='59.9999999999999999999999999999999999') + row(29, 10, b'3') * 2
    result = aggregate_temperature_records(raw, 3, ['2007-09-30', '2007-09-29'])
    assert np.isnan(result['means'][:144]).all()
    assert result['raw_counts'][144] == 1 and result['raw_counts'][145] == 2
    assert result['means'][144] == 1 and result['means'][145] == 3


def test_wrong_identity_and_structural_field_count_fail_without_temperature_output():
    with pytest.raises(ValueError, match='station_id_mismatch'):
        aggregate_temperature_records(row(29, 0, b'\xff', station=4), 3, ['2007-09-29'])
    with pytest.raises(ValueError, match='seventeen'):
        aggregate_temperature_records(row(29, 0, b'\xff', tail=[b'x'] * 9), 3, ['2007-09-29'])
    with pytest.raises(ValueError, match='unique explicit'):
        aggregate_temperature_records(b'', 3, ['2007-09-29'] * 2)
