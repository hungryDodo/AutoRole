from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import numpy as np
import pytest

from autorole.data.gas_catalogue import day_assignment
from autorole.data import gas_records
from autorole.data.gas_records import resistance_columns, transform_lines, transform_selected_member


def _row(ms, width=92, resistance="100"):
    fields = [str(ms)] + ["0"] * 10
    for node in range(9):
        if width == 92 or node:
            fields.append("1")
        fields.extend([resistance] * 8)
    return " ".join(fields) + "\n"


def test_both_candidate_layouts_preserve72channels_and_all_markers():
    for width in (91, 92):
        fields = _row(0, width).split()
        expected = [[str(100*node + channel + 1) for channel in range(8)] for node in range(9)]
        starts = [12 + 9*n for n in range(9)] if width == 92 else [11 + 9*n for n in range(9)]
        for node, start in enumerate(starts):
            fields[start:start+8] = expected[node]
        assert resistance_columns(fields) == expected
        with pytest.raises(ValueError, match="changed"):
            resistance_columns(fields, 183-width)
        marker = 11 if width == 92 else 19
        fields[marker] = "0"
        with pytest.raises(ValueError, match="marker"):
            resistance_columns(fields)


def test_fixed_causal_bins_do_not_use_future_change_and_expose_continuous_shadow():
    rows = [_row(ms) for ms in range(0, 80000, 10)]
    # t=21000 belongs to second21, so it first enters the t22 decision.
    rows[2100] = _row(21000, resistance="100.01")
    result = transform_lines(rows + [_row(80000, resistance="100000")])
    assert result["features"].shape == (60, 9, 32)
    assert not np.any(result["features"])  # sub-code perturbation remains in float shadow
    assert not np.any(result["continuous_clipped_features"][0])
    assert np.any(result["continuous_clipped_features"][1])
    assert result["samples_per_bin"] == [100] * 80
    assert result["physical_clock_bound_verified"] is False
    with pytest.raises(ValueError, match="timestamp"):
        transform_lines(rows + [_row(80030)])
    for rows in ([_row(0), _row(0)], [_row(0), _row(30)]):
        with pytest.raises(ValueError, match="timestamp"):
            transform_lines(rows)


@pytest.fixture
def native(tmp_path, monkeypatch):
    cc = shutil.which("cc")
    if not cc:
        pytest.skip("native gas parser requires a C compiler")
    so = tmp_path / "gas.so"
    subprocess.run([cc, "-std=c99", "-O3", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                    str(Path(gas_records.__file__).with_name("gas_records_fast.c")), "-o", str(so)], check=True)
    monkeypatch.setenv("AUTOROLE_GAS_RECORDS_FAST_PATH", str(so))
    monkeypatch.setattr(gas_records, "_native_library", None)
    assert gas_records._native_parser() is not None


def _varied_row(ms, width):
    """Native-grammar row with distinct values for every timestamp/channel."""
    fields = [str(ms)] + ["0"] * 10
    for node in range(9):
        if width == 92 or node:
            fields.append("1")
        fields.extend(f"{100 + node * 3 + channel + (ms // 1000) / 4 + (ms % 1000) / 100000:.5f}"
                      for channel in range(8))
    return " ".join(fields) + "\n"


def _assert_same_result(actual, expected):
    assert actual.keys() == expected.keys()
    for key in actual:
        if isinstance(actual[key], np.ndarray):
            np.testing.assert_array_equal(actual[key], expected[key])
        else:
            assert actual[key] == expected[key]


@pytest.mark.parametrize("width", [91, 92])
def test_fast_frontend_differential_8000_rows_all_channels_pre_continuous_and_eof(width, native, monkeypatch):
    # 8,000 used records cover all 80 bins exactly; the EOF record is checked
    # for ordering but cannot affect causal aggregates.
    rows = [_varied_row(ms, width) for ms in range(0, 80000, 10)]
    rows.append(_varied_row(80000, width))
    rows = [row.encode("ascii") for row in rows]
    assert gas_records._native_sums(rows, width) is not None
    with monkeypatch.context() as check:
        check.setattr(gas_records, "_fast_finish", lambda *_: None)
        expected = gas_records._transform_lines_python(rows, expected_width=width)
    actual = transform_lines(rows, expected_width=width)
    _assert_same_result(actual, expected)
    assert np.any(actual["continuous_clipped_features"])
    assert np.any(actual["prestimulus_features"])
    assert actual["last_recorded_ms"] == "80000"


@pytest.mark.parametrize("kind, error, message", [
    ("PRE", ValueError, "time_ms"),
    ("zero_resistance", ValueError, "positive"),
    ("bad_marker", ValueError, "marker"),
])
def test_fast_frontend_falls_back_with_python_error_type_and_message(kind, error, message, native):
    rows = [_varied_row(0, 92)]
    if kind == "PRE":
        rows[0] = rows[0].replace("0 ", "PRE ", 1)
    elif kind == "bad_marker":
        fields = rows[0].split()
        fields[11] = "0"
        rows[0] = " ".join(fields) + "\n"
    else:
        fields = rows[0].split()
        fields[12] = "0"
        rows[0] = " ".join(fields) + "\n"
    with pytest.raises(error, match=message) as reference:
        gas_records._transform_lines_python(rows)
    with pytest.raises(type(reference.value), match=message):
        transform_lines(rows)


def test_fast_frontend_falls_back_for_decimal_format_outside_native_grammar(native):
    rows = [_varied_row(ms, 92) for ms in range(0, 80000, 10)] + [_varied_row(80000, 92)]
    fields = rows[7].split()
    fields[12] = "1e2"  # valid Decimal, intentionally not the C fixed-decimal grammar
    rows[7] = " ".join(fields) + "\n"
    _assert_same_result(transform_lines(rows), gas_records._transform_lines_python(rows))


def test_native_checks_tail_and_wide_intermediates(native):
    assert gas_records._native_sums([_row(80000, resistance="0")], 92) is None
    assert gas_records._native_sums([_row(0).replace(" ", "x\x1c", 1)], 92) is None
    sums = np.full((80, 9, 8), 123, dtype=np.int64)
    sums[79, 0, 0] = 1 << 62
    with pytest.raises(OverflowError, match=r"S\*N"):
        gas_records._finish(sums, [100] * 80, 92, 8000, "79990")
    with pytest.raises(OverflowError, match="baseline"):
        gas_records._finish(np.full_like(sums, 1 << 62), [100] * 80, 92, 8000, "79990")


def test_confirmation_is_rejected_before_even_opening_archive(tmp_path):
    selected = {"FIT": [], "DEVELOPMENT": [], "CONFIRMATION": [{"name": "reserved"}]}
    digest = hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {"schema": "autorole.gas-metadata-selection.v1", "complete": True,
                "selection_sha256": digest, "selected": selected}
    with pytest.raises(ValueError, match="sealed"):
        transform_selected_member(tmp_path / "does_not_exist.zip", manifest, "reserved")


def _fit_name():
    name = "WTD_upload/CO_100/L4/202001011200_board_setPoint_500V_fan_setPoint_060_mfc_setPoint_CO_100ppm_p7"
    # Find a valid FIT day without reading any dataset metadata.
    from datetime import date, timedelta
    day = date(2020, 1, 1)
    while day_assignment(day.strftime("%Y%m%d")) != "FIT":
        day += timedelta(days=1)
    return name.replace("20200101", day.strftime("%Y%m%d"))


def test_selected_zip_member_matches_streaming_reference(tmp_path, native, monkeypatch):
    name = _fit_name()
    path = tmp_path / "fixture.zip"
    rows = [_row(ms, 91, str(80 + ms // 1000)).encode() for ms in range(0, 80001, 10)]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, b"".join(rows))
        info = archive.getinfo(name)
    row = dict(name=name, split="FIT", compressed_size=info.compress_size,
               uncompressed_size=info.file_size, crc32=info.CRC)
    selected = {"FIT": [row], "DEVELOPMENT": [], "CONFIRMATION": []}
    manifest = {"schema": "autorole.gas-metadata-selection.v1", "complete": True,
                "selection_sha256": hashlib.sha256(json.dumps(selected, sort_keys=True,
                    separators=(",", ":")).encode()).hexdigest(), "selected": selected}
    expected = transform_lines(iter(rows))
    monkeypatch.setattr(gas_records, "_transform_lines_python", lambda *_a, **_k: pytest.fail("unexpected fallback"))
    _assert_same_result(transform_selected_member(path, manifest, name), expected)


def test_member_identity_mismatch_stops_before_body_read(tmp_path, monkeypatch):
    name = _fit_name()
    row = {"name": name, "split": "FIT", "compressed_size": 1, "uncompressed_size": 2, "crc32": 3}
    selected = {"FIT": [row], "DEVELOPMENT": [], "CONFIRMATION": []}
    digest = hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {"schema": "autorole.gas-metadata-selection.v1", "complete": True,
                "selection_sha256": digest, "selected": selected}
    path = tmp_path / "fixture.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(name, b"do not read")
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda *a, **k: pytest.fail("member body was opened"))
    with pytest.raises(ValueError, match="identity"):
        transform_selected_member(path, manifest, name)
