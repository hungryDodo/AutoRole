from copy import deepcopy
import hashlib
import json
import zipfile

import numpy as np
import pytest

from autorole.data.gas_catalogue import day_assignment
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


def test_confirmation_is_rejected_before_even_opening_archive(tmp_path):
    selected = {"FIT": [], "DEVELOPMENT": [], "CONFIRMATION": [{"name": "reserved"}]}
    digest = hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {"schema": "autorole.gas-metadata-selection.v1", "complete": True,
                "selection_sha256": digest, "selected": selected}
    with pytest.raises(ValueError, match="sealed"):
        transform_selected_member(tmp_path / "does_not_exist.zip", manifest, "reserved")


def test_member_identity_mismatch_stops_before_body_read(tmp_path, monkeypatch):
    name = "WTD_upload/CO_100/L4/202001011200_board_setPoint_500V_fan_setPoint_060_mfc_setPoint_CO_100ppm_p7"
    split = day_assignment("20200101")
    # Find a valid FIT day without reading any dataset metadata.
    from datetime import date, timedelta
    day = date(2020, 1, 1)
    while day_assignment(day.strftime("%Y%m%d")) != "FIT":
        day += timedelta(days=1)
    name = name.replace("20200101", day.strftime("%Y%m%d"))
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
