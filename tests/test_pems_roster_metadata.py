"""Pure parser coverage for the PeMS metadata-only roster qualifier."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))
import qualify_pems_roster as pems


def test_headerless_roster_is_rejected_by_the_default_contract():
    with pytest.raises(pems.QualificationError, match="missing required columns"):
        pems.parse_roster(b"400001,37.364085,-121.901149\r\n")


def test_explicit_headerless_mode_retains_the_first_row():
    parsed = pems.parse_roster(
        b"400001,37.364085,-121.901149\r\n400002,37.4,-121.8\r\n",
        header_mode=pems.HEADERLESS_MODE,
    )
    assert parsed["rows"] == 2
    assert parsed["unique_ids"] == 2
    assert parsed["source_field_names"] == ["sensor_id", "latitude", "longitude"]


def test_duplicate_ids_are_invalid_and_duplicate_coordinates_are_retained():
    duplicate_id = b"sensor_id,latitude,longitude\n1,1,2\n1,1,2\n"
    with pytest.raises(pems.QualificationError, match="duplicate sensor IDs"):
        pems.parse_roster(duplicate_id)
    shared_coordinate = b"sensor_id,latitude,longitude\n1,1,2\n2,1,2\n"
    parsed = pems.parse_roster(shared_coordinate)
    assert parsed["rows"] == 2
    assert parsed["duplicate_coordinate_groups"] == 1
    assert parsed["duplicate_coordinate_rows"] == 2


@pytest.mark.parametrize("latitude,longitude", [("nan", "2"), ("91", "2"), ("1", "-181")])
def test_nonfinite_or_out_of_range_coordinates_are_invalid(latitude, longitude):
    raw = f"sensor_id,latitude,longitude\n1,{latitude},{longitude}\n".encode()
    with pytest.raises(pems.QualificationError, match="valid-degree"):
        pems.parse_roster(raw)


def test_crlf_git_blob_identity_includes_the_exact_raw_bytes():
    raw = b"400001,37.364085,-121.901149\r\n"
    expected = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    assert pems.git_blob_sha1(raw) == expected
    assert pems.git_blob_sha1(raw) != pems.git_blob_sha1(raw.replace(b"\r\n", b"\n"))


def test_station_id_roster_mismatch_is_detectable_without_substitution():
    parsed = pems.parse_roster(b"sensor_id,latitude,longitude\n1,1,2\n2,3,4\n")
    with pytest.raises(pems.QualificationError, match="ID list mismatch"):
        pems.check_station_id_order(parsed["station_ids"], b"2, 1\n")
    pems.check_station_id_order(parsed["station_ids"], b"1, 2\n")


def test_nominal_haversine_has_metre_units_and_retains_duplicate_points():
    import math
    result = pems.nominal_distances([(0, 0), (0, 0), (0, 90)])
    assert result["earth_radius_m"] == 6371000
    assert result["minimum_positive_pairwise_m"] == pytest.approx(math.pi * 6371000 / 2)
    assert result["maximum_pairwise_m"] == result["minimum_positive_pairwise_m"]
