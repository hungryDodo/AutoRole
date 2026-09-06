from __future__ import annotations

import csv
import io
from pathlib import Path
import zipfile

import pytest

from autorole.data.epa_aqs_pm25_source import (
    DEVELOPMENT_IDS,
    DEPLOYMENT_IDS,
    HELD_ID,
    assert_outcomes_unopened,
    load_boundary,
    load_source_catalog,
    metadata_plan,
    parse_archives,
    parse_deployments,
    validate_metadata_bytes,
)


MONITOR_FIELDS = (
    "State Code", "County Code", "Site Number", "Parameter Code", "Parameter Name", "POC",
    "Latitude", "Longitude", "Datum", "First Year of Data", "Last Sample Date",
    "NAAQS Primary Monitor", "Last Method Code", "Last Method", "Measurement Scale", "CBSA Name",
)
SITE_FIELDS = (
    "State Code", "County Code", "Site Number", "Latitude", "Longitude", "Datum", "CBSA Name",
    "Site Closed Date",
)


def _zip(member: str, fields: tuple[str, ...], rows: list[dict[str, object]]) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    raw = text.getvalue().encode()
    if len(raw) < 100:
        raise AssertionError("fixture CSV is unexpectedly small")
    result = io.BytesIO()
    with zipfile.ZipFile(result, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, raw)
    return result.getvalue()


def _metadata_fixture(boundary: dict) -> tuple[bytes, bytes]:
    method = boundary["monitor_filter"]["latest_method"]
    monitors, sites = [], []
    for deployment in parse_deployments(boundary):
        for identity in deployment.monitors:
            state, county, site, _, poc = identity.id.split("-")
            monitors.append(
                {
                    "State Code": state,
                    "County Code": county,
                    "Site Number": site,
                    "Parameter Code": "88101",
                    "Parameter Name": "PM2.5 - Local Conditions",
                    "POC": poc,
                    "Latitude": str(identity.latitude),
                    "Longitude": str(identity.longitude),
                    "Datum": identity.datum,
                    "First Year of Data": str(identity.first_year),
                    "Last Sample Date": str(identity.last_sample),
                    "NAAQS Primary Monitor": "Y",
                    "Last Method Code": "636",
                    "Last Method": method,
                    "Measurement Scale": identity.measurement_scale,
                    "CBSA Name": deployment.cbsa,
                }
            )
            sites.append(
                {
                    "State Code": state,
                    "County Code": county,
                    "Site Number": site,
                    "Latitude": str(identity.latitude),
                    "Longitude": str(identity.longitude),
                    "Datum": identity.datum,
                    "CBSA Name": deployment.cbsa,
                    "Site Closed Date": "",
                }
            )
    return _zip("aqs_sites.csv", SITE_FIELDS, sites), _zip(
        "aqs_monitors.csv", MONITOR_FIELDS, monitors
    )


def test_boundary_is_metadata_only_and_pins_complete_cross_city_roster() -> None:
    catalog = load_source_catalog()
    boundary = load_boundary()
    deployments = parse_deployments(boundary)

    assert catalog["access"] == "deferred_selective"
    assert catalog["files"] == []
    assert tuple(row.id for row in deployments) == DEPLOYMENT_IDS
    assert tuple(len(row.monitors) for row in deployments) == (9, 11, 8, 8)
    assert tuple(row.id for row in deployments[:3]) == DEVELOPMENT_IDS
    assert deployments[-1].id == HELD_ID
    assert boundary["source"]["hourly_outcomes_opened"] is False
    assert boundary["split"]["held_outcomes_opened"] is False
    assert boundary["monitor_filter"]["latest_method_code"] == "636"
    assert len({item.id for row in deployments for item in row.monitors}) == 36


def test_plan_is_offline_nonwriting_and_lists_only_two_metadata_files() -> None:
    plan = metadata_plan(load_boundary())
    assert plan == {
        "source": "epa_aqs_pm25",
        "metadata_files": ["_metadata/aqs_sites.zip", "_metadata/aqs_monitors.zip"],
        "metadata_file_count": 2,
        "hourly_outcomes_opened": False,
        "uses_network": False,
        "writes_output": False,
    }


def test_fixture_metadata_reproduces_exact_filter_derived_rosters() -> None:
    boundary = load_boundary()
    sites, monitors = _metadata_fixture(boundary)
    result = validate_metadata_bytes(boundary, sites_zip=sites, monitors_zip=monitors)

    assert result["metadata_only"] is True
    assert result["hourly_outcomes_opened"] is False
    assert result["monitor_count"] == 36
    assert result["deployment_counts"] == {
        "chicago": 9,
        "philadelphia": 11,
        "minneapolis": 8,
        "detroit": 8,
    }
    assert all(value > 50 for value in result["maximum_pair_distance_km"].values())


def test_new_eligible_monitor_or_changed_identity_fails_closed() -> None:
    boundary = load_boundary()
    sites, monitors = _metadata_fixture(boundary)
    deployment = parse_deployments(boundary)[0]
    archive = zipfile.ZipFile(io.BytesIO(monitors))
    text = archive.read("aqs_monitors.csv").decode()
    archive.close()
    rows = list(csv.DictReader(io.StringIO(text)))
    poison = dict(rows[0])
    poison["Site Number"] = "9999"
    rows.append(poison)
    poisoned = _zip("aqs_monitors.csv", MONITOR_FIELDS, rows)
    with pytest.raises(ValueError, match="filter-derived roster changed"):
        validate_metadata_bytes(boundary, sites_zip=sites, monitors_zip=poisoned)

    rows.pop()
    rows[0]["Last Method"] = "changed method"
    changed = _zip("aqs_monitors.csv", MONITOR_FIELDS, rows)
    with pytest.raises(ValueError, match="monitor metadata changed"):
        validate_metadata_bytes(boundary, sites_zip=sites, monitors_zip=changed)
    assert deployment.cbsa in text


def test_outcome_file_presence_stops_metadata_preflight(tmp_path: Path) -> None:
    assert_outcomes_unopened(tmp_path)
    outcome = tmp_path / "nested/hourly_88101_2023.zip"
    outcome.parent.mkdir()
    outcome.write_bytes(b"poison")
    with pytest.raises(ValueError, match="outcome archive"):
        assert_outcomes_unopened(tmp_path)


def test_boundary_mutations_fail_closed(tmp_path: Path) -> None:
    source = Path("configs/tasks/epa_aqs_pm25_cross_city_boundary.yaml").read_text()
    for old, new in (
        ("hourly_outcomes_opened: false", "hourly_outcomes_opened: true"),
        ("latest_method_code: '636'", "latest_method_code: '170'"),
        ("held_outcomes_opened: false", "held_outcomes_opened: true"),
    ):
        path = tmp_path / f"changed-{len(list(tmp_path.iterdir()))}.yaml"
        path.write_text(source.replace(old, new, 1))
        with pytest.raises(ValueError, match="boundary changed"):
            load_boundary(path)


def test_archive_identities_are_exact_and_do_not_name_outcomes() -> None:
    archives = parse_archives(load_boundary())
    assert [row.size for row in archives] == [1_018_314, 6_919_360]
    assert [row.sha256[:12] for row in archives] == ["56b322f6a3d5", "e8325216d4ec"]
    assert all("88101" not in row.url for row in archives)
