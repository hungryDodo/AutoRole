from __future__ import annotations

import copy
import csv
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import (
    HEADER,
    METHODS,
    acquire_development_archives,
    assert_held_unopened,
    development_plan,
    load_boundary,
    load_development_fields,
    parse_archives,
    parse_deployments,
)
from autorole.data.epa_aqs_pm25_source import (
    load_boundary as load_metadata_boundary,
    parse_deployments as parse_metadata_deployments,
)


def _row(
    monitor, *, year: int, hour: int, method: str = "736", value: str = "1.5",
    qualifier: str = "", gmt_hour: int | None = None,
) -> list[str]:
    state, county, site = monitor.site_id.split("-")
    poc = str(int(monitor.poc) + (20 if method == "736" else 0))
    offset = 5 if state in {"10", "42"} else 6
    gmt = hour + offset if gmt_hour is None else gmt_hour
    return [
        state, county, site, "88101", poc, str(monitor.latitude), str(monitor.longitude),
        monitor.datum, "PM2.5 - Local Conditions", f"{year}-01-01", f"{hour:02d}:00",
        f"{year}-01-01", f"{gmt:02d}:00", value, "Micrograms/cubic meter (LC)",
        "2", "", qualifier, "FEM", method, METHODS.get(method, "excluded method"),
        "State", "County", "2026-06-25",
    ]


def _zip(year: int, rows: list[list[str]], *, header=HEADER) -> bytes:
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        tail = io.StringIO(newline="")
        csv.writer(tail, lineterminator="\n").writerow(row[5:])
        quoted_key = ",".join(f'"{cell}"' for cell in row[:4])
        text.write(f"{quoted_key},{row[4]},{tail.getvalue()}")
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"hourly_88101_{year}.csv", text.getvalue().encode())
    return output.getvalue()


def _fixture_boundary(tmp_path: Path, rows: list[list[str]]) -> dict:
    boundary = copy.deepcopy(load_boundary())
    raw = _zip(2021, rows)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        member_size = archive.infolist()[0].file_size
    boundary["source"]["archives"][0].update(
        bytes=len(raw), member_bytes=member_size, rows_on_download_page=len(rows),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    chicago = sum(row[0] in {"17", "18", "55"} and row[19] in METHODS for row in rows)
    philadelphia = sum(row[0] in {"10", "42"} and row[19] in METHODS for row in rows)
    boundary["readiness_observed_cells"]["chicago"][2021] = chicago
    boundary["readiness_observed_cells"]["philadelphia"][2021] = philadelphia
    target = tmp_path / "_development_raw/hourly_88101_2021.zip"
    target.parent.mkdir(parents=True)
    target.write_bytes(raw)
    return boundary


def test_boundary_pins_adjusted_t640_segments_and_narrows_rosters() -> None:
    boundary = load_boundary()
    archives = parse_archives(boundary)
    deployments = parse_deployments(boundary)

    assert [row.year for row in archives] == [2021, 2022, 2023]
    assert [row.size for row in archives] == [68_868_169, 75_836_309, 76_998_372]
    assert [len(row.monitors) for row in deployments] == [8, 11, 7]
    assert [row.years for row in deployments] == [(2021, 2022, 2023)] * 2 + [(2022, 2023)]
    assert {"18-127-0024", "27-053-1904"}.isdisjoint(
        item.site_id for deployment in deployments for item in deployment.monitors
    )
    assert boundary["source"]["held_2024_values_opened"] is False
    assert boundary["series_identity"]["explicitly_excluded_methods"] == [
        "170", "183", "236", "238", "638", "738"
    ]


def test_default_plan_is_offline_nonwriting_and_excludes_2024() -> None:
    plan = development_plan(load_boundary())
    assert plan["development_years"] == [2021, 2022, 2023]
    assert plan["held_year"] == 2024
    assert plan["opens_held"] is False
    assert plan["uses_network"] is False
    assert plan["writes_output"] is False
    assert all("2024" not in name for name in plan["development_archives"])


def test_loader_combines_736_and_636_after_site_prefilter_without_imputation(tmp_path: Path) -> None:
    deployments = parse_deployments(load_boundary())
    chicago, philadelphia = deployments[:2]
    c = chicago.monitors[0]
    p = philadelphia.monitors[0]
    rows = [
        _row(c, year=2021, hour=0, method="736", value="-0.5", qualifier="IF"),
        _row(c, year=2021, hour=1, method="636", value="2.5"),
        _row(c, year=2021, hour=2, method="236", value="not-numeric"),
        _row(p, year=2021, hour=0, method="736", value="4.0"),
    ]
    detroit = parse_metadata_deployments(load_metadata_boundary())[-1].monitors[0]
    rows.append(_row(detroit, year=2021, hour=0, method="736", value="not-numeric"))
    boundary = _fixture_boundary(tmp_path, rows)
    traces = load_development_fields(boundary, root=tmp_path, years=(2021,))

    c_trace = traces[("chicago", 2021)]
    p_trace = traces[("philadelphia", 2021)]
    assert c_trace.values.shape == (8760, 8)
    assert p_trace.values.shape == (8760, 11)
    assert c_trace.values[0, 0] == -0.5
    assert c_trace.values[1, 0] == 2.5
    assert np.isnan(c_trace.values[2, 0])
    assert c_trace.qualifiers[0, 0] == "IF"
    assert c_trace.audit["method_counts"]["636"] == 1
    assert c_trace.audit["method_counts"]["736"] == 1
    assert c_trace.audit["method_counts"]["excluded_selected_site_rows"] == 1
    assert c_trace.audit["negative_values"] == 1
    assert c_trace.timestamps_gmt[0].isoformat() == "2021-01-01T06:00:00+00:00"
    assert p_trace.timestamps_gmt[0].isoformat() == "2021-01-01T05:00:00+00:00"
    assert not c_trace.values.flags.writeable


@pytest.mark.parametrize("poison", ["duplicate", "clock", "header"])
def test_loader_rejects_duplicate_clock_or_schema_drift(tmp_path: Path, poison: str) -> None:
    c = parse_deployments(load_boundary())[0].monitors[0]
    rows = [_row(c, year=2021, hour=0)]
    if poison == "duplicate":
        rows.append(_row(c, year=2021, hour=0, method="636"))
    elif poison == "clock":
        rows[0] = _row(c, year=2021, hour=0, gmt_hour=7)
    boundary = _fixture_boundary(tmp_path, rows)
    if poison == "header":
        raw = _zip(2021, rows, header=HEADER[:-1] + ("Changed",))
        target = tmp_path / "_development_raw/hourly_88101_2021.zip"
        target.write_bytes(raw)
        boundary["source"]["archives"][0].update(
            bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
        )
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            boundary["source"]["archives"][0]["member_bytes"] = archive.infolist()[0].file_size
    match = {"duplicate": "duplicate", "clock": "clock", "header": "header"}[poison]
    with pytest.raises(ValueError, match=match):
        load_development_fields(boundary, root=tmp_path, years=(2021,))


def test_held_file_stops_before_archive_access(tmp_path: Path) -> None:
    held = tmp_path / "nested/hourly_88101_2024.zip"
    held.parent.mkdir()
    held.write_bytes(b"poison")
    with pytest.raises(ValueError, match="held 2024"):
        assert_held_unopened(tmp_path)
    with pytest.raises(ValueError, match="held 2024"):
        load_development_fields(load_boundary(), root=tmp_path, years=(2021,))


def test_acquisition_is_atomic_idempotent_and_rejects_bad_bytes(tmp_path: Path) -> None:
    boundary = copy.deepcopy(load_boundary())
    payloads = {}
    for row in boundary["source"]["archives"]:
        year = row["year"]
        raw = _zip(year, [])
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            member_size = archive.infolist()[0].file_size
        row.update(
            bytes=len(raw), member_bytes=member_size, rows_on_download_page=1,
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        payloads[row["url"]] = raw
    first = acquire_development_archives(boundary, root=tmp_path, fetch=payloads.__getitem__)
    second = acquire_development_archives(
        boundary, root=tmp_path, fetch=lambda _: pytest.fail("existing archive fetched")
    )
    assert {row["action"] for row in first} == {"downloaded"}
    assert {row["action"] for row in second} == {"verified"}
    assert not list(tmp_path.rglob("*.part.*"))

    bad_root = tmp_path / "bad"
    with pytest.raises(ValueError, match="identity mismatch"):
        acquire_development_archives(boundary, root=bad_root, fetch=lambda _: b"bad")
    assert not list(bad_root.rglob("*.zip"))


def test_boundary_mutations_fail_closed(tmp_path: Path) -> None:
    source = Path("configs/tasks/epa_aqs_pm25_development_boundary.yaml").read_text()
    for old, new in (
        ("held_2024_values_opened: false", "held_2024_values_opened: true"),
        ("method_code: '736'", "method_code: '236'"),
        ("source_stage_only_no_task_result: true", "source_stage_only_no_task_result: false"),
    ):
        path = tmp_path / f"changed-{len(list(tmp_path.iterdir()))}.yaml"
        path.write_text(source.replace(old, new, 1))
        with pytest.raises(ValueError, match="boundary changed|method segments changed"):
            load_boundary(path)
