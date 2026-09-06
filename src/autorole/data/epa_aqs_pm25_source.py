"""Metadata-only boundary for an EPA AQS cross-city PM2.5 route.

The adapter deliberately cannot read hourly measurements.  It authenticates the
official Site and Monitor Description archives and derives the complete roster
selected by the frozen administrative filter.  Outcome acquisition belongs to a
later, separately reviewed development boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import re
import stat
from typing import Callable, Mapping
import zipfile

import requests
import yaml


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BOUNDARY = ROOT / "configs/tasks/epa_aqs_pm25_cross_city_boundary.yaml"
DEFAULT_SOURCES = ROOT / "configs/datasets/sources.yaml"
DEFAULT_DATA_ROOT = Path.home() / "projects/datasets/epa_aqs_pm25"
SOURCE_ID = "epa_aqs_pm25"
DEPLOYMENT_IDS = ("chicago", "philadelphia", "minneapolis", "detroit")
DEVELOPMENT_IDS = DEPLOYMENT_IDS[:3]
HELD_ID = DEPLOYMENT_IDS[3]
EXPECTED_COUNTS = (9, 11, 8, 8)
APPROVED_DEVELOPMENT_OUTCOMES = {
    f"_development_raw/hourly_88101_{year}.zip" for year in (2021, 2022, 2023)
}
HEX64 = re.compile(r"[0-9a-f]{64}")
MONITOR_ID = re.compile(r"(\d{2})-(\d{3})-(\d{4})-88101-(\d+)")


@dataclass(frozen=True)
class ArchiveIdentity:
    id: str
    url: str
    member: str
    size: int
    sha256: str
    last_modified: str

    def __post_init__(self) -> None:
        expected = {
            "sites": ("aqs_sites.zip", "aqs_sites.csv"),
            "monitors": ("aqs_monitors.zip", "aqs_monitors.csv"),
        }
        names = expected.get(self.id)
        if (
            names is None
            or not self.url.endswith(names[0])
            or self.member != names[1]
            or self.size < 100_000
            or HEX64.fullmatch(self.sha256) is None
            or not self.last_modified.endswith(" GMT")
        ):
            raise ValueError(f"invalid EPA AQS metadata identity: {self.id}")

    @property
    def destination(self) -> str:
        return f"_metadata/{Path(self.url).name}"


@dataclass(frozen=True)
class MonitorIdentity:
    deployment: str
    id: str
    latitude: float
    longitude: float
    datum: str
    first_year: int
    last_sample: date
    measurement_scale: str

    def __post_init__(self) -> None:
        if (
            self.deployment not in DEPLOYMENT_IDS
            or MONITOR_ID.fullmatch(self.id) is None
            or not 24 < self.latitude < 50
            or not -126 < self.longitude < -66
            or self.datum not in {"WGS84", "NAD83"}
            or self.first_year > 2021
            or self.last_sample < date(2024, 12, 31)
            or self.measurement_scale
            not in {"MICROSCALE", "MIDDLE SCALE", "NEIGHBORHOOD", "URBAN SCALE", "REGIONAL SCALE"}
        ):
            raise ValueError(f"invalid EPA AQS monitor identity: {self.id}")

    @property
    def site_id(self) -> str:
        match = MONITOR_ID.fullmatch(self.id)
        assert match is not None
        return "-".join(match.groups()[:3])

    @property
    def poc(self) -> str:
        match = MONITOR_ID.fullmatch(self.id)
        assert match is not None
        return match.group(4)


@dataclass(frozen=True)
class Deployment:
    id: str
    role: str
    cbsa: str
    monitors: tuple[MonitorIdentity, ...]

    def __post_init__(self) -> None:
        roles = {
            "chicago": "development_fit_and_selection",
            "philadelphia": "development_transfer",
            "minneapolis": "development_transfer",
            "detroit": "held_deployment",
        }
        if (
            self.id not in DEPLOYMENT_IDS
            or self.role != roles[self.id]
            or not self.cbsa
            or not self.monitors
            or any(row.deployment != self.id for row in self.monitors)
            or len({row.id for row in self.monitors}) != len(self.monitors)
            or len({row.site_id for row in self.monitors}) != len(self.monitors)
        ):
            raise ValueError(f"invalid EPA AQS deployment: {self.id}")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _parse_date(value: object, label: str) -> date:
    try:
        return date.fromisoformat(str(value))
    except ValueError as error:
        raise ValueError(f"invalid {label}") from error


def load_source_catalog(path: str | Path = DEFAULT_SOURCES) -> dict:
    payload = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "catalog")
    source = _mapping(_mapping(payload.get("datasets"), "datasets").get(SOURCE_ID), SOURCE_ID)
    if (
        source.get("access") != "deferred_selective"
        or source.get("files") != []
        or source.get("source_page")
        != "https://aqs.epa.gov/aqsweb/airdata/download_files.html"
        or source.get("boundary") != str(DEFAULT_BOUNDARY.relative_to(ROOT))
        or "public domain" not in str(source.get("rights_note", ""))
    ):
        raise ValueError("EPA AQS source catalog boundary changed")
    return dict(source)


def parse_archives(boundary: Mapping[str, object]) -> tuple[ArchiveIdentity, ...]:
    source = _mapping(boundary.get("source"), "source")
    rows = source.get("archives")
    if not isinstance(rows, list):
        raise ValueError("EPA AQS metadata archive roster is missing")
    archives = tuple(
        ArchiveIdentity(
            str(row.get("id", "")),
            str(row.get("url", "")),
            str(row.get("member", "")),
            int(row.get("bytes", 0)),
            str(row.get("sha256", "")),
            str(row.get("last_modified", "")),
        )
        for raw in rows
        for row in (_mapping(raw, "archive"),)
    )
    if tuple(row.id for row in archives) != ("sites", "monitors"):
        raise ValueError("EPA AQS metadata archive order changed")
    return archives


def parse_deployments(boundary: Mapping[str, object]) -> tuple[Deployment, ...]:
    rows = boundary.get("deployments")
    if not isinstance(rows, list):
        raise ValueError("EPA AQS deployment roster is missing")
    deployments = []
    for raw in rows:
        row = _mapping(raw, "deployment")
        deployment_id = str(row.get("id", ""))
        monitor_rows = row.get("monitors")
        if not isinstance(monitor_rows, list):
            raise ValueError("EPA AQS monitor roster is missing")
        monitors = tuple(
            MonitorIdentity(
                deployment_id,
                str(monitor.get("id", "")),
                float(monitor.get("lat", float("nan"))),
                float(monitor.get("lon", float("nan"))),
                str(monitor.get("datum", "")),
                int(monitor.get("first_year", 9999)),
                _parse_date(monitor.get("last_sample"), "last sample"),
                str(monitor.get("scale", "")),
            )
            for value in monitor_rows
            for monitor in (_mapping(value, "monitor"),)
        )
        deployments.append(
            Deployment(deployment_id, str(row.get("role", "")), str(row.get("cbsa", "")), monitors)
        )
    result = tuple(deployments)
    if (
        tuple(row.id for row in result) != DEPLOYMENT_IDS
        or tuple(len(row.monitors) for row in result) != EXPECTED_COUNTS
        or len({m.id for row in result for m in row.monitors}) != sum(EXPECTED_COUNTS)
    ):
        raise ValueError("EPA AQS deployment identity or cardinality changed")
    return result


def load_boundary(path: str | Path = DEFAULT_BOUNDARY) -> dict:
    boundary = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "boundary")
    source = _mapping(boundary.get("source"), "source")
    monitor_filter = _mapping(boundary.get("monitor_filter"), "monitor filter")
    split = _mapping(boundary.get("split"), "split")
    acquisition = _mapping(boundary.get("acquisition_boundary"), "acquisition boundary")
    if (
        boundary.get("schema") != "autorole.epa_aqs_pm25_cross_city_boundary"
        or boundary.get("schema_version") != 1
        or boundary.get("stage") != "metadata_only_roster_ready"
        or source.get("catalog_id") != SOURCE_ID
        or source.get("rights") != "US_EPA_AQS_public_domain"
        or source.get("metadata_opened") is not True
        or source.get("hourly_outcomes_opened") is not False
        or monitor_filter.get("parameter_code") != "88101"
        or monitor_filter.get("naaqs_primary") != "Y"
        or monitor_filter.get("latest_method_code") != "636"
        or monitor_filter.get("first_year_at_or_before") != 2021
        or str(monitor_filter.get("last_sample_on_or_after")) != "2024-12-31"
        or split.get("development_years") != [2021, 2022, 2023]
        or split.get("development_deployments") != list(DEVELOPMENT_IDS)
        or split.get("held_year") != 2024
        or split.get("held_deployment") != HELD_ID
        or split.get("held_outcomes_opened") is not False
        or acquisition.get("generic_catalog_files_must_be_empty") is not True
        or acquisition.get("metadata_files_allowed") != ["sites", "monitors"]
        or acquisition.get("hourly_outcome_archives_forbidden_at_this_stage") is not True
    ):
        raise ValueError("EPA AQS source or split boundary changed")
    parse_archives(boundary)
    parse_deployments(boundary)
    return dict(boundary)


def _target(root: Path, archive: ArchiveIdentity) -> Path:
    return root / "_metadata" / Path(archive.url).name


def assert_outcomes_unopened(root: str | Path) -> None:
    base = Path(root)
    if not base.exists():
        return
    forbidden = sorted(
        str(path.relative_to(base))
        for pattern in ("hourly_88101_*", "daily_88101_*", "annual_conc_by_monitor_*")
        for path in base.rglob(pattern)
        if str(path.relative_to(base)) not in APPROVED_DEVELOPMENT_OUTCOMES
    )
    if forbidden:
        raise ValueError(f"EPA AQS outcome archive is already materialized: {forbidden}")


def _verify_archive(identity: ArchiveIdentity, raw: bytes) -> None:
    if len(raw) != identity.size or hashlib.sha256(raw).hexdigest() != identity.sha256:
        raise ValueError(f"EPA AQS metadata identity mismatch: {identity.id}")


def read_verified_archive(identity: ArchiveIdentity, root: str | Path) -> bytes:
    target = _target(Path(root), identity)
    descriptor = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != identity.size:
            raise ValueError(f"unsafe or wrong-size EPA AQS metadata: {identity.id}")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            raw = stream.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    _verify_archive(identity, raw)
    return raw


def _csv_rows(raw: bytes, identity: ArchiveIdentity):
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as error:
        raise ValueError(f"invalid EPA AQS metadata ZIP: {identity.id}") from error
    with archive:
        if archive.namelist() != [identity.member]:
            raise ValueError(f"EPA AQS metadata member changed: {identity.id}")
        info = archive.getinfo(identity.member)
        if info.is_dir() or info.file_size < 100:
            raise ValueError(f"invalid EPA AQS metadata member: {identity.id}")
        with archive.open(info) as stream:
            text = io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")
            yield from csv.DictReader(text)


def _monitor_id(row: Mapping[str, str]) -> str:
    return "-".join(
        (row["State Code"], row["County Code"], row["Site Number"], row["Parameter Code"], row["POC"])
    )


def _eligible(row: Mapping[str, str], deployment: Deployment) -> bool:
    return (
        row["CBSA Name"] == deployment.cbsa
        and row["Parameter Code"] == "88101"
        and row["NAAQS Primary Monitor"] == "Y"
        and row["Last Method Code"] == "636"
        and int(row["First Year of Data"]) <= 2021
        and _parse_date(row["Last Sample Date"], "metadata last sample") >= date(2024, 12, 31)
    )


def _haversine(left: MonitorIdentity, right: MonitorIdentity) -> float:
    radius = 6371.0
    p1, p2 = math.radians(left.latitude), math.radians(right.latitude)
    dp = math.radians(right.latitude - left.latitude)
    dl = math.radians(right.longitude - left.longitude)
    value = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(value))


def validate_metadata_bytes(
    boundary: Mapping[str, object], *, sites_zip: bytes, monitors_zip: bytes
) -> dict[str, object]:
    archives = {row.id: row for row in parse_archives(boundary)}
    deployments = parse_deployments(boundary)
    expected = {row.id: row for deployment in deployments for row in deployment.monitors}
    deployment_for_cbsa = {row.cbsa: row for row in deployments}
    selected: dict[str, Mapping[str, str]] = {}
    for row in _csv_rows(monitors_zip, archives["monitors"]):
        deployment = deployment_for_cbsa.get(row.get("CBSA Name", ""))
        if deployment is not None and _eligible(row, deployment):
            selected[_monitor_id(row)] = row
    if set(selected) != set(expected):
        missing = sorted(set(expected) - set(selected))
        extra = sorted(set(selected) - set(expected))
        raise ValueError(f"EPA AQS filter-derived roster changed: missing={missing}, extra={extra}")
    latest_method = _mapping(boundary.get("monitor_filter"), "monitor filter")["latest_method"]
    for monitor_id, identity in expected.items():
        row = selected[monitor_id]
        if (
            row["Parameter Name"] != "PM2.5 - Local Conditions"
            or row["Last Method"] != latest_method
            or float(row["Latitude"]) != identity.latitude
            or float(row["Longitude"]) != identity.longitude
            or row["Datum"] != identity.datum
            or int(row["First Year of Data"]) != identity.first_year
            or _parse_date(row["Last Sample Date"], "last sample") != identity.last_sample
            or row["Measurement Scale"] != identity.measurement_scale
        ):
            raise ValueError(f"EPA AQS monitor metadata changed: {monitor_id}")
    sites = {}
    for row in _csv_rows(sites_zip, archives["sites"]):
        site_id = "-".join((row["State Code"], row["County Code"], row["Site Number"]))
        if site_id in {monitor.site_id for monitor in expected.values()}:
            sites[site_id] = row
    if set(sites) != {monitor.site_id for monitor in expected.values()}:
        raise ValueError("EPA AQS selected site metadata is incomplete")
    for deployment in deployments:
        for monitor in deployment.monitors:
            row = sites[monitor.site_id]
            if (
                row["CBSA Name"] != deployment.cbsa
                or float(row["Latitude"]) != monitor.latitude
                or float(row["Longitude"]) != monitor.longitude
                or row["Datum"] != monitor.datum
                or row["Site Closed Date"]
            ):
                raise ValueError(f"EPA AQS site metadata changed: {monitor.site_id}")
    extents = {}
    for deployment in deployments:
        pairs = [
            _haversine(left, right)
            for index, left in enumerate(deployment.monitors)
            for right in deployment.monitors[:index]
        ]
        extents[deployment.id] = max(pairs)
    return {
        "source": SOURCE_ID,
        "metadata_only": True,
        "hourly_outcomes_opened": False,
        "deployment_counts": {row.id: len(row.monitors) for row in deployments},
        "maximum_pair_distance_km": extents,
        "monitor_count": len(expected),
        "parameter_code": "88101",
        "latest_method_code": "636",
    }


def validate_metadata_root(
    boundary: Mapping[str, object], *, root: str | Path = DEFAULT_DATA_ROOT
) -> dict[str, object]:
    assert_outcomes_unopened(root)
    archives = {row.id: row for row in parse_archives(boundary)}
    result = validate_metadata_bytes(
        boundary,
        sites_zip=read_verified_archive(archives["sites"], root),
        monitors_zip=read_verified_archive(archives["monitors"], root),
    )
    assert_outcomes_unopened(root)
    return result


def metadata_plan(boundary: Mapping[str, object]) -> dict[str, object]:
    archives = parse_archives(boundary)
    return {
        "source": SOURCE_ID,
        "metadata_files": [row.destination for row in archives],
        "metadata_file_count": len(archives),
        "hourly_outcomes_opened": False,
        "uses_network": False,
        "writes_output": False,
    }


def _network_fetch(url: str) -> bytes:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return bytes(response.content)


def acquire_metadata(
    boundary: Mapping[str, object], *, root: str | Path = DEFAULT_DATA_ROOT,
    fetch: Callable[[str], bytes] = _network_fetch,
) -> tuple[dict[str, object], ...]:
    base = Path(root)
    assert_outcomes_unopened(base)
    if base.exists() and base.is_symlink():
        raise ValueError("EPA AQS data root may not be a symlink")
    records = []
    for identity in parse_archives(boundary):
        target = _target(base, identity)
        if target.exists() or target.is_symlink():
            read_verified_archive(identity, base)
            action = "verified"
        else:
            raw = fetch(identity.url)
            _verify_archive(identity, raw)
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(f".{target.name}.part.{os.getpid()}")
            try:
                with part.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(part, target)
            finally:
                if part.exists():
                    part.unlink()
            action = "downloaded"
        records.append({"id": identity.id, "action": action, "sha256": identity.sha256})
    validate_metadata_root(boundary, root=base)
    return tuple(records)


__all__ = [
    "DEFAULT_BOUNDARY", "DEFAULT_DATA_ROOT", "DEVELOPMENT_IDS", "DEPLOYMENT_IDS",
    "HELD_ID", "ArchiveIdentity", "Deployment", "MonitorIdentity", "acquire_metadata",
    "assert_outcomes_unopened", "load_boundary", "load_source_catalog", "metadata_plan",
    "parse_archives", "parse_deployments", "read_verified_archive",
    "validate_metadata_bytes", "validate_metadata_root",
]
