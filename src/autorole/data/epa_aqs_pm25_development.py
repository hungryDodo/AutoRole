"""Strict development-only loader for EPA AQS adjusted T640 PM2.5 fields."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import io
import math
import os
from pathlib import Path
import re
import stat
from typing import Callable, Iterator, Mapping, Sequence
import zipfile

import numpy as np
import requests
import yaml

from autorole.data.epa_aqs_pm25_source import (
    DEFAULT_BOUNDARY as DEFAULT_METADATA_BOUNDARY,
    DEFAULT_DATA_ROOT,
    DEVELOPMENT_IDS,
    MonitorIdentity,
    load_boundary as load_metadata_boundary,
    parse_deployments as parse_metadata_deployments,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BOUNDARY = ROOT / "configs/tasks/epa_aqs_pm25_development_boundary.yaml"
RAW_SUBDIRECTORY = "_development_raw"
YEARS = (2021, 2022, 2023)
HEX64 = re.compile(r"[0-9a-f]{64}")
HEADER = (
    "State Code", "County Code", "Site Num", "Parameter Code", "POC", "Latitude",
    "Longitude", "Datum", "Parameter Name", "Date Local", "Time Local", "Date GMT",
    "Time GMT", "Sample Measurement", "Units of Measure", "MDL", "Uncertainty",
    "Qualifier", "Method Type", "Method Code", "Method Name", "State Name",
    "County Name", "Date of Last Change",
)
UNIT = "Micrograms/cubic meter (LC)"
METHODS = {
    "636": "Teledyne T640 at 5.0 LPM w/Network Data Alignment enabled - Broadband spectroscopy",
    "736": "Teledyne T640 at 5.0 LPM (Corrected) - Broadband spectroscopy",
}


@dataclass(frozen=True)
class RawArchive:
    year: int
    url: str
    member: str
    size: int
    member_size: int
    rows_on_download_page: int
    sha256: str
    last_modified: str

    def __post_init__(self) -> None:
        stem = f"hourly_88101_{self.year}"
        if (
            self.year not in YEARS
            or self.url != f"https://aqs.epa.gov/aqsweb/airdata/{stem}.zip"
            or self.member != f"{stem}.csv"
            or self.size <= 0
            or self.member_size <= 0
            or self.rows_on_download_page <= 0
            or HEX64.fullmatch(self.sha256) is None
            or not self.last_modified.endswith(" GMT")
        ):
            raise ValueError(f"invalid EPA AQS development archive: {self.year}")

    @property
    def filename(self) -> str:
        return Path(self.url).name

    @property
    def destination(self) -> str:
        return f"{RAW_SUBDIRECTORY}/{self.filename}"


@dataclass(frozen=True)
class DevelopmentDeployment:
    id: str
    utc_offset_hours: int
    years: tuple[int, ...]
    monitors: tuple[MonitorIdentity, ...]

    def __post_init__(self) -> None:
        expected_offsets = {"chicago": -6, "philadelphia": -5, "minneapolis": -6}
        expected_years = {
            "chicago": YEARS,
            "philadelphia": YEARS,
            "minneapolis": (2022, 2023),
        }
        if (
            self.id not in DEVELOPMENT_IDS
            or self.utc_offset_hours != expected_offsets[self.id]
            or self.years != expected_years[self.id]
            or not self.monitors
            or len({row.site_id for row in self.monitors}) != len(self.monitors)
        ):
            raise ValueError(f"invalid EPA AQS development deployment: {self.id}")


@dataclass(frozen=True)
class EPAAQSFieldTrace:
    deployment: str
    year: int
    timestamps_gmt: tuple[datetime, ...]
    node_ids: tuple[str, ...]
    coordinates_lat_lon: np.ndarray
    values: np.ndarray
    observed: np.ndarray
    qualifiers: np.ndarray
    audit: Mapping[str, object]

    def __post_init__(self) -> None:
        shape = (len(self.timestamps_gmt), len(self.node_ids))
        if (
            self.deployment not in DEVELOPMENT_IDS
            or self.year not in YEARS
            or self.values.shape != shape
            or self.observed.shape != shape
            or self.qualifiers.shape != shape
            or self.coordinates_lat_lon.shape != (len(self.node_ids), 2)
            or np.any(np.isfinite(self.values) != self.observed)
            or any(array.flags.writeable for array in (
                self.values, self.observed, self.qualifiers, self.coordinates_lat_lon
            ))
        ):
            raise ValueError("invalid EPA AQS field trace")


@dataclass
class _TraceBuilder:
    deployment: DevelopmentDeployment
    year: int
    values: np.ndarray
    observed: np.ndarray
    qualifiers: np.ndarray
    method_counts: Counter
    qualifier_counts: Counter
    negative_values: int = 0


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def parse_archives(boundary: Mapping[str, object]) -> tuple[RawArchive, ...]:
    rows = _mapping(boundary.get("source"), "source").get("archives")
    if not isinstance(rows, list):
        raise ValueError("EPA AQS development archives are missing")
    result = tuple(
        RawArchive(
            year=int(row.get("year", 0)),
            url=str(row.get("url", "")),
            member=str(row.get("member", "")),
            size=int(row.get("bytes", 0)),
            member_size=int(row.get("member_bytes", 0)),
            rows_on_download_page=int(row.get("rows_on_download_page", 0)),
            sha256=str(row.get("sha256", "")),
            last_modified=str(row.get("last_modified", "")),
        )
        for raw in rows
        for row in (_mapping(raw, "archive"),)
    )
    if tuple(row.year for row in result) != YEARS or len({row.sha256 for row in result}) != 3:
        raise ValueError("EPA AQS development archive roster changed")
    return result


def parse_deployments(
    boundary: Mapping[str, object], metadata: Mapping[str, object] | None = None
) -> tuple[DevelopmentDeployment, ...]:
    metadata_deployments = parse_metadata_deployments(metadata or load_metadata_boundary())
    by_deployment = {row.id: {item.site_id: item for item in row.monitors} for row in metadata_deployments}
    rows = _mapping(boundary.get("deployments"), "deployments")
    deployments = []
    for deployment_id in DEVELOPMENT_IDS:
        row = _mapping(rows.get(deployment_id), deployment_id)
        sites = row.get("sites")
        if not isinstance(sites, list):
            raise ValueError(f"EPA AQS site roster is missing: {deployment_id}")
        try:
            monitors = tuple(by_deployment[deployment_id][str(site)] for site in sites)
        except KeyError as error:
            raise ValueError(f"unknown EPA AQS development site: {error.args[0]}") from error
        deployments.append(
            DevelopmentDeployment(
                deployment_id,
                int(row.get("utc_offset_hours", 0)),
                tuple(int(year) for year in row.get("years", [])),
                monitors,
            )
        )
    result = tuple(deployments)
    if tuple(len(row.monitors) for row in result) != (8, 11, 7):
        raise ValueError("EPA AQS adjusted-T640 roster changed")
    excluded = boundary.get("excluded_metadata_candidates")
    if not isinstance(excluded, list) or [row.get("site") for row in excluded] != [
        "18-127-0024", "27-053-1904"
    ]:
        raise ValueError("EPA AQS excluded metadata candidates changed")
    selected = {item.site_id for row in result for item in row.monitors}
    if selected & {"18-127-0024", "27-053-1904"} or len(selected) != 26:
        raise ValueError("EPA AQS development sites overlap exclusions")
    return result


def load_boundary(path: str | Path = DEFAULT_BOUNDARY) -> dict:
    boundary = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "boundary")
    source = _mapping(boundary.get("source"), "source")
    identity = _mapping(boundary.get("series_identity"), "series identity")
    acquisition = _mapping(boundary.get("acquisition_boundary"), "acquisition boundary")
    scientific = _mapping(boundary.get("scientific_boundary"), "scientific boundary")
    if (
        boundary.get("schema") != "autorole.epa_aqs_pm25_development_boundary"
        or boundary.get("schema_version") != 1
        or boundary.get("stage") != "development_source_and_schema_ready"
        or source.get("metadata_boundary") != str(DEFAULT_METADATA_BOUNDARY.relative_to(ROOT))
        or source.get("development_values_opened") is not True
        or source.get("held_2024_values_opened") is not False
        or identity.get("parameter_code") != "88101"
        or identity.get("unit") != UNIT
        or identity.get("method_type") != "FEM"
        or identity.get("missing_semantics") != "absent_row_is_unavailable_no_imputation"
        or identity.get("qualifier_semantics") != "preserve_verbatim_for_later_predeclared_sensitivity"
        or identity.get("negative_values") != "preserve_as_valid_AQS_samples"
        or acquisition.get("root_subdirectory") != RAW_SUBDIRECTORY
        or acquisition.get("held_year_forbidden") != 2024
        or acquisition.get("held_deployment_forbidden") != "detroit"
        or scientific.get("source_stage_only_no_task_result") is not True
        or scientific.get("station_ids_may_not_transfer_across_deployments") is not True
    ):
        raise ValueError("EPA AQS development boundary changed")
    segments = _mapping(identity.get("accepted_method_segments"), "method segments")
    if any(
        _mapping(segments.get(label), label).get("method_code") != code
        or _mapping(segments.get(label), label).get("method_name") != METHODS[code]
        or _mapping(segments.get(label), label).get("poc_offset_from_metadata") != offset
        for label, code, offset in (("corrected_historical", "736", 20), ("network_aligned", "636", 0))
    ):
        raise ValueError("EPA AQS accepted method segments changed")
    archives = parse_archives(boundary)
    expected_archives = (
        (68_868_169, 2_382_296_212, 8_620_507),
        (75_836_309, 2_626_886_093, 9_505_464),
        (76_998_372, 2_625_915_829, 9_350_315),
    )
    if tuple((row.size, row.member_size, row.rows_on_download_page) for row in archives) != expected_archives:
        raise ValueError("EPA AQS canonical development archive sizes changed")
    parse_deployments(boundary)
    return dict(boundary)


def development_plan(boundary: Mapping[str, object]) -> dict[str, object]:
    archives = parse_archives(boundary)
    return {
        "source": "epa_aqs_pm25",
        "development_archives": [row.destination for row in archives],
        "development_years": list(YEARS),
        "held_year": 2024,
        "opens_held": False,
        "uses_network": False,
        "writes_output": False,
    }


def assert_held_unopened(root: str | Path = DEFAULT_DATA_ROOT) -> None:
    base = Path(root)
    if not base.exists():
        return
    forbidden = sorted(
        str(path.relative_to(base)) for path in base.rglob("*88101*2024*")
        if path.is_file() or path.is_symlink()
    )
    if forbidden:
        raise ValueError(f"EPA AQS held 2024 outcome is materialized: {forbidden}")


def _archive_path(root: str | Path, identity: RawArchive) -> Path:
    return Path(root) / identity.destination


def _sha256_stream(stream: io.BufferedReader) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


@contextmanager
def _verified_zip(identity: RawArchive, root: str | Path) -> Iterator[zipfile.ZipFile]:
    path = _archive_path(root, identity)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_size != identity.size:
            raise ValueError(f"unsafe or wrong-size EPA AQS development archive: {identity.year}")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            if _sha256_stream(stream) != identity.sha256:
                raise ValueError(f"EPA AQS development archive hash changed: {identity.year}")
            stream.seek(0)
            with zipfile.ZipFile(stream) as archive:
                infos = archive.infolist()
                if (
                    len(infos) != 1 or infos[0].filename != identity.member
                    or infos[0].is_dir() or infos[0].file_size != identity.member_size
                ):
                    raise ValueError(f"EPA AQS development ZIP member changed: {identity.year}")
                yield archive
            after = os.fstat(stream.fileno())
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
            ):
                raise ValueError(f"EPA AQS archive changed while open: {identity.year}")
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _verify_download(identity: RawArchive, raw: bytes) -> None:
    if len(raw) != identity.size or hashlib.sha256(raw).hexdigest() != identity.sha256:
        raise ValueError(f"EPA AQS development download identity mismatch: {identity.year}")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        infos = archive.infolist()
        if len(infos) != 1 or infos[0].filename != identity.member or infos[0].file_size != identity.member_size:
            raise ValueError(f"EPA AQS development download member changed: {identity.year}")


def _network_fetch(url: str) -> bytes:
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    return bytes(response.content)


def acquire_development_archives(
    boundary: Mapping[str, object], *, root: str | Path = DEFAULT_DATA_ROOT,
    fetch: Callable[[str], bytes] = _network_fetch,
) -> tuple[dict[str, object], ...]:
    base = Path(root)
    assert_held_unopened(base)
    if base.exists() and base.is_symlink():
        raise ValueError("EPA AQS data root may not be a symlink")
    records = []
    for identity in parse_archives(boundary):
        target = _archive_path(base, identity)
        if target.exists() or target.is_symlink():
            with _verified_zip(identity, base):
                pass
            action = "verified"
        else:
            raw = fetch(identity.url)
            _verify_download(identity, raw)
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
        records.append({"year": identity.year, "action": action, "sha256": identity.sha256})
    assert_held_unopened(base)
    return tuple(records)


def _builder(deployment: DevelopmentDeployment, year: int) -> _TraceBuilder:
    shape = (8760, len(deployment.monitors))
    return _TraceBuilder(
        deployment, year, np.full(shape, np.nan), np.zeros(shape, dtype=np.bool_),
        np.full(shape, "", dtype="<U8"), Counter(), Counter()
    )


def _row_prefix(monitor: MonitorIdentity) -> bytes:
    state, county, site = monitor.site_id.split("-")
    return f'"{state}","{county}","{site}","88101",'.encode()


def _accepted(row: Sequence[str], index: Mapping[str, int], monitor: MonitorIdentity) -> bool:
    code, poc = row[index["Method Code"]], row[index["POC"]]
    offset = 20 if code == "736" else 0
    return code in METHODS and poc == str(int(monitor.poc) + offset)


def _parse_hour(row: Sequence[str], index: Mapping[str, int], deployment: DevelopmentDeployment,
                year: int) -> tuple[int, datetime]:
    try:
        local = datetime.strptime(
            f'{row[index["Date Local"]]} {row[index["Time Local"]]}', "%Y-%m-%d %H:%M"
        )
        gmt = datetime.strptime(
            f'{row[index["Date GMT"]]} {row[index["Time GMT"]]}', "%Y-%m-%d %H:%M"
        ).replace(tzinfo=timezone.utc)
    except ValueError as error:
        raise ValueError("invalid EPA AQS hourly timestamp") from error
    start = datetime(year, 1, 1)
    ordinal = int((local - start).total_seconds() // 3600)
    expected_gmt = local.replace(tzinfo=timezone(timedelta(hours=deployment.utc_offset_hours))).astimezone(timezone.utc)
    if (
        local.year != year or local.minute or local.second or not 0 <= ordinal < 8760
        or local != start + timedelta(hours=ordinal) or gmt != expected_gmt
    ):
        raise ValueError("EPA AQS local/GMT clock or annual membership changed")
    return ordinal, gmt


def _read_year(identity: RawArchive, root: str | Path,
               active: Sequence[DevelopmentDeployment]) -> dict[str, _TraceBuilder]:
    builders = {row.id: _builder(row, identity.year) for row in active}
    lookup = {
        monitor.site_id: (deployment, monitor, offset)
        for deployment in active
        for offset, monitor in enumerate(deployment.monitors)
    }
    prefixes = tuple(_row_prefix(monitor) for _, monitor, _ in lookup.values())
    excluded_methods = Counter()
    with _verified_zip(identity, root) as archive, archive.open(identity.member) as stream:
        header = tuple(next(csv.reader([stream.readline().decode("utf-8-sig").rstrip("\r\n")])))
        if header != HEADER:
            raise ValueError(f"EPA AQS hourly header changed: {identity.year}")
        index = {name: position for position, name in enumerate(header)}
        for raw in stream:
            if not raw.startswith(prefixes):
                continue
            try:
                row = next(csv.reader([raw.decode("utf-8")]))
            except (UnicodeDecodeError, csv.Error) as error:
                raise ValueError("invalid selected EPA AQS CSV row") from error
            if len(row) != len(HEADER):
                raise ValueError("selected EPA AQS row width changed")
            site_id = "-".join((row[0], row[1], row[2]))
            deployment, monitor, node = lookup[site_id]
            if not _accepted(row, index, monitor):
                excluded_methods[(deployment.id, row[index["Method Code"]])] += 1
                continue
            if (
                row[index["Parameter Name"]] != "PM2.5 - Local Conditions"
                or row[index["Units of Measure"]] != UNIT
                or row[index["Method Type"]] != "FEM"
                or row[index["Method Name"]] != METHODS[row[index["Method Code"]]]
                or float(row[index["Latitude"]]) != monitor.latitude
                or float(row[index["Longitude"]]) != monitor.longitude
                or row[index["Datum"]] != monitor.datum
            ):
                raise ValueError(f"EPA AQS selected series identity changed: {site_id}")
            ordinal, _ = _parse_hour(row, index, deployment, identity.year)
            builder = builders[deployment.id]
            if builder.observed[ordinal, node]:
                raise ValueError(f"duplicate adjusted EPA AQS site-hour: {site_id}/{ordinal}")
            try:
                value = float(row[index["Sample Measurement"]])
                datetime.strptime(row[index["Date of Last Change"]], "%Y-%m-%d")
            except ValueError as error:
                raise ValueError("invalid selected EPA AQS numeric/date value") from error
            if not math.isfinite(value):
                raise ValueError("nonfinite selected EPA AQS measurement")
            qualifier = row[index["Qualifier"]]
            if len(qualifier) > 8:
                raise ValueError("EPA AQS qualifier representation changed")
            builder.values[ordinal, node] = value
            builder.observed[ordinal, node] = True
            builder.qualifiers[ordinal, node] = qualifier
            builder.method_counts[row[index["Method Code"]]] += 1
            builder.qualifier_counts[qualifier] += 1
            builder.negative_values += int(value < 0)
    for builder in builders.values():
        builder.method_counts["excluded_selected_site_rows"] = sum(
            count for (deployment_id, _), count in excluded_methods.items()
            if deployment_id == builder.deployment.id
        )
    return builders


def _trace(builder: _TraceBuilder, archive: RawArchive,
           readiness: Mapping[str, object]) -> EPAAQSFieldTrace:
    deployment, year = builder.deployment, builder.year
    expected = int(_mapping(readiness.get(deployment.id), deployment.id).get(year, -1))
    observed_cells = int(builder.observed.sum())
    if observed_cells != expected:
        raise ValueError(
            f"EPA AQS development observed count changed: {deployment.id}/{year} "
            f"expected={expected} actual={observed_cells}"
        )
    local_start = datetime(year, 1, 1, tzinfo=timezone(timedelta(hours=deployment.utc_offset_hours)))
    timestamps = tuple((local_start + timedelta(hours=i)).astimezone(timezone.utc) for i in range(8760))
    coordinates = np.asarray(
        [(row.latitude, row.longitude) for row in deployment.monitors], dtype=np.float64
    )
    for array in (builder.values, builder.observed, builder.qualifiers, coordinates):
        array.setflags(write=False)
    per_node = {
        monitor.site_id: int(builder.observed[:, index].sum())
        for index, monitor in enumerate(deployment.monitors)
    }
    return EPAAQSFieldTrace(
        deployment.id, year, timestamps,
        tuple(row.site_id for row in deployment.monitors), coordinates,
        builder.values, builder.observed, builder.qualifiers,
        {
            "source": "EPA AQS hourly 88101",
            "archive_sha256": archive.sha256,
            "observed_cells": observed_cells,
            "missing_cells": int(builder.observed.size - observed_cells),
            "observed_fraction": observed_cells / builder.observed.size,
            "complete_hours": int(np.all(builder.observed, axis=1).sum()),
            "at_least_half_nodes_hours": int(
                (builder.observed.sum(axis=1) >= math.ceil(len(deployment.monitors) / 2)).sum()
            ),
            "per_node_observed": per_node,
            "method_counts": dict(sorted(builder.method_counts.items())),
            "qualifier_counts": dict(sorted(builder.qualifier_counts.items())),
            "negative_values": builder.negative_values,
            "adjusted_method_segments": ["736_corrected_historical", "636_network_aligned"],
            "original_236_excluded": True,
            "held_year": 2024,
            "held_values_opened": False,
        },
    )


def load_development_fields(
    boundary: Mapping[str, object], *, root: str | Path = DEFAULT_DATA_ROOT,
    years: Sequence[int] = YEARS,
) -> Mapping[tuple[str, int], EPAAQSFieldTrace]:
    selected_years = tuple(int(year) for year in years)
    if not selected_years or tuple(year for year in YEARS if year in selected_years) != selected_years:
        raise ValueError("EPA AQS years must be an ordered nonempty development subset")
    assert_held_unopened(root)
    archives = {row.year: row for row in parse_archives(boundary)}
    deployments = parse_deployments(boundary)
    readiness = _mapping(boundary.get("readiness_observed_cells"), "readiness")
    result = {}
    for year in selected_years:
        active = tuple(row for row in deployments if year in row.years)
        builders = _read_year(archives[year], root, active)
        result.update({
            (row.id, year): _trace(builders[row.id], archives[year], readiness)
            for row in active
        })
    assert_held_unopened(root)
    return result


__all__ = [
    "DEFAULT_BOUNDARY", "EPAAQSFieldTrace", "HEADER", "METHODS", "RAW_SUBDIRECTORY",
    "RawArchive", "DevelopmentDeployment", "acquire_development_archives",
    "assert_held_unopened", "development_plan", "load_boundary", "load_development_fields",
    "parse_archives", "parse_deployments",
]
