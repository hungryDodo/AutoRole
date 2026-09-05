"""Selective source boundary for the UK-AIR London PM2.5 replication."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from typing import Callable, Mapping

import requests
import yaml


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BOUNDARY = ROOT / "configs/tasks/uk_air_london_pm25_transfer_boundary.yaml"
DEFAULT_SOURCES = ROOT / "configs/datasets/sources.yaml"
DEFAULT_DATA_ROOT = Path.home() / "projects/datasets/uk_air_london_pm25"
SOURCE_ID = "uk_air_london_pm25"
SITE_IDS = ("BEX", "HRL", "KC1", "TED2", "HP1")
SITE_NAMES = {
    "BEX": "London Bexley",
    "HRL": "London Harlington",
    "KC1": "London N. Kensington",
    "TED2": "London Teddington Bushy Park",
    "HP1": "London Honor Oak Park",
}
DEVELOPMENT_YEARS = (2021, 2022, 2023)
HELD_YEAR = 2024
HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Station:
    id: str
    uka_id: str
    name: str
    latitude: float
    longitude: float
    environment: str
    hourly_pm25_start: date

    def __post_init__(self) -> None:
        if (
            self.id not in SITE_IDS
            or self.name != SITE_NAMES[self.id]
            or not self.uka_id.startswith("UKA")
            or not 51.3 < self.latitude < 51.7
            or not -0.6 < self.longitude < 0.3
            or self.environment
            not in {"suburban_background", "urban_industrial", "urban_background"}
        ):
            raise ValueError(f"invalid UK-AIR station metadata: {self.id}")

    @property
    def site_page(self) -> str:
        return f"https://uk-air.defra.gov.uk/networks/site-info?site_id={self.id}"


@dataclass(frozen=True)
class DevelopmentFile:
    site: str
    year: int
    size: int
    sha256: str
    supplied: date

    def __post_init__(self) -> None:
        if (
            self.site not in SITE_IDS
            or self.year not in DEVELOPMENT_YEARS
            or self.size <= 0
            or HEX64.fullmatch(self.sha256) is None
            or self.supplied <= date(self.year, 12, 31)
        ):
            raise ValueError(f"invalid UK-AIR development identity: {self.site}/{self.year}")

    @property
    def filename(self) -> str:
        return f"{self.site}_{self.year}.csv"

    @property
    def destination(self) -> str:
        return f"_downloads/{self.filename}"

    @property
    def url(self) -> str:
        return (
            "https://uk-air.defra.gov.uk/datastore/data_files/site_data/"
            f"{self.filename}?v=1"
        )


@dataclass(frozen=True)
class HeldFile:
    site: str
    year: int
    size_at_freeze: int
    etag_at_freeze: str
    last_modified_at_freeze: str

    def __post_init__(self) -> None:
        if (
            self.site not in SITE_IDS
            or self.year != HELD_YEAR
            or self.size_at_freeze <= 0
            or not self.etag_at_freeze.startswith('"')
            or not self.etag_at_freeze.endswith('"')
            or not self.last_modified_at_freeze.endswith(" GMT")
        ):
            raise ValueError(f"invalid UK-AIR held metadata: {self.site}/{self.year}")

    @property
    def filename(self) -> str:
        return f"{self.site}_{self.year}.csv"

    @property
    def destination(self) -> str:
        return f"_downloads/{self.filename}"


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_source_catalog(path: str | Path = DEFAULT_SOURCES) -> dict:
    payload = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "catalog")
    source = _mapping(_mapping(payload.get("datasets"), "datasets").get(SOURCE_ID), SOURCE_ID)
    if (
        source.get("access") != "deferred_selective"
        or source.get("files") != []
        or source.get("source_page")
        != "https://uk-air.defra.gov.uk/networks/network-info?view=ALN"
        or source.get("boundary") != str(DEFAULT_BOUNDARY.relative_to(ROOT))
        or "Open Government Licence v3.0" not in str(source.get("rights_note", ""))
    ):
        raise ValueError("UK-AIR source catalog boundary changed")
    return json.loads(json.dumps(source))


def _parse_date(value: object, label: str) -> date:
    try:
        return date.fromisoformat(str(value))
    except ValueError as error:
        raise ValueError(f"invalid {label}") from error


def parse_stations(boundary: Mapping[str, object]) -> tuple[Station, ...]:
    rows = boundary.get("sites")
    if not isinstance(rows, list):
        raise ValueError("UK-AIR station roster is missing")
    stations = tuple(
        Station(
            id=str(row.get("id", "")),
            uka_id=str(row.get("uka_id", "")),
            name=str(row.get("name", "")),
            latitude=float(row.get("latitude", float("nan"))),
            longitude=float(row.get("longitude", float("nan"))),
            environment=str(row.get("environment", "")),
            hourly_pm25_start=_parse_date(row.get("hourly_pm25_start"), "start date"),
        )
        for raw in rows
        for row in (_mapping(raw, "station"),)
    )
    if tuple(row.id for row in stations) != SITE_IDS or len({row.uka_id for row in stations}) != 5:
        raise ValueError("UK-AIR station roster or order changed")
    return stations


def parse_development_files(boundary: Mapping[str, object]) -> tuple[DevelopmentFile, ...]:
    rows = boundary.get("development_files")
    if not isinstance(rows, list):
        raise ValueError("UK-AIR development file roster is missing")
    files = tuple(
        DevelopmentFile(
            site=str(row.get("site", "")),
            year=int(row.get("year", 0)),
            size=int(row.get("bytes", 0)),
            sha256=str(row.get("sha256", "")),
            supplied=_parse_date(row.get("supplied"), "supply date"),
        )
        for raw in rows
        for row in (_mapping(raw, "development file"),)
    )
    expected = tuple((year, site) for year in DEVELOPMENT_YEARS for site in SITE_IDS)
    if tuple((row.year, row.site) for row in files) != expected:
        raise ValueError("UK-AIR development file roster or order changed")
    if len({row.sha256 for row in files}) != len(files):
        raise ValueError("UK-AIR development file identities are not unique")
    return files


def parse_held_files(boundary: Mapping[str, object]) -> tuple[HeldFile, ...]:
    rows = boundary.get("held_files")
    if not isinstance(rows, list):
        raise ValueError("UK-AIR held file roster is missing")
    files = tuple(
        HeldFile(
            site=str(row.get("site", "")),
            year=int(row.get("year", 0)),
            size_at_freeze=int(row.get("bytes_at_freeze", 0)),
            etag_at_freeze=str(row.get("etag_at_freeze", "")),
            last_modified_at_freeze=str(row.get("last_modified_at_freeze", "")),
        )
        for raw in rows
        for row in (_mapping(raw, "held file"),)
    )
    if tuple(row.site for row in files) != SITE_IDS:
        raise ValueError("UK-AIR held file roster or order changed")
    return files


def load_boundary(path: str | Path = DEFAULT_BOUNDARY) -> dict:
    boundary = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "boundary")
    if (
        boundary.get("schema") != "autorole.uk_air_london_pm25_transfer_boundary"
        or boundary.get("schema_version") != 1
        or boundary.get("stage") != "development_source_and_schema_ready"
    ):
        raise ValueError("unsupported UK-AIR boundary")
    source = _mapping(boundary.get("source"), "source")
    split = _mapping(boundary.get("split"), "split")
    acquisition = _mapping(boundary.get("acquisition_boundary"), "acquisition boundary")
    if (
        source.get("catalog_id") != SOURCE_ID
        or source.get("licence") != "OGL-3.0"
        or source.get("clock") != "GMT hour ending"
        or source.get("canonical_unit") != "ugm-3 (Ref.eq)"
        or source.get("held_2024_values_opened") is not False
        or split.get("model_fit_year") != 2021
        or split.get("mechanism_fit_year") != 2022
        or split.get("development_replication_year") != 2023
        or split.get("held_year") != HELD_YEAR
        or split.get("held_opened") is not False
        or acquisition.get("generic_catalog_files_must_be_empty") is not True
        or acquisition.get("development_allowed") != list(DEVELOPMENT_YEARS)
        or acquisition.get("held_forbidden") != [HELD_YEAR]
    ):
        raise ValueError("UK-AIR source, split, or acquisition boundary changed")
    parse_stations(boundary)
    parse_development_files(boundary)
    parse_held_files(boundary)
    return json.loads(json.dumps(boundary, default=str))


def _target(root: Path, destination: str) -> Path:
    relative = PurePosixPath(destination)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe UK-AIR destination")
    return root.joinpath(*relative.parts)


def assert_held_unopened(boundary: Mapping[str, object], root: str | Path) -> None:
    base = Path(root)
    materialized = [
        row.filename
        for row in parse_held_files(boundary)
        if _target(base, row.destination).exists()
        or _target(base, row.destination).is_symlink()
    ]
    if materialized:
        raise ValueError(f"UK-AIR held year is already materialized: {materialized}")


def _verify_raw(row: DevelopmentFile, raw: bytes) -> None:
    if len(raw) != row.size or hashlib.sha256(raw).hexdigest() != row.sha256:
        raise ValueError(f"UK-AIR identity mismatch: {row.filename}")


def read_verified_file(row: DevelopmentFile, root: str | Path) -> bytes:
    target = _target(Path(root), row.destination)
    descriptor = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size != row.size:
            raise ValueError(f"unsafe or wrong-size UK-AIR file: {row.filename}")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            raw = stream.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    _verify_raw(row, raw)
    return raw


def _network_fetch(url: str) -> bytes:
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return bytes(response.content)


def acquire_verified_files(
    files: tuple[DevelopmentFile, ...],
    *,
    root: str | Path,
    fetch: Callable[[str], bytes] = _network_fetch,
) -> tuple[dict[str, object], ...]:
    base = Path(root)
    if base.exists() and base.is_symlink():
        raise ValueError("UK-AIR data root may not be a symlink")
    records: list[dict[str, object]] = []
    for row in files:
        target = _target(base, row.destination)
        if target.exists() or target.is_symlink():
            read_verified_file(row, base)
            action = "verified"
        else:
            raw = fetch(row.url)
            _verify_raw(row, raw)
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
            read_verified_file(row, base)
            action = "downloaded"
        records.append({"file": row.filename, "action": action, "sha256": row.sha256})
    return tuple(records)


def development_plan(boundary: Mapping[str, object]) -> dict[str, object]:
    files = parse_development_files(boundary)
    return {
        "source": SOURCE_ID,
        "development_files": [row.filename for row in files],
        "development_file_count": len(files),
        "held_year": HELD_YEAR,
        "held_file_count": len(parse_held_files(boundary)),
        "opens_held": False,
        "uses_network": False,
        "writes_output": False,
    }


def acquire_development(
    boundary: Mapping[str, object],
    *,
    root: str | Path = DEFAULT_DATA_ROOT,
    fetch: Callable[[str], bytes] = _network_fetch,
) -> dict[str, object]:
    assert_held_unopened(boundary, root)
    records = acquire_verified_files(parse_development_files(boundary), root=root, fetch=fetch)
    assert_held_unopened(boundary, root)
    return {
        **development_plan(boundary),
        "uses_network": any(row["action"] == "downloaded" for row in records),
        "writes_output": any(row["action"] == "downloaded" for row in records),
        "records": list(records),
    }


__all__ = [
    "DEFAULT_BOUNDARY",
    "DEFAULT_DATA_ROOT",
    "DEFAULT_SOURCES",
    "DEVELOPMENT_YEARS",
    "DevelopmentFile",
    "HELD_YEAR",
    "SITE_IDS",
    "Station",
    "acquire_development",
    "acquire_verified_files",
    "assert_held_unopened",
    "development_plan",
    "load_boundary",
    "load_source_catalog",
    "parse_development_files",
    "parse_held_files",
    "parse_stations",
    "read_verified_file",
]
