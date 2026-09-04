"""Development-only acquisition for the Indoor Spatial Patterns dataset."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Callable, Mapping

import requests
import yaml


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BOUNDARY = ROOT / "configs/tasks/indoor_spatial_patterns_transfer_boundary.yaml"
DEFAULT_SOURCES = ROOT / "configs/datasets/sources.yaml"
DEFAULT_DATA_ROOT = Path.home() / "projects/datasets/indoor_spatial_patterns"
SOURCE_ID = "indoor_spatial_patterns"
EXPECTED_ROLES = {
    "Sample00": "fit",
    "Sample01": "validation",
    "Sample02": "held_deployment",
    "Sample03": "held_deployment",
    "Sample04": "held_deployment",
    "Sample05": "held_deployment",
    "Sample06": "excluded_reference_colocation",
    "Sample07": "excluded_external_station",
}
EXPECTED_LOCATIONS = {
    "Sample00": "LAB1",
    "Sample01": "LAB1",
    "Sample02": "LAB2",
    "Sample03": "LAB2",
    "Sample04": "LAB2",
    "Sample05": "LAB2",
    "Sample06": "REF",
    "Sample07": "EXT",
}
EXPECTED_OSF_FILE_IDS = {
    "Sample00": "ra73v",
    "Sample01": "te24d",
    "Sample02": "qg2ku",
    "Sample03": "ub8k4",
    "Sample04": "s9byf",
    "Sample05": "cax4m",
}
EXPECTED_IDENTITIES = {
    "Sample00": (33437813, "3677558bfe8727c653bcfb9dd8e9040aefd1e6322ad6d644171831d666dbc353"),
    "Sample01": (45273258, "3d0d9cc0f6d7ba69591746c20fc828ef94b3838e123d0cd8c35eabf2a126dcd8"),
    "Sample02": (1974597, "5fa6fd2873b783ba164ee4d624c220c7dd44e2c751428a9e3811a92d877644d1"),
    "Sample03": (19140690, "8ae57913db0edf0b4c0483831d3a4cf9f4093c754d9971ad411b09a365c03384"),
    "Sample04": (2284562, "05cb34ed97965b1bfa34f295f1bd362c7fddfaad3dbe247e30ddf88314b72cf6"),
    "Sample05": (30241562, "dc50e1bd29dfc8f5e940035e22e97545e989828898ca1b65339ab510d234da48"),
    "Sample06": (2436559, "97f9f338bb3b29fa0844c530fa3ae47358c233385f6d2cd9a36d9995fcb52abe"),
    "Sample07": (1631279, "5d5908dbd5a3678252f5e2c70b4ac3f0753a30ac959f63fe030022eb60b9d0ff"),
}
EXPECTED_TIME_URL_IDS = {
    "Sample00": "3ygax",
    "Sample01": "x4p27",
    "Sample02": "sed6z",
    "Sample03": "hgrbu",
    "Sample04": "f92eq",
    "Sample05": "undy7",
}
EXPECTED_TIME_IDENTITIES = {
    "Time00": (3637133, "0b646055bc9ca300c6e507b5e7fade4a0193a6ee799e2c5d705df8ba3f940fee"),
    "Time01": (4769793, "73a827b896b4e7d0f491fbfb487e71c5d43f096752322124124f45498bcc94f4"),
    "Time02": (205502, "6d0f7d0f69be4ae11270f8b66b92b3a56eb40de1f7cc22cd1c341017bce677eb"),
    "Time03": (2063925, "3e7d0a3ef311ac367ad9b0b2233ec5d096a6888d8819eed07469cd2415e314e4"),
    "Time04": (237852, "fe88f0c0356367889d30b0c0396e0323c04ec92b0b36014b10e62a39b3bd2a16"),
    "Time05": (3101708, "46817511029a29d209e02713762a748674920894d59ee00cf88d77bc289ba8f7"),
}
HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class CampaignFile:
    id: str
    location: str
    role: str
    size: int
    sha256: str
    url: str | None = None
    destination: str | None = None

    def __post_init__(self) -> None:
        if self.role != EXPECTED_ROLES.get(self.id):
            raise ValueError(f"unexpected role for {self.id}")
        if (
            self.location != EXPECTED_LOCATIONS.get(self.id)
            or self.size <= 0
            or HEX64.fullmatch(self.sha256) is None
        ):
            raise ValueError(f"invalid campaign identity for {self.id}")
        downloadable = self.role in {"fit", "validation", "held_deployment"}
        if downloadable != (self.url is not None and self.destination is not None):
            raise ValueError(f"incomplete download identity for {self.id}")
        if downloadable:
            file_id = EXPECTED_OSF_FILE_IDS[self.id]
            if self.url != f"https://osf.io/download/{file_id}/":
                raise ValueError(f"noncanonical campaign URL for {self.id}")
            path = PurePosixPath(str(self.destination))
            if path.is_absolute() or ".." in path.parts or str(path) != f"_downloads/{self.id}.mat":
                raise ValueError(f"unsafe campaign destination for {self.id}")


@dataclass(frozen=True)
class TimestampFile:
    campaign: str
    size: int
    sha256: str
    url: str
    destination: str

    @property
    def id(self) -> str:
        return f"Time{self.campaign[-2:]}"

    @property
    def role(self) -> str:
        return EXPECTED_ROLES[self.campaign]

    def __post_init__(self) -> None:
        if self.campaign not in EXPECTED_TIME_URL_IDS:
            raise ValueError(f"unexpected timestamp campaign: {self.campaign}")
        if self.url != f"https://osf.io/download/{EXPECTED_TIME_URL_IDS[self.campaign]}/":
            raise ValueError(f"noncanonical timestamp URL for {self.campaign}")
        if self.destination != f"_downloads/{self.id}.xlsx":
            raise ValueError(f"unsafe timestamp destination for {self.campaign}")
        if self.size <= 0 or HEX64.fullmatch(self.sha256) is None:
            raise ValueError(f"invalid timestamp identity for {self.campaign}")


SourceArtifact = CampaignFile | TimestampFile


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def load_source_catalog(path: str | Path = DEFAULT_SOURCES) -> dict:
    payload = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "source catalog")
    datasets = _mapping(payload.get("datasets"), "source catalog datasets")
    source = _mapping(datasets.get(SOURCE_ID), SOURCE_ID)
    if (
        source.get("access") != "deferred_selective"
        or source.get("files") != []
        or source.get("source_page") != "https://osf.io/zbn8w/"
        or source.get("boundary") != str(DEFAULT_BOUNDARY.relative_to(ROOT))
        or "CC BY 4.0" not in str(source.get("rights_note", ""))
    ):
        raise ValueError("Indoor Spatial Patterns source boundary changed")
    return json.loads(json.dumps(source))


def parse_campaigns(boundary: Mapping[str, object]) -> tuple[CampaignFile, ...]:
    rows = boundary.get("campaigns")
    if not isinstance(rows, list):
        raise ValueError("campaign roster is missing")
    campaigns = tuple(
        CampaignFile(
            id=str(row.get("id", "")),
            location=str(row.get("location", "")),
            role=str(row.get("role", "")),
            size=int(row.get("bytes", 0)),
            sha256=str(row.get("sha256", "")),
            url=None if row.get("url") is None else str(row["url"]),
            destination=None if row.get("destination") is None else str(row["destination"]),
        )
        for raw in rows
        for row in (_mapping(raw, "campaign"),)
    )
    if [row.id for row in campaigns] != list(EXPECTED_ROLES):
        raise ValueError("campaign roster or order changed")
    if len({row.sha256 for row in campaigns}) != len(campaigns):
        raise ValueError("campaign identities are not unique")
    return campaigns


def parse_timestamp_files(boundary: Mapping[str, object]) -> tuple[TimestampFile, ...]:
    rows = boundary.get("timestamp_files")
    if not isinstance(rows, list):
        raise ValueError("timestamp file roster is missing")
    files = tuple(
        TimestampFile(
            campaign=str(row.get("campaign", "")),
            size=int(row.get("bytes", 0)),
            sha256=str(row.get("sha256", "")),
            url=str(row.get("url", "")),
            destination=str(row.get("destination", "")),
        )
        for raw in rows
        for row in (_mapping(raw, "timestamp file"),)
    )
    if [row.campaign for row in files] != list(EXPECTED_TIME_URL_IDS):
        raise ValueError("timestamp file roster or order changed")
    return files


def load_boundary(path: str | Path = DEFAULT_BOUNDARY) -> dict:
    boundary = _mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")), "boundary")
    if (
        boundary.get("schema") != "autorole.indoor_spatial_patterns_transfer_boundary"
        or boundary.get("schema_version") != 1
        or boundary.get("stage") != "development_schema_units_and_clock_audited_before_task_matrix"
    ):
        raise ValueError("unsupported Indoor Spatial Patterns boundary")
    source = _mapping(boundary.get("source"), "boundary source")
    if (
        source.get("catalog_id") != SOURCE_ID
        or source.get("dataset_doi") != "10.17605/OSF.IO/ZBN8W"
        or source.get("license") != "CC-BY-4.0"
        or source.get("project_outcomes_opened_before_initial_boundary") is not False
        or source.get("development_mat_bytes_acquired_after_initial_boundary") is not True
        or source.get("development_numeric_values_analyzed") is not True
        or source.get("development_timestamp_values_analyzed") is not True
        or source.get("held_project_outcomes_opened") is not False
    ):
        raise ValueError("source identity or prior-use boundary changed")
    campaigns = parse_campaigns(boundary)
    if {row.id: (row.size, row.sha256) for row in campaigns} != EXPECTED_IDENTITIES:
        raise ValueError("frozen campaign identity changed")
    timestamp_files = parse_timestamp_files(boundary)
    if {row.id: (row.size, row.sha256) for row in timestamp_files} != EXPECTED_TIME_IDENTITIES:
        raise ValueError("frozen timestamp identity changed")
    split = _mapping(boundary.get("split"), "split")
    role_ids = lambda role: [row.id for row in campaigns if row.role == role]
    expected = {
        "fit": role_ids("fit"),
        "validation": role_ids("validation"),
        "held_deployment": role_ids("held_deployment"),
        "excluded": role_ids("excluded_reference_colocation") + role_ids("excluded_external_station"),
    }
    if any(split.get(key) != value for key, value in expected.items()):
        raise ValueError("campaign split changed")
    if split.get("held_opened") is not False or split.get("held_is_one_indivisible_evaluation") is not True:
        raise ValueError("held deployment boundary changed")
    acquisition = _mapping(boundary.get("acquisition_boundary"), "acquisition boundary")
    if (
        acquisition.get("generic_catalog_files_must_be_empty") is not True
        or acquisition.get("development_allowed_after_this_commit") != ["Sample00", "Sample01"]
        or acquisition.get("held_forbidden_until_final_recipe_commit") != expected["held_deployment"]
    ):
        raise ValueError("acquisition boundary changed")
    readiness = _mapping(boundary.get("development_readiness"), "development readiness")
    expected_rows = {"Sample00": 354695, "Sample01": 466892}
    if (
        readiness.get("observed_at_commit_parent") != "d3cf99c8c787a8ff1ca8b6ae4ac342de3ad64112"
        or {key: readiness.get("campaigns", {}).get(key, {}).get("rows") for key in expected_rows}
        != expected_rows
    ):
        raise ValueError("development readiness identity changed")
    return json.loads(json.dumps(boundary, default=str))


def select_development(boundary: Mapping[str, object]) -> tuple[CampaignFile, ...]:
    selected = tuple(row for row in parse_campaigns(boundary) if row.role in {"fit", "validation"})
    if [row.id for row in selected] != ["Sample00", "Sample01"]:
        raise ValueError("development selection crossed the held boundary")
    return selected


def select_development_files(boundary: Mapping[str, object]) -> tuple[SourceArtifact, ...]:
    values = {row.id: row for row in select_development(boundary)}
    times = {row.campaign: row for row in parse_timestamp_files(boundary) if row.role in {"fit", "validation"}}
    if set(values) != set(times):
        raise ValueError("development values and timestamp files do not align")
    return tuple(item for campaign in values for item in (values[campaign], times[campaign]))


def development_plan(boundary: Mapping[str, object]) -> dict:
    selected = select_development_files(boundary)
    return {
        "schema": "autorole.indoor_spatial_patterns_development_acquisition",
        "schema_version": 1,
        "subset": "Sample00_Sample01_only",
        "development_only": True,
        "held_opened": False,
        "opens_source_bytes": False,
        "decodes_values": False,
        "uses_network": False,
        "writes_output": False,
        "file_count": len(selected),
        "total_bytes": sum(row.size for row in selected),
        "files": [
            {"id": row.id, "url": row.url, "destination": row.destination,
             "bytes": row.size, "sha256": row.sha256}
            for row in selected
        ],
    }


def _response_bytes(url: str) -> bytes:
    response = requests.get(url, timeout=(15, 180))
    response.raise_for_status()
    return response.content


def _target(root: Path, relative: str) -> Path:
    if root.is_symlink():
        raise ValueError(f"source root may not be a symlink: {root}")
    base = root.resolve()
    target = base / relative
    try:
        target.resolve().relative_to(base)
    except ValueError as exc:
        raise ValueError(f"campaign path escapes source root: {relative}") from exc
    return target


def _verify_bytes(campaign: SourceArtifact, data: bytes) -> None:
    if len(data) != campaign.size or hashlib.sha256(data).hexdigest() != campaign.sha256:
        raise ValueError(f"campaign identity mismatch: {campaign.id}")


def _assert_held_absent(boundary: Mapping[str, object], root: Path) -> None:
    artifacts: tuple[SourceArtifact, ...] = (*parse_campaigns(boundary), *parse_timestamp_files(boundary))
    for campaign in artifacts:
        if campaign.role == "held_deployment":
            target = _target(root, str(campaign.destination))
            if target.exists() or target.is_symlink():
                raise ValueError(f"held campaign is already materialized: {campaign.id}")


def acquire_development(
    boundary: Mapping[str, object],
    *,
    root: Path = DEFAULT_DATA_ROOT,
    fetch_bytes: Callable[[str], bytes] = _response_bytes,
) -> dict:
    _assert_held_absent(boundary, root)
    manifest_path = _target(root, "development_manifest.json")
    manifest_temporary = _target(root, ".development_manifest.json.part")
    if manifest_path.is_symlink() or (manifest_path.exists() and not manifest_path.is_file()):
        raise ValueError("unsafe development manifest target")
    if manifest_temporary.exists() or manifest_temporary.is_symlink():
        raise ValueError("stale development manifest temporary file")
    prepared: list[tuple[SourceArtifact, Path, bytes | None, str]] = []
    for campaign in select_development_files(boundary):
        target = _target(root, str(campaign.destination))
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"unsafe existing campaign target: {campaign.id}")
        if target.is_file():
            data = target.read_bytes()
            status = "verified_existing"
            pending = None
        else:
            data = fetch_bytes(str(campaign.url))
            status = "downloaded"
            pending = data
        _verify_bytes(campaign, data)
        prepared.append((campaign, target, pending, status))

    staged: list[Path] = []
    try:
        for _, target, data, _ in prepared:
            if data is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.part")
            with temporary.open("xb") as sink:
                sink.write(data)
                sink.flush()
                os.fsync(sink.fileno())
            staged.append(temporary)
        for (_, target, data, _), temporary in zip(
            (row for row in prepared if row[2] is not None), staged, strict=True
        ):
            assert data is not None
            os.replace(temporary, target)
    finally:
        for temporary in staged:
            if temporary.exists():
                temporary.unlink()
    _assert_held_absent(boundary, root)

    records = [
        {
            "id": campaign.id,
            "path": str(target),
            "bytes": campaign.size,
            "sha256": campaign.sha256,
            "status": status,
        }
        for campaign, target, _, status in prepared
    ]
    manifest = {
        **development_plan(boundary),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "opens_source_bytes": True,
        "decodes_values": False,
        "uses_network": any(status == "downloaded" for _, _, _, status in prepared),
        "writes_output": True,
        "files": records,
    }
    root.mkdir(parents=True, exist_ok=True)
    with manifest_temporary.open("x", encoding="utf-8") as sink:
        sink.write(json.dumps(manifest, indent=2, sort_keys=True))
        sink.flush()
        os.fsync(sink.fileno())
    os.replace(manifest_temporary, manifest_path)
    return {**manifest, "manifest": str(manifest_path)}


__all__ = [
    "CampaignFile",
    "TimestampFile",
    "DEFAULT_BOUNDARY",
    "DEFAULT_DATA_ROOT",
    "acquire_development",
    "development_plan",
    "load_boundary",
    "load_source_catalog",
    "parse_campaigns",
    "parse_timestamp_files",
    "select_development",
    "select_development_files",
]
