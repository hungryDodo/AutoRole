#!/usr/bin/env python3
"""Qualify pinned PeMS station roster metadata without reading traffic values."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import sys
import time

import yaml

import audit_sensorscope_metadata as resource_caps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from autorole.utils.provenance import (  # noqa: E402
    committed_bytes,
    file_evidence,
    repository_state,
    strict_json_object,
    write_exclusive_json,
)

SCHEMA = "autorole.pems-roster-result.v1"
FETCH_SCHEMA = "autorole.pinned-github-metadata-fetch.v1"
REQUIRED_COLUMNS = ("sensor_id", "latitude", "longitude")
HEADERLESS_MODE = "explicit_headerless_sensor_id_latitude_longitude"
NAMED_MODE = "named_columns"
ROSTER_PATHS = (
    "data/sensor_graph/graph_sensor_locations.csv",
    "data/sensor_graph/graph_sensor_locations_bay.csv",
)
ALLOWED_METADATA = {"LICENSE", *ROSTER_PATHS,
                    "data/sensor_graph/graph_sensor_ids.txt",
                    "data/sensor_graph/graph_sensor_ids_bay.txt"}


class QualificationError(ValueError):
    """A source or schema condition prevents structural roster qualification."""


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def git_blob_sha1(raw: bytes) -> str:
    """Return the Git SHA-1 for exact bytes, including CRLF when present."""
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def _integer(token: str, label: str) -> int:
    if not re.fullmatch(r"0|[1-9][0-9]*", token):
        raise QualificationError(f"{label} must be a canonical nonnegative integer")
    return int(token)


def _coordinate(token: str, label: str, lower: float, upper: float) -> float:
    try:
        value = float(token)
    except ValueError as error:
        raise QualificationError(f"{label} is not a decimal degree") from error
    if not math.isfinite(value) or not lower <= value <= upper:
        raise QualificationError(f"{label} is not a finite valid-degree coordinate")
    return value


def parse_station_id_list(raw: bytes) -> list[int]:
    """Parse a comma/whitespace-separated station roster without substitutions."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise QualificationError("station ID list is not UTF-8") from error
    if not text.strip() or re.search(r"(^|,)\s*(,|$)", text):
        raise QualificationError("station ID list has an empty token")
    ids = [_integer(token, "station ID list token") for token in re.split(r"[\s,]+", text.strip())]
    if len(ids) != len(set(ids)):
        raise QualificationError("station ID list has duplicate IDs")
    return ids


def check_station_id_order(ids: list[int], raw: bytes) -> None:
    if ids != parse_station_id_list(raw):
        raise QualificationError("station ID list mismatch")


def nominal_distances(coordinates: list[tuple[float, float]]) -> dict[str, object]:
    radians = [(math.radians(lat), math.radians(lon)) for lat, lon in coordinates]
    positive = []
    for i, (lat, lon) in enumerate(radians):
        for other_lat, other_lon in radians[i + 1:]:
            a = math.sin((other_lat - lat) / 2) ** 2 + math.cos(lat) * math.cos(other_lat) * math.sin((other_lon - lon) / 2) ** 2
            distance = 2 * 6371000 * math.asin(math.sqrt(min(1.0, max(0.0, a))))
            if distance > 0:
                positive.append(distance)
    return {"earth_radius_m": 6371000,
            "minimum_positive_pairwise_m": min(positive) if positive else None,
            "maximum_pairwise_m": max(positive) if positive else 0.0,
            "scope": "nominal geographic coordinates; not radio or a density intervention"}


def parse_roster(raw: bytes, *, header_mode: str = NAMED_MODE) -> dict[str, object]:
    """Strictly parse a roster. Headerless input is rejected unless explicitly enabled."""
    if header_mode not in (NAMED_MODE, HEADERLESS_MODE):
        raise QualificationError(f"unsupported roster header mode: {header_mode}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise QualificationError("roster is not UTF-8") from error
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        raise QualificationError("roster is empty")
    if header_mode == NAMED_MODE:
        field_names = rows.pop(0)
        if len(field_names) != len(set(field_names)):
            raise QualificationError("named roster header has duplicate field names")
        missing = [name for name in REQUIRED_COLUMNS if name not in field_names]
        if missing:
            raise QualificationError("named roster header missing required columns: " + ", ".join(missing))
        positions = {name: field_names.index(name) for name in REQUIRED_COLUMNS}
    else:
        field_names = list(REQUIRED_COLUMNS)
        positions = {name: index for index, name in enumerate(REQUIRED_COLUMNS)}
    if not rows:
        raise QualificationError("roster has no data rows")

    ids: list[int] = []
    coordinates: list[tuple[float, float]] = []
    for row_number, row in enumerate(rows, start=2 if header_mode == NAMED_MODE else 1):
        if len(row) <= max(positions.values()):
            raise QualificationError(f"row {row_number} lacks required fields")
        if header_mode == HEADERLESS_MODE and len(row) != 3:
            raise QualificationError(f"headerless row {row_number} must have exactly three fields")
        if header_mode == NAMED_MODE and len(row) != len(field_names):
            raise QualificationError(f"named row {row_number} disagrees with its header width")
        station_id = _integer(row[positions["sensor_id"]], f"row {row_number} sensor_id")
        latitude = _coordinate(row[positions["latitude"]], f"row {row_number} latitude", -90, 90)
        longitude = _coordinate(row[positions["longitude"]], f"row {row_number} longitude", -180, 180)
        ids.append(station_id)
        coordinates.append((latitude, longitude))
    if len(ids) != len(set(ids)):
        raise QualificationError("roster has duplicate sensor IDs")

    counts: dict[tuple[float, float], int] = {}
    for coordinate in coordinates:
        counts[coordinate] = counts.get(coordinate, 0) + 1
    duplicate_groups = sum(count > 1 for count in counts.values())
    duplicate_rows = sum(count for count in counts.values() if count > 1)
    lats, lons = zip(*coordinates)
    return {
        "source_field_names": field_names,
        "rows": len(ids),
        "unique_ids": len(ids),
        "coordinate_rows": len(coordinates),
        "duplicate_coordinate_groups": duplicate_groups,
        "duplicate_coordinate_rows": duplicate_rows,
        "bounds_degrees": {
            "latitude_min": min(lats), "latitude_max": max(lats),
            "longitude_min": min(lons), "longitude_max": max(lons),
        },
        "nominal_distances": nominal_distances(coordinates),
        "metric_units": {
            "rows": "records", "unique_ids": "stations", "coordinate_rows": "records",
            "duplicate_coordinate_groups": "coordinate_groups", "duplicate_coordinate_rows": "records",
            "bounds_degrees": "decimal_degrees",
        },
        "station_ids": ids,
    }


def _response_raw(fetch_path: Path, author: dict[str, object], source_path: str) -> bytes:
    snapshot = strict_json_object(fetch_path.read_bytes(), str(fetch_path))
    try:
        request = snapshot["request"]
        response = snapshot["response"]
        structured = response["structuredContent"]
        content, blob_sha = structured["content"], structured["sha"]
        expected = (author["repository"], author["commit"], source_path)
        actual = (request["repository_full_name"], request["ref"], request["path"])
    except (KeyError, TypeError) as error:
        raise QualificationError(f"malformed pinned fetch snapshot: {fetch_path}") from error
    if snapshot.get("schema") != FETCH_SCHEMA or response.get("isError") is not False:
        raise QualificationError(f"unusable pinned fetch snapshot: {fetch_path}")
    if actual != expected or request.get("encoding") != "utf-8":
        raise QualificationError(f"pinned fetch request disagrees with config: {fetch_path}")
    if not isinstance(content, str) or not isinstance(blob_sha, str):
        raise QualificationError(f"pinned fetch content is malformed: {fetch_path}")
    raw = content.encode("utf-8")
    if git_blob_sha1(raw) != blob_sha:
        raise QualificationError(f"pinned fetch Git blob identity mismatch: {fetch_path}")
    return raw


def _exclusive_bytes(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _load_config(path: Path) -> tuple[dict[str, object], bytes, dict[str, object]]:
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(path, ROOT, head)
    script_raw = committed_bytes(Path(__file__), ROOT, head)
    provenance_raw = committed_bytes(ROOT / "src/autorole/utils/provenance.py", ROOT, head)
    config = yaml.safe_load(raw)
    if not isinstance(config, dict) or config.get("schema") != "autorole.pems-metadata-qualification.v1":
        raise QualificationError("expected PeMS metadata qualification v1 config")
    author = config.get("author_repository")
    analysis = config.get("roster_analysis")
    if not isinstance(author, dict) or not isinstance(analysis, dict):
        raise QualificationError("config lacks author repository or roster analysis")
    allowed = author.get("allowed_files")
    if not isinstance(allowed, list) or not all(isinstance(item, str) for item in allowed):
        raise QualificationError("config allowed_files must be a string list")
    if not set(allowed).issubset(ALLOWED_METADATA) or len(allowed) != len(set(allowed)) or "LICENSE" not in allowed or not set(ROSTER_PATHS).issubset(allowed) or any(
        item.endswith(".csv") and item not in ROSTER_PATHS for item in allowed
    ):
        raise QualificationError("only the two configured sensor-graph CSV rosters may be analyzed")
    if len({Path(item).name for item in allowed}) != len(allowed):
        raise QualificationError("allowed metadata filenames must not collide")
    if tuple(analysis.get("required_columns", ())) != REQUIRED_COLUMNS:
        raise QualificationError("config required columns differ from strict roster contract")
    caps = config.get("resources")
    if not isinstance(caps, dict) or (
        caps.get("analysis_stage_seconds"), caps.get("virtual_memory_mib"), caps.get("numeric_threads"),
        caps.get("nice"), caps.get("io"), caps.get("maximum_output_bytes_per_stage"),
    ) != (25, 1024, 1, 19, "idle", 8 * 1024 * 1024):
        raise QualificationError("resource caps differ from the bounded metadata contract")
    provenance = {
        "commit": head, "git_status": dirty.splitlines(), "config": str(path.resolve().relative_to(ROOT)),
        "config_sha256": _sha256(raw), "module_sha256": {
            "scripts/data/qualify_pems_roster.py": _sha256(script_raw),
            "src/autorole/utils/provenance.py": _sha256(provenance_raw),
            "scripts/data/audit_sensorscope_metadata.py": _sha256(
                committed_bytes(ROOT / "scripts/data/audit_sensorscope_metadata.py", ROOT, head)),
        }, "argv": sys.argv,
    }
    return config, raw, provenance


def _schemas(config: dict[str, object], roster_paths: list[str]) -> dict[str, dict[str, object]]:
    supplied = config.get("roster_schemas")
    if supplied is None:
        return {path: {"header_mode": NAMED_MODE} for path in roster_paths}
    if not isinstance(supplied, dict) or set(supplied) != set(roster_paths):
        raise QualificationError("roster_schemas must map exactly each CSV roster path")
    schemas: dict[str, dict[str, object]] = {}
    for path, details in supplied.items():
        if not isinstance(path, str) or not isinstance(details, dict):
            raise QualificationError("roster_schemas entries must be mapping values")
        if details.get("header_mode") not in (NAMED_MODE, HEADERLESS_MODE):
            raise QualificationError(f"roster schema header_mode invalid for {path}")
        schemas[path] = details
    return schemas


def qualify(config_path: Path, output: Path) -> dict[str, object]:
    """Create one append-only qualification report, retaining only verified metadata."""
    if output.exists():
        raise FileExistsError(f"output already exists; refusing overwrite: {output}")
    output.mkdir(parents=True)
    started = time.monotonic()
    report: dict[str, object] = {"schema": SCHEMA, "complete": False, "rosters": [],
                                 "outcome_values_read": False, "input_bindings": []}
    try:
        config, _config_raw, provenance = _load_config(config_path)
        report["provenance"] = provenance
        report["resource_caps"] = config["resources"]
        resource_caps.establish_resources()
        report["resources"] = resource_caps.resource_gate()
        author = config["author_repository"]
        assert isinstance(author, dict)
        allowed = author["allowed_files"]
        assert isinstance(allowed, list)
        maximum_retained = author.get("maximum_retained_text_bytes_per_file")
        if not isinstance(maximum_retained, int) or isinstance(maximum_retained, bool) or maximum_retained < 1:
            raise QualificationError("maximum retained metadata byte cap is invalid")
        raw_by_path: dict[str, bytes] = {}
        for source_path in allowed:
            assert isinstance(source_path, str)
            fetch_path = ROOT / "outputs/p1r_activity/pems_metadata_qualification_v1/source" / (Path(source_path).name + ".fetch.json")
            raw = _response_raw(fetch_path, author, source_path)
            if len(raw) > maximum_retained:
                raise QualificationError(f"pinned metadata exceeds retained byte cap: {source_path}")
            raw_by_path[source_path] = raw
            report["input_bindings"].append(file_evidence(fetch_path, purpose="pinned_GitHub_metadata_response"))
            _exclusive_bytes(output / "source" / Path(source_path).name, raw)
        roster_paths = [path for path in ROSTER_PATHS if path in allowed]
        schemas = _schemas(config, roster_paths)
        for source_path in roster_paths:
            details = schemas[source_path]
            header_mode = str(details["header_mode"])
            parsed = parse_roster(raw_by_path[source_path], header_mode=header_mode)
            expected_list_path = details.get("station_id_list")
            if expected_list_path is not None:
                if not isinstance(expected_list_path, str) or expected_list_path not in raw_by_path:
                    raise QualificationError(f"station_id_list is not an allowed pinned metadata file: {source_path}")
                check_station_id_order(parsed["station_ids"], raw_by_path[expected_list_path])
            parsed["ordered_station_id_list_verified"] = expected_list_path is not None
            parsed["station_id_list_path"] = expected_list_path
            parsed.pop("station_ids")
            report["rosters"].append({"path": source_path, "header_mode": header_mode,
                                      "outcome_values_read": False, **parsed})
        report["complete"] = True
    except Exception as error:
        report["terminal_error"] = f"{type(error).__name__}: {error}"
    report["elapsed_seconds"] = time.monotonic() - started
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["output_artifacts"] = [file_evidence(path, purpose="verified_pinned_metadata")
                                  for path in sorted((output / "source").glob("*") if (output / "source").is_dir() else [])]
    if len(json.dumps(report).encode("utf-8")) + sum(item["size_bytes"] for item in report["output_artifacts"]) > 8 << 20:
        report.update(complete=False, terminal_error="OutputBudgetExceeded")
    if report["elapsed_seconds"] > 25:
        report.update(complete=False, terminal_error="StageBudgetExceeded")
    write_exclusive_json(output / "result.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = qualify(args.config, args.output)
    print(json.dumps({key: report.get(key) for key in ("complete", "terminal_error", "rosters")}))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
