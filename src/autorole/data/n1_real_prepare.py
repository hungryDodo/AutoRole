"""Fail-closed real-source planning for the N1 Indoor/Intel prepared-v2 child.

This module performs only source identity, schema, and structural-metadata work.
Numeric sensor values and Indoor labels are parsed exclusively by the sequential
post-split reader; dry planning never calls that reader.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import unicodedata
from typing import Any, Final

import numpy as np

from autorole.data.n1_anchor_manifests import (
    INTEL_COORDINATE_ARRAY_SHA256,
    INTEL_COORDINATES,
)
from autorole.data.n1_indoor_prepared_v2 import (
    HEADER_LINE_BYTES_SHA256,
    RAW_RELATIVE_PATH,
    IndoorMetadataRow,
    build_indoor_preparation_plan,
)
from autorole.data.n1_intel_prepared_v2 import IntelMetadataRow, build_intel_preparation_plan
from autorole.data.n1_prepared_v2 import (
    GroupPlan,
    PlannedRow,
    PreparationPlan,
    canonical_sha256,
    validate_preparation_plan,
)
from autorole.data.n1_real_sources import (
    MAX_RESIDENT_PAYLOAD_BYTES,
    BoundRawRoster,
    BoundRawSource,
    RawLine,
    validate_gzip_mirror,
)
from autorole.data.paths import resolve_data_root
from autorole.experiment import n1_indoor_intel_prepared_v2_contract as _frozen_contract


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
CANONICAL_PREPARED_PARENT: Final[Path] = PROJECT_ROOT / "data" / "processed" / "official_v2"
INDOOR_COLUMNS: Final[tuple[str, ...]] = (
    "Unnamed: 0", "Sensor_ID", "CO2_Room", "CO_Room", "H2_Room", "Humidity_Room",
    "PM05_Room", "PM100_Room", "PM10_Room", "PM25_Room", "PM40_Room",
    "PM_Room_Typical_Size", "PM_Total_Room", "Temperature_Room", "UV_Room", "VOC_Room",
    "VOC_Room_RAW", "scenario_label", "experiment_number", "progress_label", "anomaly_label",
    "ternary_label", "fire_label", "fire_label_control",
)
INDOOR_CHANNELS: Final[tuple[str, ...]] = (
    "CO_Room", "H2_Room", "PM05_Room", "PM10_Room", "VOC_Room_RAW",
)
INTEL_PATHS: Final[tuple[str, ...]] = (
    "data.txt.gz", "data.txt", "mote_locs.txt", "connectivity.txt",
)
MAX_IN_MEMORY_METADATA_ROWS: Final[int] = 65_536
SOURCE_STAT_ROLE: Final[str] = "diagnostic_same_held_descriptor_session_not_portable_identity"


def _keys(value: object, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} schema changed")
    return value


def _restore_plan(value: dict[str, Any]) -> PreparationPlan:
    _keys(value, {
        "schema", "contract_id", "contract_raw_sha256", "contract_semantic_sha256", "split_seed",
        "dataset_id", "channel_count", "node_ids", "groups", "graph_manifest", "source_structure",
        "dropped_tail_step_count", "dropped_tail_metadata", "test_payload_policy", "plan_sha256",
    }, "prepared-v2 plan")
    groups: list[GroupPlan] = []
    for item in value["groups"] if isinstance(value["groups"], list) else ():
        row = _keys(item, {
            "group_id", "reset_id", "split", "segment_ordinal", "block_ordinal", "acquisition_id",
            "timestamps_us", "step_ids", "rows", "window_starts",
        }, "prepared-v2 group")
        if not isinstance(row["rows"], list):
            raise ValueError("prepared-v2 planned rows must be a list")
        planned = tuple(PlannedRow(**_keys(member, {"row_id", "time_index", "node_index"}, "planned row"))
                        for member in row["rows"])
        groups.append(GroupPlan(
            row["group_id"], row["reset_id"], row["split"], row["segment_ordinal"],
            row["block_ordinal"], row["acquisition_id"], tuple(row["timestamps_us"]),
            tuple(row["step_ids"]) if isinstance(row["step_ids"], list) else row["step_ids"],
            planned, tuple(row["window_starts"]),
        ))
    return validate_preparation_plan(PreparationPlan(
        value["dataset_id"], value["channel_count"], tuple(value["node_ids"]), tuple(groups),
        value["graph_manifest"], value["source_structure"], value["dropped_tail_step_count"],
        tuple(value["dropped_tail_metadata"]), value,
    ))


def _publication_source_identities(roster: BoundRawRoster) -> list[dict[str, Any]]:
    return [{**item, "device_inode_role": SOURCE_STAT_ROLE} for item in roster.identity_manifest()]


def _validate_publication_sources(
    value: list[Any], plan: PreparationPlan, roster: BoundRawRoster,
) -> None:
    if type(roster) is not BoundRawRoster:
        raise ValueError("publication requires an exact held BoundRawRoster capability")
    anchor = next(item for item in _frozen_contract.load_contract()["anchors"]
                  if item["dataset_id"] == plan.dataset_id)
    canonical_root = resolve_data_root().resolve() / anchor["raw_root_name"]
    frozen_paths = [item["relative_path"] for item in anchor["raw_files"]]
    if roster.root.resolve() != canonical_root or list(roster.sources) != frozen_paths:
        raise ValueError("trusted source roster is not rooted at the canonical configured dataset")
    roster.verify()
    observed = _publication_source_identities(roster)
    if value != observed:
        raise ValueError("publication source identity/stat differs from held descriptors")
    for row, frozen in zip(observed, anchor["raw_files"], strict=True):
        if row["relative_path"] != frozen["relative_path"] or row["actual_sha256"] != frozen["sha256"]:
            raise ValueError("trusted source differs from the code-bound whole-source hash")


@dataclass(frozen=True)
class MetadataAccess:
    row_id: str
    fields: tuple[str, ...]
    phase: str = "pre_split_structural_metadata_only"


@dataclass(frozen=True)
class ParsedSourcePlan:
    plan: PreparationPlan
    metadata_access_log: tuple[MetadataAccess, ...]
    source_evidence: Mapping[str, Any]


def _contract_anchor(dataset_id: str) -> Mapping[str, Any]:
    contract = _frozen_contract.load_contract()
    anchors = contract["anchors"]
    matches = [anchor for anchor in anchors if anchor["dataset_id"] == dataset_id]
    if len(matches) != 1:
        raise ValueError("dataset must be exactly indoor_fire or intel_lab")
    return matches[0]


def _nfc_text(raw: bytes, label: str) -> str:
    try:
        value = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{label} must be UTF-8") from error
    if not value or "\x00" in value or unicodedata.normalize("NFC", value) != value:
        raise ValueError(f"{label} must be non-empty NUL-free NFC text")
    return value


def _timestamp_us(value: str, *, intel: bool) -> int:
    try:
        if intel:
            parsed = datetime.strptime(value, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        else:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
                raise ValueError("not exact UTC")
            parsed = parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as error:
        raise ValueError("source timestamp does not match the frozen UTC format") from error
    delta = parsed - datetime(1970, 1, 1, tzinfo=timezone.utc)
    result = (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds
    if result < 0:
        raise ValueError("source timestamp must be at or after the Unix epoch")
    return result


def _csv_fields(raw: bytes) -> tuple[bytes, ...]:
    """Split one complete single-record CSV line without decoding payload fields."""

    body = raw[:-2] if raw.endswith(b"\r\n") else raw[:-1]
    fields: list[bytes] = []
    field = bytearray()
    quoted = False
    index = 0
    while index < len(body):
        byte = body[index]
        if quoted:
            if byte == 34:
                if index + 1 < len(body) and body[index + 1] == 34:
                    field.append(34)
                    index += 1
                else:
                    quoted = False
            else:
                field.append(byte)
        elif byte == 44:
            fields.append(bytes(field)); field.clear()
        elif byte == 34 and not field:
            quoted = True
        elif byte == 34:
            raise ValueError("Indoor CSV has a quote inside an unquoted field")
        else:
            field.append(byte)
        index += 1
    if quoted:
        raise ValueError("Indoor CSV uses a truncated or multi-line quoted record")
    fields.append(bytes(field))
    return tuple(fields)


def _indoor_field_indices(header: RawLine) -> dict[str, int]:
    if header.sha256 != HEADER_LINE_BYTES_SHA256:
        raise ValueError("Indoor header bytes do not match the frozen SHA-256")
    fields = list(_csv_fields(header.data))
    if fields and fields[0].startswith(b"\xef\xbb\xbf"):
        fields[0] = fields[0][3:]
    names = tuple("Unnamed: 0" if index == 0 and value == b"" else _nfc_text(value, "header")
                  for index, value in enumerate(fields))
    if names != INDOOR_COLUMNS or len(set(names)) != len(names):
        raise ValueError("Indoor header schema or ordering changed")
    return {name: index for index, name in enumerate(names)}


def parse_indoor_metadata(source: BoundRawSource) -> ParsedSourcePlan:
    """Parse only timestamp/acquisition/node fields and seal the reviewed plan."""

    anchor = _contract_anchor("indoor_fire")
    if source.relative_path != RAW_RELATIVE_PATH:
        raise ValueError("Indoor parser requires the frozen raw relative path")
    iterator = iter(source.iter_lines())
    try:
        header = next(iterator)
    except StopIteration as error:
        raise ValueError("Indoor source is empty") from error
    indices = _indoor_field_indices(header)
    rows: list[IndoorMetadataRow] = []
    access: list[MetadataAccess] = []
    previous_timestamp: int | None = None
    timestamp_acquisition: str | None = None
    for physical in iterator:
        fields = _csv_fields(physical.data)
        if len(fields) != len(INDOOR_COLUMNS):
            raise ValueError(f"Indoor row {physical.line_number} has the wrong column count")
        timestamp = _timestamp_us(_nfc_text(fields[indices["Unnamed: 0"]], "Indoor timestamp"), intel=False)
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise ValueError("Indoor source timestamps must be nondecreasing before node canonicalization")
        node = _nfc_text(fields[indices["Sensor_ID"]], "Indoor node")
        acquisition = _nfc_text(fields[indices["experiment_number"]], "Indoor acquisition")
        if previous_timestamp == timestamp and acquisition != timestamp_acquisition:
            raise ValueError(
                "frozen Indoor global-timestamp rule is incompatible with an acquisition-first boundary"
            )
        if previous_timestamp != timestamp:
            timestamp_acquisition = acquisition
        rows.append(IndoorMetadataRow(physical.row_id, timestamp, acquisition, node))
        access.append(MetadataAccess(
            physical.row_id, ("Unnamed: 0", "Sensor_ID", "experiment_number"),
        ))
        previous_timestamp = timestamp
    # The pinned source does not order native sensors within one timestamp.  The
    # reviewed planner's canonical input is timestamp then lexicographic node;
    # this metadata-only sort neither parses nor consults payload/outcome fields.
    rows.sort(key=lambda row: (row.timestamp_us, row.node_id))
    plan = build_indoor_preparation_plan(
        tuple(rows), header_line_sha256=header.sha256, raw_relative_path=source.relative_path,
    )
    source.verify_named_identity()
    return ParsedSourcePlan(plan, tuple(access), {
        "schema": "autorole.n1.real-source-evidence.v1",
        "dataset_id": "indoor_fire",
        "source_identities": [asdict(source.identity)],
        "header_sha256": header.sha256,
        "metadata_fields": list(access[0].fields) if access else [],
        "payload_fields_semantically_accessed": [],
        "contract_anchor": canonical_sha256(anchor),
    })


def _exact_decimal(raw: bytes, label: str, minimum: int = 0) -> int:
    if not raw or any(byte < 48 or byte > 57 for byte in raw):
        raise ValueError(f"{label} must be canonical unsigned decimal")
    if len(raw) > 1 and raw[0] == 48:
        raise ValueError(f"{label} cannot contain leading zeroes")
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{label} is below its frozen minimum")
    return value


def validate_intel_coordinates(source: BoundRawSource) -> dict[str, Any]:
    _contract_anchor("intel_lab")
    if source.relative_path != "mote_locs.txt":
        raise ValueError("Intel coordinate parser requires mote_locs.txt")
    coordinates: list[tuple[float, float]] = []
    for expected, line in enumerate(source.iter_lines(), 1):
        fields = line.data[:-1].split()
        if len(fields) != 3 or _exact_decimal(fields[0], "Intel coordinate node", 1) != expected:
            raise ValueError("Intel coordinate roster must be exact ascending 1 through 54")
        try:
            pair = float(fields[1]), float(fields[2])
        except ValueError as error:
            raise ValueError("Intel coordinates must be numeric") from error
        if not all(math.isfinite(value) for value in pair):
            raise ValueError("Intel coordinates must be finite")
        coordinates.append(pair)
    array = np.asarray(coordinates, dtype=np.float32)
    if tuple(coordinates) != INTEL_COORDINATES or array.shape != (54, 2):
        raise ValueError("Intel coordinates differ from the frozen official roster")
    if sha256(np.ascontiguousarray(array).tobytes()).hexdigest() != INTEL_COORDINATE_ARRAY_SHA256:
        raise ValueError("Intel coordinate float32 byte identity changed")
    return {"row_count": 54, "coordinate_array_float32_sha256": INTEL_COORDINATE_ARRAY_SHA256}


def parse_intel_metadata(source: BoundRawSource) -> ParsedSourcePlan:
    """Parse date/time/epoch/mote only; four sensor fields remain opaque bytes."""

    anchor = _contract_anchor("intel_lab")
    if source.relative_path != "data.txt":
        raise ValueError("Intel parser requires the frozen data.txt path")
    rows: list[IntelMetadataRow] = []
    access: list[MetadataAccess] = []
    incomplete_count = 0
    incomplete_digest = sha256()
    invalid_metadata_count = 0
    invalid_metadata_digest = sha256()
    epoch_timestamps: dict[int, int] = {}
    epoch_motes: set[tuple[int, int]] = set()
    for physical in source.iter_lines():
        fields = physical.data[:-1].split()
        if len(fields) < 8:
            # The official source uses omitted whitespace fields for missing
            # channels.  Such a row cannot satisfy the frozen all-four-channel
            # retain rule; reject it structurally without parsing any value.
            if len(fields) < 3:
                raise ValueError(f"Intel row {physical.line_number} lacks structural metadata")
            incomplete_count += 1
            incomplete_digest.update(physical.row_id.encode()); incomplete_digest.update(b"\0")
            continue
        if len(fields) > 8:
            raise ValueError(f"Intel row {physical.line_number} has extra fields")
        try:
            timestamp_text = _nfc_text(fields[0] + b" " + fields[1], "Intel timestamp")
            epoch = _exact_decimal(fields[2], "Intel epoch")
            mote = _exact_decimal(fields[3], "Intel mote", 1)
            if mote > 54:
                raise ValueError("Intel mote is outside the official coordinate roster")
            timestamp = _timestamp_us(timestamp_text, intel=True)
        except ValueError:
            invalid_metadata_count += 1
            invalid_metadata_digest.update(physical.row_id.encode()); invalid_metadata_digest.update(b"\0")
            continue
        prior_timestamp = epoch_timestamps.get(epoch)
        if prior_timestamp is not None and prior_timestamp != timestamp:
            raise ValueError(
                "frozen Intel epoch aggregation is incompatible with multiple timestamps per integer epoch"
            )
        cell = (epoch, mote)
        if cell in epoch_motes:
            raise ValueError("duplicate Intel epoch/mote cell")
        epoch_timestamps.setdefault(epoch, timestamp); epoch_motes.add(cell)
        if len(rows) >= MAX_IN_MEMORY_METADATA_ROWS:
            raise ValueError(
                "Intel metadata exceeds the bounded in-memory engine; a preregistered streaming plan is required"
            )
        rows.append(IntelMetadataRow(physical.row_id, epoch, timestamp, mote))
        access.append(MetadataAccess(physical.row_id, ("date", "time", "epoch", "moteid")))
    # Official data.txt is physically mote-major.  The frozen protocol defines
    # epoch-first aggregation and explicitly ignores raw row order, so supply
    # the reviewed engine its canonical integer-epoch then mote ordering.
    rows.sort(key=lambda row: (row.epoch, row.mote_id))
    plan = build_intel_preparation_plan(tuple(rows))
    source.verify_named_identity()
    return ParsedSourcePlan(plan, tuple(access), {
        "schema": "autorole.n1.real-source-evidence.v1",
        "dataset_id": "intel_lab",
        "source_identities": [asdict(source.identity)],
        "header_sha256": None,
        "metadata_fields": list(access[0].fields) if access else [],
        "payload_fields_semantically_accessed": [],
        "structurally_incomplete_payload_rows_dropped": incomplete_count,
        "structurally_incomplete_row_ids_sha256": incomplete_digest.hexdigest(),
        "invalid_structural_metadata_rows_dropped": invalid_metadata_count,
        "invalid_structural_metadata_row_ids_sha256": invalid_metadata_digest.hexdigest(),
        "contract_anchor": canonical_sha256(anchor),
    })


class SequentialRawPayloadReader:
    """Permit exactly the reviewed engine's non-test post-split access sequence."""

    def __init__(self, source: BoundRawSource, plan: PreparationPlan) -> None:
        _frozen_contract.load_contract(); validate_preparation_plan(plan)
        self.source, self.plan = source, plan
        self.calls: list[tuple[str, str, str, str]] = []
        self._expected = iter(
            (row, group, kind)
            for group in plan.groups if group.split != "test"
            for row in group.rows
            for kind in (("values", "label") if plan.dataset_id == "indoor_fire" else ("values",))
        )
        self._cached: tuple[str, tuple[bytes, ...]] | None = None

    def _next(self, row_id: str, split: str, purpose: str, kind: str) -> tuple[bytes, ...]:
        try:
            row, group, expected_kind = next(self._expected)
        except StopIteration as error:
            raise ValueError("payload reader received an extra access") from error
        expected_purpose = "prepared_v2_observable_payload" if kind == "values" else "post_split_label_attachment"
        if (row.row_id, group.split, expected_kind, expected_purpose) != (row_id, split, kind, purpose):
            raise ValueError("payload access differs from the sealed non-test plan sequence")
        if split == "test":
            raise ValueError("sealed test payload access is forbidden")
        if kind == "label" and self._cached is not None and self._cached[0] == row_id:
            fields = self._cached[1]
        else:
            fields = self._parse_and_bind(row_id, group, row.time_index, row.node_index)
            self._cached = (row_id, fields) if self.plan.dataset_id == "indoor_fire" else None
        self.calls.append((row_id, split, kind, purpose))
        return fields

    def _parse_and_bind(self, row_id: str, group: Any, time_index: int, node_index: int) -> tuple[bytes, ...]:
        data = self.source.read_row(row_id)
        if self.plan.dataset_id == "indoor_fire":
            fields = _csv_fields(data)
            indices = {name: index for index, name in enumerate(INDOOR_COLUMNS)}
            timestamp = _timestamp_us(_nfc_text(fields[indices["Unnamed: 0"]], "Indoor timestamp"), intel=False)
            node = _nfc_text(fields[indices["Sensor_ID"]], "Indoor node")
            acquisition = _nfc_text(fields[indices["experiment_number"]], "Indoor acquisition")
            if (timestamp, node, acquisition) != (
                group.timestamps_us[time_index], self.plan.node_ids[node_index], group.acquisition_id,
            ):
                raise ValueError("Indoor payload row structural identity changed")
        else:
            fields = tuple(data[:-1].split())
            if len(fields) != 8:
                raise ValueError("Intel payload row schema changed")
            timestamp = _timestamp_us(_nfc_text(fields[0] + b" " + fields[1], "Intel timestamp"), intel=True)
            if (timestamp, _exact_decimal(fields[2], "Intel epoch"), _exact_decimal(fields[3], "Intel mote", 1)) != (
                group.timestamps_us[time_index], group.step_ids[time_index], int(self.plan.node_ids[node_index]),
            ):
                raise ValueError("Intel payload row structural identity changed")
        return tuple(fields)

    def read_values(self, row_id: str, *, split: str, purpose: str) -> Sequence[object]:
        fields = self._next(row_id, split, purpose, "values")
        indices = ((3, 4, 6, 8, 16) if self.plan.dataset_id == "indoor_fire" else (4, 5, 6, 7))
        values: list[float] = []
        for index in indices:
            try:
                value = float(fields[index])
            except (ValueError, OverflowError) as error:
                raise ValueError("post-split sensor payload must be numeric") from error
            if not math.isfinite(value) or abs(value) > float(np.finfo(np.float32).max):
                raise ValueError("post-split sensor payload must be finite float32")
            values.append(value)
        return tuple(values)

    def read_label(self, row_id: str, *, split: str, purpose: str) -> object:
        fields = self._next(row_id, split, purpose, "label")
        label = _nfc_text(fields[22], "Indoor fire label")
        try:
            scalar = json.loads(label)
        except json.JSONDecodeError:
            scalar = label
        if scalar is None or isinstance(scalar, (bool, list, dict)):
            raise ValueError("Indoor fire label must be a non-boolean JSON scalar")
        return scalar

    def assert_complete(self) -> None:
        try:
            next(self._expected)
        except StopIteration:
            self.source.verify_named_identity(); return
        raise ValueError("payload reader did not complete the sealed non-test access sequence")


def sealed_test_rows(source: BoundRawSource, plan: PreparationPlan) -> tuple[tuple[str, bytes], ...]:
    """Copy test-member raw records after split without decoding payload or outcome bytes."""

    _frozen_contract.load_contract(); validate_preparation_plan(plan)
    selected: list[tuple[str, bytes]] = []
    resident = 0
    for group in plan.groups:
        if group.split != "test":
            continue
        for row in group.rows:
            data = source.read_row(row.row_id)
            resident += len(data)
            if resident > MAX_RESIDENT_PAYLOAD_BYTES:
                raise ValueError("sealed test bytes exceed the frozen resident payload bound")
            selected.append((row.row_id, data))
    source.verify_named_identity()
    return tuple(selected)


def _plan_summary(parsed: ParsedSourcePlan, output: Path, mirror: Mapping[str, Any] | None) -> dict[str, Any]:
    plan = parsed.plan
    groups = [{
        "group_id": group.group_id, "split": group.split,
        "timestamp_count": len(group.timestamps_us), "row_count": len(group.rows),
        "window_count": len(group.window_starts),
        "timestamps_sha256": canonical_sha256(list(group.timestamps_us)),
        "rows_sha256": canonical_sha256([row.__dict__ for row in group.rows]),
    } for group in plan.groups]
    report: dict[str, Any] = {
        "schema": "autorole.n1.real-prepare-dry-plan.v1", "mode": "dry_run_read_only",
        "dataset_id": plan.dataset_id, "execute_authorized": False, "writes_performed": False,
        "contract_raw_sha256": _frozen_contract.EXPECTED_CONFIG_RAW_SHA256,
        "contract_semantic_sha256": _frozen_contract.EXPECTED_CONFIG_SEMANTIC_SHA256,
        "source_evidence": dict(parsed.source_evidence), "gzip_mirror": dict(mirror) if mirror else None,
        "plan_sha256": plan.plan_manifest["plan_sha256"], "groups": groups,
        "split_group_counts": {name: sum(group.split == name for group in plan.groups)
                               for name in ("train", "val", "test")},
        "metadata_access_count": len(parsed.metadata_access_log),
        "metadata_access_sha256": canonical_sha256([asdict(row) for row in parsed.metadata_access_log]),
        "payload_access_count": 0, "test_payload_access_count": 0,
        "candidate_output_directory": str(output),
        "residual_gate": "independent_review_then_contract_execution_authority_required",
    }
    report["report_sha256"] = canonical_sha256(report)
    return report


def build_real_dry_plan(dataset_id: str, *, data_root: Path | None = None) -> dict[str, Any]:
    """Validate real identities and return the exact no-write plan report."""

    anchor = _contract_anchor(dataset_id)
    configured = resolve_data_root().resolve()
    if data_root is not None and Path(data_root).resolve() != configured:
        raise ValueError("real preparation accepts only the configured canonical data root")
    raw_root = configured / anchor["raw_root_name"]
    entries = anchor["raw_files"]
    with BoundRawRoster(raw_root, entries) as roster:
        mirror: Mapping[str, Any] | None = None
        if dataset_id == "indoor_fire":
            parsed = parse_indoor_metadata(roster[RAW_RELATIVE_PATH])
        else:
            mirror = validate_gzip_mirror(roster["data.txt.gz"], roster["data.txt"])
            coordinates = validate_intel_coordinates(roster["mote_locs.txt"])
            parsed = parse_intel_metadata(roster["data.txt"])
            parsed = ParsedSourcePlan(parsed.plan, parsed.metadata_access_log, {
                **parsed.source_evidence, "source_identities": roster.identity_manifest(),
                "coordinate_validation": coordinates,
                "connectivity_policy": "identity_bound_not_used_by_coordinate_k4_graph",
            })
        roster.verify()
        frozen_base = PROJECT_ROOT / "data" / anchor["prepared_v2"]["relative_root"]
        leaf = f"prepared-v2.{parsed.plan.plan_manifest['plan_sha256']}"
        return _plan_summary(parsed, frozen_base / leaf, mirror)


__all__ = [
    "CANONICAL_PREPARED_PARENT", "INDOOR_CHANNELS", "INDOOR_COLUMNS", "INTEL_PATHS",
    "MetadataAccess", "ParsedSourcePlan", "SequentialRawPayloadReader", "build_real_dry_plan",
    "parse_indoor_metadata", "parse_intel_metadata", "sealed_test_rows", "validate_intel_coordinates",
]
