"""Strict development loader for the Indoor Spatial Patterns source.

The upstream value files are MATLAB v5 containers whose useful variables are
plain double matrices.  Their timestamps are duplicated in small XLSX files
because MATLAB encoded the in-container datetime as an opaque MCOS object.
This module deliberately implements only that narrow, observed schema.  It
does not provide a generic MAT or spreadsheet reader.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path, PurePosixPath
import re
import struct
from typing import BinaryIO, Mapping
from xml.etree import ElementTree
from zipfile import ZipFile
import zlib

import numpy as np

from autorole.data.indoor_spatial_patterns_source import (
    DEFAULT_BOUNDARY,
    DEFAULT_DATA_ROOT,
    CampaignFile,
    TimestampFile,
    load_boundary,
    parse_campaigns,
    parse_timestamp_files,
)


NODE_IDS = tuple(f"T{index:02d}" for index in range(1, 14))
CHANNELS = ("temperature_c", "humidity_percent", "rssi_dbm")
_MAT_NAMES = {
    "temperature_centidegree_c": "tem",
    "humidity_centipercent_rh": "hum",
    "rssi_dbm": "rsi",
}
_MI_INT8 = 1
_MI_INT32 = 5
_MI_UINT32 = 6
_MI_DOUBLE = 9
_MI_MATRIX = 14
_MI_COMPRESSED = 15
_MX_DOUBLE = 6
_XLSX_MEMBERS = {
    "[Content_Types].xml",
    "_rels/.rels",
    "xl/_rels/workbook.xml.rels",
    "xl/sharedStrings.xml",
    "xl/styles.xml",
    "xl/workbook.xml",
    "xl/worksheets/sheet1.xml",
}
_SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_CELL_REF = re.compile(r"A([1-9][0-9]*)")
_EXCEL_UNIX_EPOCH_DAYS = 25569.0
_MICROSECONDS_PER_DAY = 86_400_000_000.0

# Published Table 3 metadata (metres); safe to know before outcome access.
POSITIONS_M = {
    "LAB1": np.asarray(
        [
            (7.21, 0.60), (3.88, 5.88), (5.85, 5.88), (0.60, 0.60),
            (1.92, 1.94), (3.88, 3.91), (1.92, 3.91), (5.85, 3.91),
            (7.21, 7.22), (1.92, 5.88), (0.60, 7.22), (5.85, 1.94),
            (3.88, 1.94),
        ],
        dtype=np.float64,
    ),
    "LAB2": np.asarray(
        [
            (5.70, 7.54), (5.70, 10.17), (3.30, 11.60), (3.30, 9.12),
            (3.30, 6.34), (3.30, 3.86), (3.30, 1.38), (5.70, 4.91),
            (5.70, 2.43), (0.90, 2.43), (0.90, 10.17), (0.90, 4.91),
            (0.90, 7.54),
        ],
        dtype=np.float64,
    ),
}
GATEWAY_POSITIONS_M = {
    "LAB1": np.asarray((1.63, 7.73), dtype=np.float64),
    "LAB2": np.asarray((0.00, 5.93), dtype=np.float64),
}
for _array in (*POSITIONS_M.values(), *GATEWAY_POSITIONS_M.values()):
    _array.setflags(write=False)


@dataclass(frozen=True)
class IndoorSpatialCampaign:
    """One source-native campaign with naive local wall-clock timestamps."""

    campaign_id: str
    location: str
    excel_serial_days: np.ndarray
    local_timestamp_us: np.ndarray
    temperature_c: np.ndarray
    humidity_percent: np.ndarray
    rssi_dbm: np.ndarray
    positions_m: np.ndarray

    def __post_init__(self) -> None:
        rows = self.excel_serial_days.shape
        if len(rows) != 1 or rows[0] < 1 or self.local_timestamp_us.shape != rows:
            raise ValueError("campaign timestamps must be aligned one-dimensional arrays")
        expected = (rows[0], len(NODE_IDS))
        if any(getattr(self, name).shape != expected for name in CHANNELS):
            raise ValueError("campaign values do not align with timestamps and node roster")
        if self.positions_m.shape != (len(NODE_IDS), 2):
            raise ValueError("campaign coordinates do not align with the node roster")
        if np.any(np.diff(self.local_timestamp_us) <= 0):
            raise ValueError("campaign timestamps are not strictly increasing")
        for array in (
            self.excel_serial_days,
            self.local_timestamp_us,
            self.temperature_c,
            self.humidity_percent,
            self.rssi_dbm,
            self.positions_m,
        ):
            array.setflags(write=False)


def _unpack(fmt: str, data: bytes, offset: int = 0) -> tuple[int, ...]:
    try:
        return struct.unpack_from(fmt, data, offset)
    except struct.error as exc:
        raise ValueError("truncated MATLAB element") from exc


def _element(data: bytes, offset: int, endian: str, *, pad: bool = True) -> tuple[int, bytes, int]:
    if offset < 0 or offset + 4 > len(data):
        raise ValueError("truncated MATLAB tag")
    tag = _unpack(f"{endian}I", data, offset)[0]
    small_size = tag >> 16
    if small_size:
        data_type = tag & 0xFFFF
        if small_size > 4 or offset + 8 > len(data):
            raise ValueError("invalid MATLAB small-data element")
        return data_type, data[offset + 4 : offset + 4 + small_size], offset + 8
    if offset + 8 > len(data):
        raise ValueError("truncated MATLAB regular tag")
    data_type, size = _unpack(f"{endian}II", data, offset)
    start = offset + 8
    end = start + size
    if end > len(data):
        raise ValueError("truncated MATLAB payload")
    next_offset = start + ((size + 7) // 8) * 8 if pad else end
    if next_offset > len(data):
        raise ValueError("truncated MATLAB padding")
    return data_type, data[start:end], next_offset


def _matrix(payload: bytes, endian: str) -> tuple[str, np.ndarray] | None:
    data_type, flags_data, offset = _element(payload, 0, endian)
    if data_type != _MI_UINT32 or len(flags_data) != 8:
        raise ValueError("MATLAB matrix lacks canonical array flags")
    flags = _unpack(f"{endian}II", flags_data)
    if (flags[0] & 0xFF) != _MX_DOUBLE:
        return None  # Known MCOS datetime payloads are intentionally opaque.
    if flags[0] & 0x0800:
        raise ValueError("complex MATLAB values are unsupported")

    data_type, dimensions_data, offset = _element(payload, offset, endian)
    if data_type != _MI_INT32 or len(dimensions_data) == 0 or len(dimensions_data) % 4:
        raise ValueError("MATLAB matrix has invalid dimensions")
    dimensions = _unpack(f"{endian}{len(dimensions_data) // 4}i", dimensions_data)
    data_type, name_data, offset = _element(payload, offset, endian)
    if data_type != _MI_INT8:
        raise ValueError("MATLAB matrix has invalid name encoding")
    try:
        name = name_data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("MATLAB matrix name is not ASCII") from exc
    if name not in _MAT_NAMES.values():
        raise ValueError(f"unexpected dense MATLAB variable: {name}")
    if dimensions[1:] != (len(NODE_IDS),) or dimensions[0] < 1:
        raise ValueError(f"unexpected shape for MATLAB variable {name}: {dimensions}")

    data_type, values_data, _ = _element(payload, offset, endian)
    count = math.prod(dimensions)
    if data_type != _MI_DOUBLE or len(values_data) != count * 8:
        raise ValueError(f"MATLAB variable {name} is not a dense double matrix")
    values = np.frombuffer(values_data, dtype=np.dtype(f"{endian}f8"), count=count)
    values = values.reshape(dimensions, order="F").astype(np.float64, copy=False)
    values.setflags(write=False)
    return name, values


def read_mat_v5_values(path: str | Path) -> dict[str, np.ndarray]:
    """Read only the observed ``tem/hum/rsi`` dense-double MAT-v5 schema."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"unsafe or missing MATLAB source: {source}")
    data = source.read_bytes()
    if len(data) < 128 or not data.startswith(b"MATLAB 5.0 MAT-file"):
        raise ValueError("source is not a MATLAB v5 file")
    indicator = data[126:128]
    if indicator == b"IM":
        endian = "<"
    elif indicator == b"MI":
        endian = ">"
    else:
        raise ValueError("MATLAB endian indicator is invalid")

    found: dict[str, np.ndarray] = {}
    offset = 128
    while offset < len(data):
        data_type, payload, offset = _element(data, offset, endian, pad=False)
        if data_type == _MI_COMPRESSED:
            try:
                nested = zlib.decompress(payload)
            except zlib.error as exc:
                raise ValueError("invalid compressed MATLAB element") from exc
            nested_type, nested_payload, nested_end = _element(nested, 0, endian)
            if nested_type != _MI_MATRIX or nested_end != len(nested):
                raise ValueError("compressed MATLAB element is not one canonical matrix")
            parsed = _matrix(nested_payload, endian)
        else:
            raise ValueError(f"unsupported top-level MATLAB element type: {data_type}")
        if parsed is None:
            continue
        name, values = parsed
        if name in found:
            raise ValueError(f"duplicate MATLAB variable: {name}")
        found[name] = values
    if set(found) != set(_MAT_NAMES.values()):
        raise ValueError(f"MATLAB source variables changed: {sorted(found)}")
    return {public: found[source_name] for public, source_name in _MAT_NAMES.items()}


def _safe_xlsx(archive: ZipFile) -> None:
    infos = archive.infolist()
    names = [row.filename for row in infos]
    if len(names) != len(set(names)) or set(names) != _XLSX_MEMBERS:
        raise ValueError("timestamp workbook member roster changed")
    for row in infos:
        path = PurePosixPath(row.filename)
        mode = (row.external_attr >> 16) & 0o170000
        if path.is_absolute() or ".." in path.parts or mode == 0o120000:
            raise ValueError("timestamp workbook contains an unsafe member")


def _single_shared_string(archive: ZipFile) -> None:
    root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    values = [node.text or "" for node in root.iter(f"{_SHEET_NS}t")]
    if values != ["tin"]:
        raise ValueError("timestamp workbook header changed")


def _workbook_schema(archive: ZipFile) -> None:
    workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    sheets = list(workbook.iter(f"{_SHEET_NS}sheet"))
    relation = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    if len(sheets) != 1 or sheets[0].attrib != {"name": "Sheet1", "sheetId": "1", relation: "rId2"}:
        raise ValueError("timestamp workbook sheet identity changed")


def read_xlsx_time_serials(path: str | Path, *, expected_rows: int | None = None) -> np.ndarray:
    """Read the exact one-column ``tin`` workbook as Excel serial days."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"unsafe or missing timestamp source: {source}")
    with ZipFile(source) as archive:
        _safe_xlsx(archive)
        _single_shared_string(archive)
        _workbook_schema(archive)
        values: list[float] = []
        dimension: str | None = None
        with archive.open("xl/worksheets/sheet1.xml") as stream:
            for event, element in ElementTree.iterparse(stream, events=("start", "end")):
                if event == "start" and element.tag == f"{_SHEET_NS}dimension":
                    dimension = element.attrib.get("ref")
                if event != "end" or element.tag != f"{_SHEET_NS}row":
                    continue
                row_number = len(values) + 1
                if element.attrib != {"r": str(row_number)}:
                    raise ValueError("timestamp workbook row order changed")
                cells = list(element)
                if len(cells) != 1 or cells[0].tag != f"{_SHEET_NS}c":
                    raise ValueError("timestamp workbook is not exactly one column")
                cell = cells[0]
                match = _CELL_REF.fullmatch(cell.attrib.get("r", ""))
                value_nodes = cell.findall(f"{_SHEET_NS}v")
                if match is None or int(match.group(1)) != row_number or len(value_nodes) != 1:
                    raise ValueError("timestamp workbook cell identity changed")
                raw = value_nodes[0].text
                if row_number == 1:
                    if cell.attrib.get("t") != "s" or raw != "0":
                        raise ValueError("timestamp workbook lacks the tin header")
                    values.append(float("nan"))
                else:
                    if cell.attrib.get("t") is not None or cell.find(f"{_SHEET_NS}f") is not None:
                        raise ValueError("timestamp workbook contains a nonliteral value")
                    try:
                        parsed = float(str(raw))
                    except ValueError as exc:
                        raise ValueError("timestamp workbook contains a nonnumeric value") from exc
                    if not math.isfinite(parsed):
                        raise ValueError("timestamp workbook contains a nonfinite value")
                    values.append(parsed)
                element.clear()
    serials = np.asarray(values[1:], dtype=np.float64)
    if expected_rows is not None and serials.size != expected_rows:
        raise ValueError("timestamp and value row counts differ")
    if dimension != f"A1:A{serials.size + 1}":
        raise ValueError("timestamp workbook dimension does not match its rows")
    if serials.size < 1 or np.any(np.diff(serials) <= 0):
        raise ValueError("timestamp serials are not strictly increasing")
    serials.setflags(write=False)
    return serials


def excel_serials_to_local_us(serials: np.ndarray) -> np.ndarray:
    """Convert naive Excel wall-clock days to microseconds at the Unix epoch."""

    if serials.ndim != 1 or not np.all(np.isfinite(serials)):
        raise ValueError("Excel serials must be a finite one-dimensional array")
    converted = np.rint((serials - _EXCEL_UNIX_EPOCH_DAYS) * _MICROSECONDS_PER_DAY)
    if np.any(converted < np.iinfo(np.int64).min) or np.any(converted > np.iinfo(np.int64).max):
        raise ValueError("Excel serial timestamp is outside int64 microsecond range")
    result = converted.astype(np.int64)
    if np.any(np.diff(result) <= 0):
        raise ValueError("converted timestamps are not strictly increasing")
    result.setflags(write=False)
    return result


def source_units_to_physical(values: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Convert the observed MAT centi-units while leaving RSSI in dBm."""

    if set(values) != set(_MAT_NAMES):
        raise ValueError("source-unit channel roster changed")
    shape = values["temperature_centidegree_c"].shape
    if len(shape) != 2 or any(array.shape != shape for array in values.values()):
        raise ValueError("source-unit channel shapes differ")
    converted = {
        "temperature_c": np.asarray(values["temperature_centidegree_c"], dtype=np.float64) / 100.0,
        "humidity_percent": np.asarray(values["humidity_centipercent_rh"], dtype=np.float64) / 100.0,
        "rssi_dbm": np.asarray(values["rssi_dbm"], dtype=np.float64),
    }
    for array in converted.values():
        array.setflags(write=False)
    return converted


def _verified_file(root: Path, artifact: CampaignFile | TimestampFile) -> Path:
    relative = PurePosixPath(str(artifact.destination))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe frozen source destination")
    if root.is_symlink():
        raise ValueError("source root may not be a symlink")
    base = root.resolve()
    target = base / relative
    try:
        target.resolve().relative_to(base)
    except ValueError as exc:
        raise ValueError("frozen source destination escapes its root") from exc
    if target.is_symlink() or not target.is_file() or target.stat().st_size != artifact.size:
        raise ValueError(f"source artifact is missing or has the wrong size: {artifact.id}")
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != artifact.sha256:
        raise ValueError(f"source artifact hash changed: {artifact.id}")
    return target


def load_development_campaign(
    campaign_id: str,
    *,
    root: str | Path = DEFAULT_DATA_ROOT,
    boundary_path: str | Path = DEFAULT_BOUNDARY,
) -> IndoorSpatialCampaign:
    """Load Sample00 or Sample01 only; held and excluded IDs fail closed."""

    boundary = load_boundary(boundary_path)
    campaigns = {row.id: row for row in parse_campaigns(boundary)}
    times = {row.campaign: row for row in parse_timestamp_files(boundary)}
    if campaign_id not in {"Sample00", "Sample01"}:
        raise ValueError("only frozen development campaigns may be loaded")
    campaign = campaigns[campaign_id]
    timestamp = times[campaign_id]
    source_root = Path(root)
    values = read_mat_v5_values(_verified_file(source_root, campaign))
    shape = values["temperature_centidegree_c"].shape
    serials = read_xlsx_time_serials(
        _verified_file(source_root, timestamp), expected_rows=shape[0]
    )
    physical = source_units_to_physical(values)
    return IndoorSpatialCampaign(
        campaign_id=campaign.id,
        location=campaign.location,
        excel_serial_days=serials,
        local_timestamp_us=excel_serials_to_local_us(serials),
        temperature_c=physical["temperature_c"],
        humidity_percent=physical["humidity_percent"],
        rssi_dbm=physical["rssi_dbm"],
        positions_m=POSITIONS_M[campaign.location],
    )


__all__ = [
    "CHANNELS",
    "GATEWAY_POSITIONS_M",
    "IndoorSpatialCampaign",
    "NODE_IDS",
    "POSITIONS_M",
    "excel_serials_to_local_us",
    "load_development_campaign",
    "read_mat_v5_values",
    "read_xlsx_time_serials",
    "source_units_to_physical",
]
