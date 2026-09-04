from __future__ import annotations

import struct
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_loader import (
    GATEWAY_POSITIONS_M,
    NODE_IDS,
    POSITIONS_M,
    excel_serials_to_local_us,
    read_mat_v5_values,
    read_xlsx_time_serials,
    source_units_to_physical,
)


NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def _tag(data_type: int, payload: bytes) -> bytes:
    padding = b"\0" * ((-len(payload)) % 8)
    return struct.pack("<II", data_type, len(payload)) + payload + padding


def _matrix(name: str, values: np.ndarray) -> bytes:
    flags = _tag(6, struct.pack("<II", 6, 0))
    dimensions = _tag(5, struct.pack("<ii", *values.shape))
    encoded_name = _tag(1, name.encode("ascii"))
    real = _tag(9, np.asarray(values, dtype="<f8").tobytes(order="F"))
    return _tag(14, flags + dimensions + encoded_name + real)


def _mat_file(path: Path, arrays: list[tuple[str, np.ndarray]]) -> None:
    description = b"MATLAB 5.0 MAT-file, synthetic AutoRole fixture"
    header = description.ljust(116, b" ") + b"\0" * 8 + b"\0\1IM"
    body = b"".join(
        struct.pack("<II", 15, len(compressed)) + compressed
        for name, values in arrays
        for compressed in (zlib.compress(_matrix(name, values)),)
    )
    path.write_bytes(header + body)


def _workbook(path: Path, serials: list[float], *, dimension: str | None = None) -> None:
    rows = ['<row r="1"><c r="A1" s="0" t="s"><v>0</v></c></row>']
    rows.extend(
        f'<row r="{index}"><c r="A{index}" s="1"><v>{value:.15f}</v></c></row>'
        for index, value in enumerate(serials, start=2)
    )
    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{NS}"><dimension ref="{dimension or f"A1:A{len(serials) + 1}"}"/>'
        f'<sheetData>{"".join(rows)}</sheetData></worksheet>'
    )
    files = {
        "[Content_Types].xml": b"content-types",
        "_rels/.rels": b"relationships",
        "xl/_rels/workbook.xml.rels": b"workbook-relationships",
        "xl/sharedStrings.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><sst xmlns="{NS}" count="1" '
            'uniqueCount="1"><si><t>tin</t></si></sst>'
        ).encode(),
        "xl/styles.xml": b"styles",
        "xl/workbook.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{NS}" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId2"/></sheets></workbook>'
        ).encode(),
        "xl/worksheets/sheet1.xml": sheet.encode(),
    }
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)


def _source_arrays(rows: int = 4) -> list[tuple[str, np.ndarray]]:
    base = np.arange(rows * len(NODE_IDS), dtype=np.float64).reshape(rows, len(NODE_IDS))
    return [("hum", base + 40), ("rsi", -base - 30), ("tem", base / 10 + 18)]


def test_mat_reader_preserves_column_major_source_values(tmp_path: Path) -> None:
    source = tmp_path / "sample.mat"
    arrays = _source_arrays()
    _mat_file(source, arrays)

    loaded = read_mat_v5_values(source)

    assert set(loaded) == {"temperature_centidegree_c", "humidity_centipercent_rh", "rssi_dbm"}
    np.testing.assert_array_equal(loaded["humidity_centipercent_rh"], arrays[0][1])
    np.testing.assert_array_equal(loaded["rssi_dbm"], arrays[1][1])
    np.testing.assert_array_equal(loaded["temperature_centidegree_c"], arrays[2][1])
    assert all(not array.flags.writeable for array in loaded.values())


def test_mat_reader_rejects_missing_duplicate_or_wrong_shape(tmp_path: Path) -> None:
    source = tmp_path / "sample.mat"
    arrays = _source_arrays()
    _mat_file(source, arrays[:-1])
    with pytest.raises(ValueError, match="variables changed"):
        read_mat_v5_values(source)

    _mat_file(source, [*arrays, arrays[0]])
    with pytest.raises(ValueError, match="duplicate MATLAB variable"):
        read_mat_v5_values(source)

    wrong = np.ones((4, 12), dtype=np.float64)
    _mat_file(source, [("hum", wrong), *arrays[1:]])
    with pytest.raises(ValueError, match="unexpected shape"):
        read_mat_v5_values(source)


def test_mat_reader_rejects_unknown_dense_schema_and_corruption(tmp_path: Path) -> None:
    source = tmp_path / "sample.mat"
    _mat_file(source, [("extra", np.ones((4, 13))), *_source_arrays()])
    with pytest.raises(ValueError, match="unexpected dense"):
        read_mat_v5_values(source)

    source.write_bytes(b"not a mat file")
    with pytest.raises(ValueError, match="not a MATLAB v5"):
        read_mat_v5_values(source)


def test_xlsx_reader_preserves_serials_and_converts_ten_second_clock(tmp_path: Path) -> None:
    source = tmp_path / "Time00.xlsx"
    serials = [44720.0, 44720.0 + 10 / 86400, 44720.0 + 20 / 86400]
    _workbook(source, serials)

    loaded = read_xlsx_time_serials(source, expected_rows=3)
    np.testing.assert_allclose(loaded, serials, rtol=0, atol=1e-12)
    timestamps = excel_serials_to_local_us(loaded)
    np.testing.assert_array_equal(np.diff(timestamps), [10_000_000, 10_000_000])
    assert not loaded.flags.writeable
    assert not timestamps.flags.writeable


def test_xlsx_reader_rejects_row_count_dimension_and_time_reversal(tmp_path: Path) -> None:
    source = tmp_path / "Time00.xlsx"
    _workbook(source, [44720.0, 44720.1])
    with pytest.raises(ValueError, match="row counts differ"):
        read_xlsx_time_serials(source, expected_rows=3)

    _workbook(source, [44720.0, 44720.1], dimension="A1:A99")
    with pytest.raises(ValueError, match="dimension"):
        read_xlsx_time_serials(source)

    _workbook(source, [44720.1, 44720.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        read_xlsx_time_serials(source)


def test_xlsx_reader_rejects_extra_member_and_symlink(tmp_path: Path) -> None:
    source = tmp_path / "Time00.xlsx"
    _workbook(source, [44720.0])
    with ZipFile(source, "a") as archive:
        archive.writestr("unexpected.xml", b"x")
    with pytest.raises(ValueError, match="member roster"):
        read_xlsx_time_serials(source)

    link = tmp_path / "linked.xlsx"
    link.symlink_to(source)
    with pytest.raises(ValueError, match="unsafe or missing"):
        read_xlsx_time_serials(link)


def test_published_coordinate_rosters_are_exact_read_only_metadata() -> None:
    assert NODE_IDS == tuple(f"T{index:02d}" for index in range(1, 14))
    np.testing.assert_array_equal(POSITIONS_M["LAB1"][0], [7.21, 0.60])
    np.testing.assert_array_equal(POSITIONS_M["LAB1"][-1], [3.88, 1.94])
    np.testing.assert_array_equal(POSITIONS_M["LAB2"][0], [5.70, 7.54])
    np.testing.assert_array_equal(GATEWAY_POSITIONS_M["LAB1"], [1.63, 7.73])
    assert not POSITIONS_M["LAB1"].flags.writeable


def test_observed_centi_units_are_explicitly_converted_to_physical_units() -> None:
    physical = source_units_to_physical(
        {
            "temperature_centidegree_c": np.asarray([[1610.0, 2530.0]]),
            "humidity_centipercent_rh": np.asarray([[4749.0, 8215.0]]),
            "rssi_dbm": np.asarray([[-100.0, -51.0]]),
        }
    )
    np.testing.assert_array_equal(physical["temperature_c"], [[16.1, 25.3]])
    np.testing.assert_array_equal(physical["humidity_percent"], [[47.49, 82.15]])
    np.testing.assert_array_equal(physical["rssi_dbm"], [[-100.0, -51.0]])
    assert all(not array.flags.writeable for array in physical.values())
