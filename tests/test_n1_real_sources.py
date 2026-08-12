"""Attack-oriented tests for real N1 source binding and post-split parsing."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
from pathlib import Path
import os

import pytest

from autorole.data.n1_anchor_manifests import INTEL_COORDINATES
from autorole.data.n1_indoor_prepared_v2 import RAW_RELATIVE_PATH
from autorole.data.n1_prepared_v2 import split_for_group
from autorole.data.n1_prepared_v2_materialization import materialize_observable
from autorole.data.n1_real_prepare import (
    INDOOR_COLUMNS,
    MetadataAccess,
    SequentialRawPayloadReader,
    build_real_dry_plan,
    parse_indoor_metadata,
    parse_intel_metadata,
    sealed_test_rows,
    validate_intel_coordinates,
)
from autorole.data.n1_real_sources import BoundRawRoster, BoundRawSource, validate_gzip_mirror


INDOOR_HEADER = (
    b",Sensor_ID,CO2_Room,CO_Room,H2_Room,Humidity_Room,PM05_Room,PM100_Room,"
    b"PM10_Room,PM25_Room,PM40_Room,PM_Room_Typical_Size,PM_Total_Room,Temperature_Room,"
    b"UV_Room,VOC_Room,VOC_Room_RAW,scenario_label,experiment_number,progress_label,"
    b"anomaly_label,ternary_label,fire_label,fire_label_control\r\n"
)


def _write(root: Path, relative: str, data: bytes) -> tuple[Path, str]:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target, sha256(data).hexdigest()


def _acquisition(split: str, ordinal: int) -> str:
    for index in range(10_000):
        value = f"acq-{split}-{index}"
        if split_for_group(f"{RAW_RELATIVE_PATH}\x1f{value}\x1f{ordinal}") == split:
            return value
    raise AssertionError("no deterministic acquisition fixture")


def _indoor_bytes(*, poison_test: bool = False) -> bytes:
    rows = [INDOOR_HEADER]
    start = datetime(2022, 7, 4, 14, 10, 50, tzinfo=timezone.utc)
    for ordinal, split in enumerate(("train", "val", "test")):
        acquisition = _acquisition(split, ordinal)
        timestamp = (start + timedelta(seconds=10 * ordinal)).isoformat()
        for node in ("A", "B"):
            fields = ["x"] * len(INDOOR_COLUMNS)
            fields[0], fields[1] = timestamp, node
            for index, value in zip((3, 4, 6, 8, 16), ("1", "2", "3", "4", "5"), strict=True):
                fields[index] = value
            fields[18] = acquisition
            fields[22] = "0"
            if poison_test and split == "test":
                fields[3], fields[22] = "not-a-number", "true"
            rows.append((",".join(fields) + "\r\n").encode())
    return b"".join(rows)


def _bound_indoor(root: Path, *, poison_test: bool = False) -> BoundRawSource:
    _, digest = _write(root, RAW_RELATIVE_PATH, _indoor_bytes(poison_test=poison_test))
    return BoundRawSource(root, RAW_RELATIVE_PATH, digest)


def _intel_bytes(*, mutation: str | None = None) -> bytes:
    start = datetime(2004, 3, 31, 3, 38, 15, 757551)
    rows: list[bytes] = []
    for index in range(512):
        epoch = index + 1
        mote = 1
        if mutation == "duplicate" and index == 1:
            epoch = 1
        timestamp = start if mutation == "duplicate" and index == 1 else start + timedelta(seconds=index)
        rows.append(
            f"{timestamp:%Y-%m-%d %H:%M:%S.%f} {epoch} {mote} 20.0 30.0 40.0 2.5\n".encode()
        )
    if mutation == "reverse":
        rows[1], rows[2] = rows[2], rows[1]
    return b"".join(rows)


def test_bound_source_hash_line_identity_and_complete_coverage(tmp_path: Path) -> None:
    data = b"alpha\nbeta\n"
    _, digest = _write(tmp_path, "nested/source.txt", data)
    with BoundRawSource(tmp_path, "nested/source.txt", digest, max_line_bytes=8) as source:
        lines = list(source.iter_lines())
        assert [line.data for line in lines] == [b"alpha\n", b"beta\n"]
        assert source.read_row(lines[1].row_id) == b"beta\n"
        assert source.identity.actual_sha256 == digest
        with pytest.raises(ValueError, match="not bound"):
            source.read_row(lines[0].row_id.replace(lines[0].row_id.split(":")[1], "0" * 16))


@pytest.mark.parametrize(
    ("data", "limit", "message"),
    [(b"missing-newline", 100, "truncated|final record"), (b"0123456789\n", 5, "exceeds")],
)
def test_bound_source_rejects_truncation_and_overlong_line(
    tmp_path: Path, data: bytes, limit: int, message: str,
) -> None:
    _, digest = _write(tmp_path, "source.txt", data)
    with BoundRawSource(tmp_path, "source.txt", digest, max_line_bytes=limit) as source:
        with pytest.raises(ValueError, match=message):
            list(source.iter_lines())


def test_bound_source_rejects_hash_symlink_and_traversal(tmp_path: Path) -> None:
    target, digest = _write(tmp_path, "real/file.txt", b"x\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        BoundRawSource(tmp_path, "real/file.txt", "0" * 64)
    (tmp_path / "linked-file").symlink_to(target)
    with pytest.raises(ValueError, match="symlinked"):
        BoundRawSource(tmp_path, "linked-file", digest)
    (tmp_path / "linked-dir").symlink_to(tmp_path / "real", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked"):
        BoundRawSource(tmp_path, "linked-dir/file.txt", digest)
    with pytest.raises(ValueError, match="stay below"):
        BoundRawSource(tmp_path, "../escape", digest)


def test_descriptor_binding_detects_named_path_swap(tmp_path: Path) -> None:
    target, digest = _write(tmp_path, "source.txt", b"held\n")
    source = BoundRawSource(tmp_path, "source.txt", digest)
    line = next(iter(source.iter_lines()))
    moved = tmp_path / "moved.txt"
    target.rename(moved)
    target.write_bytes(b"held\n")
    assert source.read_row(line.row_id) == b"held\n"
    with pytest.raises(ValueError, match="identity changed"):
        source.verify_named_identity()
    source.close(verify=False)


def test_descriptor_binding_detects_same_inode_content_mutation(tmp_path: Path) -> None:
    target, digest = _write(tmp_path, "source.txt", b"held\n")
    source = BoundRawSource(tmp_path, "source.txt", digest)
    target.write_bytes(b"evil\n")
    with pytest.raises(ValueError, match="content identity changed"):
        source.verify_named_identity()
    source.close(verify=False)


def test_roster_schema_and_gzip_mirror_are_exact(tmp_path: Path) -> None:
    plain = b"one\ntwo\n"
    zipped = gzip.compress(plain, mtime=0)
    _, plain_hash = _write(tmp_path, "data.txt", plain)
    _, zip_hash = _write(tmp_path, "data.txt.gz", zipped)
    entries = [
        {"relative_path": "data.txt.gz", "sha256": zip_hash},
        {"relative_path": "data.txt", "sha256": plain_hash},
    ]
    with BoundRawRoster(tmp_path, entries) as roster:
        evidence = validate_gzip_mirror(roster["data.txt.gz"], roster["data.txt"])
        assert evidence["uncompressed_sha256"] == plain_hash
        assert evidence["maximum_resident_payload_bytes"] == 64 * 1024 * 1024
    with pytest.raises(ValueError, match="unexpected schema"):
        BoundRawRoster(tmp_path, [{**entries[0], "extra": 1}])


def test_gzip_truncation_and_wrong_plain_fail_closed(tmp_path: Path) -> None:
    zipped = gzip.compress(b"right\n", mtime=0)[:-3]
    _, zip_hash = _write(tmp_path, "data.txt.gz", zipped)
    _, plain_hash = _write(tmp_path, "data.txt", b"wrong\n")
    with BoundRawSource(tmp_path, "data.txt.gz", zip_hash) as compressed, BoundRawSource(
        tmp_path, "data.txt", plain_hash,
    ) as plain:
        with pytest.raises(ValueError, match="truncated|malformed|reproduce"):
            validate_gzip_mirror(compressed, plain)


def test_indoor_metadata_header_schema_and_exact_access_log(tmp_path: Path) -> None:
    with _bound_indoor(tmp_path, poison_test=True) as source:
        parsed = parse_indoor_metadata(source)
        assert [group.split for group in parsed.plan.groups] == ["train", "val", "test"]
        assert len(parsed.metadata_access_log) == 6
        assert all(record.fields == ("Unnamed: 0", "Sensor_ID", "experiment_number")
                   for record in parsed.metadata_access_log)
        assert parsed.source_evidence["payload_fields_semantically_accessed"] == []
        reader = SequentialRawPayloadReader(source, parsed.plan)
        bundle = materialize_observable(parsed.plan, reader)
        reader.assert_complete()
        assert len(reader.calls) == 8
        assert all(call[1] != "test" for call in reader.calls)
        copied = sealed_test_rows(source, parsed.plan)
        assert len(copied) == 2 and b"not-a-number" in copied[0][1]
        assert all(record.split != "test" for record in bundle.access_log)


@pytest.mark.parametrize("mutation", ["header", "columns", "order", "duplicate"])
def test_indoor_header_order_duplicate_attacks_fail(tmp_path: Path, mutation: str) -> None:
    data = _indoor_bytes()
    if mutation == "header":
        data = data.replace(b"Sensor_ID", b"sensor_ID", 1)
    elif mutation == "columns":
        lines = data.splitlines(keepends=True); lines[1] = lines[1].replace(b",x\r\n", b"\r\n", 1); data = b"".join(lines)
    elif mutation in {"order", "duplicate"}:
        lines = data.splitlines(keepends=True)
        if mutation == "duplicate":
            lines[2] = lines[1]
        else:
            lines[2], lines[3] = lines[3], lines[2]
        data = b"".join(lines)
    _, digest = _write(tmp_path, RAW_RELATIVE_PATH, data)
    with BoundRawSource(tmp_path, RAW_RELATIVE_PATH, digest) as source:
        with pytest.raises(ValueError, match="header|column|nodes|unique|nondecreasing"):
            parse_indoor_metadata(source)


def test_indoor_same_timestamp_native_node_order_is_canonicalized(tmp_path: Path) -> None:
    lines = _indoor_bytes().splitlines(keepends=True)
    lines[1], lines[2] = lines[2], lines[1]
    _, digest = _write(tmp_path, RAW_RELATIVE_PATH, b"".join(lines))
    with BoundRawSource(tmp_path, RAW_RELATIVE_PATH, digest) as source:
        parsed = parse_indoor_metadata(source)
        assert [row.node_index for row in parsed.plan.groups[0].rows] == [0, 1]


def test_indoor_cross_acquisition_timestamp_is_a_frozen_contract_mismatch(tmp_path: Path) -> None:
    lines = _indoor_bytes().splitlines(keepends=True)
    fields = lines[2].decode().rstrip("\r\n").split(","); fields[18] = "different-acquisition"
    lines[2] = (",".join(fields) + "\r\n").encode()
    _, digest = _write(tmp_path, RAW_RELATIVE_PATH, b"".join(lines))
    with BoundRawSource(tmp_path, RAW_RELATIVE_PATH, digest) as source:
        with pytest.raises(ValueError, match="acquisition-first boundary"):
            parse_indoor_metadata(source)


def test_intel_metadata_coordinates_and_payload_sequence(tmp_path: Path) -> None:
    _, digest = _write(tmp_path, "data.txt", _intel_bytes())
    coordinate_bytes = b"".join(
        f"{index} {x} {y}\n".encode() for index, (x, y) in enumerate(INTEL_COORDINATES, 1)
    )
    _, coordinate_hash = _write(tmp_path, "mote_locs.txt", coordinate_bytes)
    with BoundRawSource(tmp_path, "mote_locs.txt", coordinate_hash) as coordinates:
        assert validate_intel_coordinates(coordinates)["row_count"] == 54
    with BoundRawSource(tmp_path, "data.txt", digest) as source:
        parsed = parse_intel_metadata(source)
        assert len(parsed.plan.groups) == 1
        assert len(parsed.plan.groups[0].timestamps_us) == 512
        assert parsed.metadata_access_log[0] == MetadataAccess(
            parsed.plan.groups[0].rows[0].row_id, ("date", "time", "epoch", "moteid"),
        )
        if parsed.plan.groups[0].split != "test":
            reader = SequentialRawPayloadReader(source, parsed.plan)
            for row in parsed.plan.groups[0].rows:
                assert reader.read_values(
                    row.row_id, split=parsed.plan.groups[0].split,
                    purpose="prepared_v2_observable_payload",
                ) == (20.0, 30.0, 40.0, 2.5)
            reader.assert_complete()


@pytest.mark.parametrize("mutation", ["duplicate"])
def test_intel_duplicate_and_order_attacks_fail(tmp_path: Path, mutation: str) -> None:
    _, digest = _write(tmp_path, "data.txt", _intel_bytes(mutation=mutation))
    with BoundRawSource(tmp_path, "data.txt", digest) as source:
        with pytest.raises(ValueError, match="duplicate|strictly increasing"):
            parse_intel_metadata(source)


def test_intel_mote_major_or_reordered_raw_rows_are_epoch_canonicalized(tmp_path: Path) -> None:
    _, digest = _write(tmp_path, "data.txt", _intel_bytes(mutation="reverse"))
    with BoundRawSource(tmp_path, "data.txt", digest) as source:
        parsed = parse_intel_metadata(source)
        assert parsed.plan.groups[0].step_ids == tuple(range(1, 513))


def test_intel_multi_timestamp_epoch_and_memory_bound_fail_before_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    conflict = (
        b"2004-03-31 03:38:15.000001 1 1 1 2 3 4\n"
        b"2004-03-31 03:38:16.000001 1 2 1 2 3 4\n"
    )
    _, digest = _write(tmp_path, "data.txt", conflict)
    with BoundRawSource(tmp_path, "data.txt", digest) as source:
        with pytest.raises(ValueError, match="multiple timestamps"):
            parse_intel_metadata(source)
    from autorole.data import n1_real_prepare as module

    monkeypatch.setattr(module, "MAX_IN_MEMORY_METADATA_ROWS", 1)
    bounded = (
        b"2004-03-31 03:38:15.000001 1 1 1 2 3 4\n"
        b"2004-03-31 03:38:16.000001 2 1 1 2 3 4\n"
    )
    _, digest = _write(tmp_path, "data.txt", bounded)
    with BoundRawSource(tmp_path, "data.txt", digest) as source:
        with pytest.raises(ValueError, match="preregistered streaming plan"):
            parse_intel_metadata(source)


def test_intel_missing_payload_is_structurally_filtered_but_extra_field_rejected(tmp_path: Path) -> None:
    missing = (
        _intel_bytes() + b"2004-04-01 00:00:00.000001 999\n"
        + b"2004-04-01 00:00:00 1000 1 1 2 3 4\n"
    )
    _, digest = _write(tmp_path, "data.txt", missing)
    with BoundRawSource(tmp_path, "data.txt", digest) as source:
        parsed = parse_intel_metadata(source)
        assert parsed.source_evidence["structurally_incomplete_payload_rows_dropped"] == 1
        assert parsed.source_evidence["invalid_structural_metadata_rows_dropped"] == 1
    extra = _intel_bytes() + b"2004-04-01 00:00:00.000001 999 1 1 2 3 4 extra\n"
    _, digest = _write(tmp_path, "data.txt", extra)
    with BoundRawSource(tmp_path, "data.txt", digest) as source:
        with pytest.raises(ValueError, match="extra fields"):
            parse_intel_metadata(source)


def test_public_parsers_reload_strict_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from autorole.data import n1_real_prepare as module

    source = _bound_indoor(tmp_path)
    parsed = parse_indoor_metadata(source)
    monkeypatch.setattr(module._frozen_contract, "load_contract", lambda: (_ for _ in ()).throw(ValueError("sentinel")))
    with pytest.raises(ValueError, match="sentinel"):
        parse_indoor_metadata(source)
    with pytest.raises(ValueError, match="sentinel"):
        SequentialRawPayloadReader(source, parsed.plan)
    with pytest.raises(ValueError, match="sentinel"):
        sealed_test_rows(source, parsed.plan)
    with pytest.raises(ValueError, match="sentinel"):
        build_real_dry_plan("indoor_fire")
    source.close()
