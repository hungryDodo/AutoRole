from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import yaml

import autorole.data.opportunity as opportunity
import autorole.data.opportunity_validation as opportunity_validation

from autorole.data.opportunity import (
    ACTOR_FEATURE_COLUMNS,
    ARCHIVE_SHA256,
    ARCHIVE_SIZE_BYTES,
    CHANNEL_NAMES,
    GATE_PHASE_SUBJECTS,
    LABEL_COLUMNS,
    NODE_COLUMN_INDICES,
    NODE_IDS,
    load_opportunity_fixture,
    load_opportunity_dataset,
    load_opportunity_gate_data,
    official_data_members,
    parse_opportunity_column_schema,
)
from autorole.data.opportunity_validation import validate_official_opportunity_data
from autorole.data.types import load_sensor_graph, save_sensor_graph
from autorole.sim.data_replay import build_replay_segments


def _write_schema(path: Path) -> None:
    lines = [f"Column: {index} Unused field {index}" for index in range(1, 251)]
    for node_index, node in enumerate(NODE_IDS):
        start = 38 + 13 * node_index
        for offset, channel in enumerate(CHANNEL_NAMES):
            lines[start + offset - 1] = (
                f"Column: {start + offset} InertialMeasurementUnit {node} {channel}; "
                "value = fixture, unit = fixture"
            )
    for name, column in LABEL_COLUMNS.items():
        lines[column - 1] = f"Column: {column} {name}"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_run(path: Path, subject: int, rows: int = 4) -> None:
    values = np.zeros((rows, 250), dtype=np.float64)
    values[:, 0] = np.arange(rows) * 33
    for node_index, indices in enumerate(NODE_COLUMN_INDICES):
        values[:, indices] = subject * 1000 + node_index * 100 + np.arange(13)
    values[1, NODE_COLUMN_INDICES[2][3]] = np.nan
    values[:, LABEL_COLUMNS["Locomotion"] - 1] = [1, 2, 4, 5]
    values[:, LABEL_COLUMNS["HL_Activity"] - 1] = 101
    np.savetxt(path, values, fmt="%.6f")


def _fixture(tmp_path: Path) -> tuple[Path, list[Path]]:
    schema = tmp_path / "column_names.txt"
    _write_schema(schema)
    files = []
    for subject in range(1, 5):
        path = tmp_path / f"S{subject}-ADL1.dat"
        _write_run(path, subject)
        files.append(path)
    return schema, files


def test_official_source_manifest_pins_archive() -> None:
    datasets = yaml.safe_load(
        Path("configs/datasets/sources.yaml").read_text(encoding="utf-8")
    )["datasets"]
    source = datasets["opportunity"]["files"][0]
    assert source["sha256"] == ARCHIVE_SHA256
    assert source["bytes"] == ARCHIVE_SIZE_BYTES
    assert "extract" not in source


def test_column_schema_maps_exactly_five_upper_body_imus(tmp_path: Path) -> None:
    schema, _ = _fixture(tmp_path)
    parsed = parse_opportunity_column_schema(schema.read_text(encoding="utf-8"))

    assert parsed.node_ids == NODE_IDS
    assert parsed.channel_names == CHANNEL_NAMES
    assert parsed.node_columns == NODE_COLUMN_INDICES
    assert parsed.label_columns == LABEL_COLUMNS
    assert parsed.node_columns[0] == tuple(range(37, 50))
    assert parsed.node_columns[-1] == tuple(range(89, 102))


def test_unbound_fixture_preserves_masks_and_subject_run_splits(tmp_path: Path) -> None:
    schema, files = _fixture(tmp_path)
    data = load_opportunity_fixture(files, schema)

    assert data.x.shape == (16, 5, 13)
    assert data.node_ids == list(NODE_IDS)
    assert data.channel_names == list(CHANNEL_NAMES)
    assert data.mask[1, 2, 3] == 0
    assert data.x[1, 2, 3] == 0
    assert np.array_equal(data.labels["Locomotion"], np.tile([1, 2, 4, 5], 4))
    assert np.array_equal(data.split.train, np.arange(0, 8))
    assert np.array_equal(data.split.val, np.arange(8, 12))
    assert np.array_equal(data.split.test, np.arange(12, 16))
    assert data.metadata["evidence_scope"] == "in_memory_unbound_fixture"
    assert data.metadata["node_construction"] == "five_native_upper_body_imu_locations"
    assert data.metadata["sequence_reset_indices"] == [0, 4, 8, 12]
    assert set(ACTOR_FEATURE_COLUMNS).isdisjoint(LABEL_COLUMNS.values())
    assert data.coords is None and data.edge_index is None
    train_segments = build_replay_segments(data, split="train")
    assert [segment.indices for segment in train_segments] == [tuple(range(4)), tuple(range(4, 8))]


def test_q7_normalization_validator_accepts_current_sealed_contract(tmp_path: Path) -> None:
    schema, files = _fixture(tmp_path)
    data = load_opportunity_fixture(files, schema)

    opportunity_validation._validate_q7_normalization(data)
    data.normalization.contract["train_split_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="normalization contract"):
        opportunity_validation._validate_q7_normalization(data)


def test_column_schema_rejects_location_drift(tmp_path: Path) -> None:
    schema, _ = _fixture(tmp_path)
    text = schema.read_text(encoding="utf-8").replace(
        "InertialMeasurementUnit RLA gyroX",
        "InertialMeasurementUnit R-SHOE gyroX",
    )
    with pytest.raises(ValueError, match="upper-body IMU column mapping"):
        parse_opportunity_column_schema(text)


def test_official_loader_rejects_source_or_profile_downgrade_before_io(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="archive SHA-256"):
        load_opportunity_dataset(tmp_path, expected_archive_sha256="0" * 64)
    with pytest.raises(ValueError, match="normalization profile"):
        load_opportunity_dataset(tmp_path, normalization_method="standard_zscore")
    with pytest.raises(ValueError, match="archive size"):
        load_opportunity_dataset(tmp_path, expected_archive_size_bytes=1)


def test_gate_member_allowlist_rejects_validation_or_test_alias_before_io(tmp_path: Path) -> None:
    train_members = official_data_members(GATE_PHASE_SUBJECTS["train_design"])
    validation_members = official_data_members(GATE_PHASE_SUBJECTS["validation_execute"])
    assert len(train_members) == 12 and all("/S3-" not in item for item in train_members)
    assert len(validation_members) == 18 and all("/S4-" not in item for item in validation_members)
    for phase in ("train", "validation", "test", "S4"):
        with pytest.raises(ValueError, match="gate phase"):
            load_opportunity_gate_data(tmp_path, phase=phase)


def test_saved_unbound_fixture_cannot_be_relabelled_official(tmp_path: Path) -> None:
    schema, files = _fixture(tmp_path)
    data = load_opportunity_fixture(files, schema)
    processed = tmp_path / "processed"
    save_sensor_graph(data, processed)
    reloaded = load_sensor_graph(processed, normalize=False)

    with pytest.raises(ValueError, match="OPPORTUNITY"):
        validate_official_opportunity_data(reloaded)


def test_official_archive_path_swap_keeps_the_verified_descriptor(
    monkeypatch, tmp_path: Path
) -> None:
    root = tmp_path / "opportunity/_downloads"
    root.mkdir(parents=True)
    archive_path = root / opportunity.ARCHIVE_NAME
    replacement = root / "replacement.zip"
    member = f"{opportunity.ARCHIVE_PREFIX}/S1-ADL1.dat"
    schema = f"{opportunity.ARCHIVE_PREFIX}/column_names.txt"
    legend = f"{opportunity.ARCHIVE_PREFIX}/label_legend.txt"

    def write_archive(path: Path, payload: bytes) -> None:
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as bundle:
            bundle.writestr(schema, b"schema")
            bundle.writestr(legend, b"legend")
            bundle.writestr(member, payload)

    original, swapped_payload = b"0 1\n", b"0 2\n"
    write_archive(archive_path, original)
    write_archive(replacement, swapped_payload)
    assert archive_path.stat().st_size == replacement.stat().st_size
    monkeypatch.setattr(
        opportunity, "ARCHIVE_SHA256", hashlib.sha256(archive_path.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(opportunity, "ARCHIVE_SIZE_BYTES", archive_path.stat().st_size)
    monkeypatch.setattr(opportunity, "COLUMN_SCHEMA_SHA256", hashlib.sha256(b"schema").hexdigest())
    monkeypatch.setattr(opportunity, "LABEL_LEGEND_SHA256", hashlib.sha256(b"legend").hexdigest())
    monkeypatch.setattr(opportunity, "official_data_members", lambda _: [member])
    monkeypatch.setattr(opportunity, "parse_opportunity_column_schema", lambda _: object())
    monkeypatch.setattr(
        opportunity,
        "_read_selected",
        lambda *_: np.asarray([[0.0], [33.0]], dtype=np.float64),
    )
    monkeypatch.setattr(
        opportunity,
        "_build_dataset",
        lambda records, schema, source, scope: SimpleNamespace(metadata={"source": source}),
    )
    real_zipfile = zipfile.ZipFile
    replaced = False

    def swapping_zipfile(source, *args, **kwargs):
        nonlocal replaced
        if not replaced:
            os.replace(replacement, archive_path)
            replaced = True
        return real_zipfile(source, *args, **kwargs)

    monkeypatch.setattr(opportunity.zipfile, "ZipFile", swapping_zipfile)
    data = opportunity._load_official_subjects(tmp_path, (1,), "test")
    assert replaced is True
    assert data.metadata["source"]["opened_member_sha256"][member] == hashlib.sha256(
        original
    ).hexdigest()


def test_official_archive_duplicate_member_names_are_rejected(monkeypatch, tmp_path: Path) -> None:
    root = tmp_path / "opportunity/_downloads"
    root.mkdir(parents=True)
    archive_path = root / opportunity.ARCHIVE_NAME
    member = f"{opportunity.ARCHIVE_PREFIX}/S1-ADL1.dat"
    schema = f"{opportunity.ARCHIVE_PREFIX}/column_names.txt"
    legend = f"{opportunity.ARCHIVE_PREFIX}/label_legend.txt"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as bundle:
        bundle.writestr(schema, b"schema")
        bundle.writestr(legend, b"legend")
        bundle.writestr(member, b"0 1\n")
        with pytest.warns(UserWarning, match="Duplicate name"):
            bundle.writestr(member, b"0 2\n")
    monkeypatch.setattr(
        opportunity, "ARCHIVE_SHA256", hashlib.sha256(archive_path.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(opportunity, "ARCHIVE_SIZE_BYTES", archive_path.stat().st_size)
    monkeypatch.setattr(opportunity, "official_data_members", lambda _: [member])
    with pytest.raises(ValueError, match="duplicate"):
        opportunity._load_official_subjects(tmp_path, (1,), "test")
