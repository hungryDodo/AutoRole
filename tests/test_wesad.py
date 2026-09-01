from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np
import pytest

from autorole.data.wesad import (
    CHANNEL_NAMES,
    SPLIT_SUBJECTS,
    SUBJECTS,
    _read_wrist_acc,
    load_wesad_archive,
    load_wesad_fixture,
    official_e4_members,
)
from autorole.train.multidataset_pretraining import sample_pretraining_tasks


def _fixture(subject: str, rows: int, start: float):
    values = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3) / 64.0
    timestamps = start + np.arange(rows, dtype=np.float64) / 32.0
    return subject, values, timestamps


def _inner_archive(*, rate: float = 32.0, unsafe: bool = False) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "ACC.csv",
            f"1000,1000,1000\n{rate},{rate},{rate}\n64,0,-64\n32,16,-8\n",
        )
        for name in ("BVP.csv", "EDA.csv", "TEMP.csv", "info.txt"):
            archive.writestr(name, "fixture")
        if unsafe:
            archive.writestr("../escape", "bad")
    return buffer.getvalue()


def test_official_layout_has_all_fifteen_subjects_and_declared_rates():
    assert len(SUBJECTS) == 15
    assert set().union(*map(set, SPLIT_SUBJECTS.values())) == set(SUBJECTS)
    assert set(SPLIT_SUBJECTS["train"]).isdisjoint(SPLIT_SUBJECTS["val"])
    assert set(SPLIT_SUBJECTS["train"]).isdisjoint(SPLIT_SUBJECTS["test"])
    assert len(official_e4_members()) == 15
    assert all(name.endswith("_E4_Data.zip") for name in official_e4_members())


def test_inner_e4_reader_scales_acc_and_rejects_unsafe_layout():
    values, timestamps, metadata = _read_wrist_acc(_inner_archive(), max_rows=1)

    np.testing.assert_array_equal(values, np.asarray([[1.0, 0.0, -1.0]], dtype=np.float32))
    np.testing.assert_array_equal(timestamps, np.asarray([1000.0]))
    assert metadata["rows_read"] == 1
    with pytest.raises(ValueError, match="unsafe WESAD archive member"):
        _read_wrist_acc(_inner_archive(unsafe=True), max_rows=1)
    with pytest.raises(ValueError, match="not 32 Hz"):
        _read_wrist_acc(_inner_archive(rate=64.0), max_rows=1)


def test_fixture_is_one_physical_wrist_node_and_reset_safe():
    data = load_wesad_fixture(
        (_fixture("S2", 12, 1000.0), _fixture("S3", 12, 2000.0), _fixture("S11", 12, 3000.0))
    )

    assert data.x.shape == (36, 1, 3)
    assert data.channel_names == list(CHANNEL_NAMES)
    assert data.node_ids == ["wrist_e4"]
    assert data.metadata["sequence_reset_indices"] == [0, 12, 24]
    assert data.metadata["test_payload_opened"] is False
    assert [len(getattr(data.split, name)) for name in ("train", "val", "test")] == [24, 12, 0]
    assert np.all(data.mask == 1.0)

    batch = sample_pretraining_tasks(
        data.normalized_copy(),
        "wesad",
        split_name="train",
        sequence_length=4,
        batch_size=16,
        mask_ratio=0.25,
        rng=np.random.default_rng(465),
        source="fixture",
    )
    reconstruction, forecast = batch.microbatches
    assert reconstruction.inputs.shape == (16, 4, 1, 3)
    assert forecast.targets.shape == (16, 4, 1, 3)
    assert all(group["subject"] in {"S2", "S3"} for group in reconstruction.metadata["source_groups"])


def test_official_loader_requires_explicit_permission_to_open_test(tmp_path: Path):
    with pytest.raises(ValueError, match="requires allow_test=True"):
        load_wesad_archive(
            tmp_path / "not-opened.zip",
            include_splits=("train", "test"),
        )
