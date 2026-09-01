from pathlib import Path

import numpy as np

from autorole.data.pamap2 import (
    CHANNEL_NAMES,
    DOCUMENTATION_MEMBERS,
    NODE_COLUMN_INDICES,
    NODE_IDS,
    official_optional_members,
    official_protocol_members,
    load_pamap2_fixture,
)
from autorole.train.multidataset_pretraining import sample_pretraining_tasks


def _row(timestamp: float, activity: int, *, missing_column: int | None = None) -> np.ndarray:
    row = np.arange(54, dtype=np.float64) + timestamp
    row[0] = timestamp
    row[1] = activity
    if missing_column is not None:
        row[missing_column] = np.nan
    return row


def _subject(path: Path, subject: int, rows: list[np.ndarray]) -> Path:
    target = path / f"subject{subject}.dat"
    np.savetxt(target, np.stack(rows), fmt="%.8g")
    return target


def _fixture(tmp_path: Path):
    train = [
        _row(index * 0.01, 1, missing_column=4 if index == 1 else None)
        for index in range(4)
    ]
    train += [_row(0.04, 0)]
    train += [_row(index * 0.01, 2) for index in range(5, 9)]
    validation = [_row(index * 0.01, 3) for index in range(4)]
    test = [_row(index * 0.01, 4) for index in range(4)]
    return (
        _subject(tmp_path, 101, train),
        _subject(tmp_path, 107, validation),
        _subject(tmp_path, 108, test),
    )


def test_fixture_uses_three_homogeneous_imus_and_subject_disjoint_splits(tmp_path: Path):
    data = load_pamap2_fixture(_fixture(tmp_path))

    assert data.x.shape == (16, 3, 10)
    assert data.node_ids == list(NODE_IDS)
    assert data.channel_names == list(CHANNEL_NAMES)
    assert NODE_COLUMN_INDICES[0] == (3, 4, 5, 6, 10, 11, 12, 13, 14, 15)
    assert [len(getattr(data.split, name)) for name in ("train", "val", "test")] == [8, 4, 4]
    assert data.metadata["sequence_reset_indices"] == [0, 4, 8, 12]
    assert data.metadata["subject_stats"]["101"]["transient_rows_discarded"] == 1
    assert data.mask[1, 0, 1] == 0.0
    assert data.x[1, 0, 1] == 0.0
    assert data.metadata["split_provenance"] == "not_an_official_uci_train_val_test_split"


def test_official_layout_declares_protocol_optional_and_documentation_members():
    assert len(official_protocol_members()) == 9
    assert len(official_optional_members()) == 5
    assert len(DOCUMENTATION_MEMBERS) == 5
    assert all("/Protocol/" in name for name in official_protocol_members())
    assert all("/Optional/" in name for name in official_optional_members())


def test_sampler_never_crosses_activity_zero_or_subject_reset(tmp_path: Path):
    data = load_pamap2_fixture(_fixture(tmp_path)).normalized_copy()
    batch = sample_pretraining_tasks(
        data,
        "pamap2",
        split_name="train",
        sequence_length=2,
        batch_size=8,
        mask_ratio=0.25,
        rng=np.random.default_rng(231),
        source="fixture",
    )
    reconstruction, forecast = batch.microbatches

    assert reconstruction.inputs.shape == (8, 2, 3, 10)
    assert forecast.targets.shape == (8, 2, 3, 10)
    assert all(group["subject"] == 101 for group in reconstruction.metadata["source_groups"])
    for start in reconstruction.metadata["raw_starts"]:
        assert not (start < 4 < start + 3)
    assert reconstruction.valid_target_count > 0
    assert forecast.valid_target_count > 0
