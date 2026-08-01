from __future__ import annotations

import json

import numpy as np
import pytest

from autorole.data.types import (
    SensorGraphData,
    SplitInfo,
    load_sensor_graph,
    save_sensor_graph,
    validated_split_info,
)


def _data(steps: int = 12) -> SensorGraphData:
    values = np.arange(steps, dtype=np.float32).reshape(steps, 1, 1)
    return SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(steps),
        node_ids=["sensor"],
        channel_names=["value"],
        split=SplitInfo(
            train=np.arange(0, steps - 2),
            val=np.asarray([steps - 2]),
            test=np.asarray([steps - 1]),
        ),
    )


def test_split_validation_is_disjoint_sorted_and_memory_bounded() -> None:
    split = validated_split_info(
        SplitInfo(
            train=np.asarray([3, 0, 2]),
            val=np.asarray([4]),
            test=np.asarray([5]),
        ),
        6,
    )
    np.testing.assert_array_equal(split.train, [0, 2, 3])

    with pytest.raises(ValueError, match="overlap at 4"):
        validated_split_info(
            SplitInfo(train=np.asarray([4]), val=np.asarray([4]), test=np.asarray([])),
            6,
        )
    with pytest.raises(ValueError, match="duplicate"):
        validated_split_info(
            SplitInfo(train=np.asarray([1, 1]), val=np.asarray([]), test=np.asarray([])),
            6,
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        validated_split_info(
            SplitInfo(train=np.asarray([]), val=np.asarray([]), test=np.asarray([])),
            6.5,
        )


def test_processed_split_arrays_are_compact_and_round_trip(tmp_path) -> None:
    data = _data(10_000)
    save_sensor_graph(data, tmp_path)

    metadata = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["split"] == {
        "storage": "npz_arrays_v1",
        "counts": {"train": 9_998, "val": 1, "test": 1},
    }
    assert (tmp_path / "metadata.json").stat().st_size < 2_000
    with np.load(tmp_path / "data.npz", allow_pickle=True) as archive:
        assert "split__train" in archive.files
        assert archive["split__train"].shape == (9_998,)

    loaded = load_sensor_graph(tmp_path, normalize=False)
    np.testing.assert_array_equal(loaded.split.train, data.split.train)
    np.testing.assert_array_equal(loaded.split.val, data.split.val)
    np.testing.assert_array_equal(loaded.split.test, data.split.test)


def test_legacy_json_split_remains_readable(tmp_path) -> None:
    data = _data()
    save_sensor_graph(data, tmp_path)
    metadata_path = tmp_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["split"] = {
        "train": data.split.train.tolist(),
        "val": data.split.val.tolist(),
        "test": data.split.test.tolist(),
    }
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    loaded = load_sensor_graph(tmp_path, normalize=False)
    np.testing.assert_array_equal(loaded.split.train, data.split.train)
