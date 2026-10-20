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


def test_q7_robust_normalization_is_train_only_and_round_trips(tmp_path) -> None:
    values = np.asarray([-10.0, -1.0, 0.0, 1.0, 10.0, 1000.0, -1000.0], dtype=np.float32)
    data = SensorGraphData(
        x=values.reshape(-1, 1, 1),
        mask=np.ones((len(values), 1, 1), dtype=np.float32),
        timestamps=np.arange(len(values)),
        node_ids=["sensor"],
        channel_names=["value"],
        split=SplitInfo(
            train=np.arange(5),
            val=np.asarray([5]),
            test=np.asarray([6]),
        ),
    )

    stats = data.fit_normalization(
        method="q7_robust_symmetric", percentile=100.0, q7_target=0.9
    )
    assert stats.mean[0] == pytest.approx(0.0)
    assert stats.std[0] == pytest.approx(10.0 / 0.9)
    assert stats.contract["fit_split"] == "train_only"
    assert np.max(np.abs(data.normalized_copy().x[:5])) == pytest.approx(0.9)

    save_sensor_graph(data, tmp_path)
    loaded = load_sensor_graph(tmp_path, normalize=False)
    assert loaded.normalization.contract == stats.contract
    np.testing.assert_allclose(loaded.normalization.std, stats.std)


@pytest.mark.parametrize("unobserved", [1000.0, 1_000_000.0, -1_000_000.0])
def test_shared_ctde_normalization_pools_train_nodes_but_not_unpaid_runtime_peers(
    unobserved: float,
) -> None:
    values = np.asarray(
        [[0.0, 4.0], [2.0, unobserved], [6.0, unobserved], [unobserved, -unobserved]],
        dtype=np.float32,
    )[..., None]
    mask = np.ones_like(values)
    mask[1, 1, 0] = 0.0
    data = SensorGraphData(
        x=values,
        mask=mask,
        timestamps=np.arange(4),
        node_ids=["node0", "node1"],
        channel_names=["value"],
        split=SplitInfo(train=np.asarray([0, 1]), val=np.asarray([2]), test=np.asarray([3])),
    )
    stats = data.fit_normalization()
    # Centralized training pools only the observed training values [0, 4, 2].
    assert stats.mean.shape == stats.std.shape == (1,)
    assert stats.mean[0] == pytest.approx(2.0)
    assert stats.std[0] == pytest.approx(float(np.std([0.0, 4.0, 2.0])) + 1e-6)
    assert stats.contract["fit_split"] == "train_only"
    first = data.normalized_copy()
    assert first.x[1, 1, 0] == 0.0 and first.mask[1, 1, 0] == 0.0
    assert first.x[2, 0, 0] == pytest.approx(4.0 / stats.std[0])

    # Fixed deployment constants do not consult the current peer or future frames.
    data.x[2, 1, 0] = -unobserved
    data.x[3] *= -1.0
    second = data.normalized_copy()
    assert second.normalization is stats
    np.testing.assert_array_equal(first.x[:2], second.x[:2])
    assert first.x[2, 0, 0] == second.x[2, 0, 0]


def test_mixed_q7_normalization_centers_binary_channels_and_is_train_only(
    tmp_path,
) -> None:
    values = np.asarray(
        [
            [0.0, 1.0],
            [10.0, 1.0],
            [-10.0, 1.0],
            [1_000_000.0, 0.0],
            [-1_000_000.0, 0.0],
        ],
        dtype=np.float32,
    )
    data = SensorGraphData(
        x=values[:, None, :],
        mask=np.ones((len(values), 1, 2), dtype=np.float32),
        timestamps=np.arange(len(values)),
        node_ids=["sensor"],
        channel_names=["analogue", "binary"],
        split=SplitInfo(
            train=np.asarray([0, 1, 2]),
            val=np.asarray([3]),
            test=np.asarray([4]),
        ),
    )

    stats = data.fit_normalization(
        method="mixed_q7_semantic",
        channel_semantics={"analogue": "analogue", "binary": "binary_digital"},
        percentile=100.0,
        q7_target=0.5,
    )
    assert stats.mean.tolist() == pytest.approx([0.0, 0.5])
    assert stats.std.tolist() == pytest.approx([20.0, 1.0])
    assert stats.contract["fit_split"] == "train_only"
    assert stats.contract["channel_semantics"] == [
        {"name": "analogue", "kind": "analogue"},
        {"name": "binary", "kind": "binary_digital"},
    ]
    normalized = data.normalized_copy()
    np.testing.assert_allclose(normalized.x[:3, 0, 1], 0.5)
    np.testing.assert_allclose(normalized.x[3:, 0, 1], -0.5)

    save_sensor_graph(data, tmp_path)
    loaded = load_sensor_graph(tmp_path, normalize=False)
    assert loaded.normalization.contract == stats.contract


def test_mixed_q7_normalization_rejects_ambiguous_or_nonbinary_semantics() -> None:
    data = SensorGraphData(
        x=np.asarray([[[0.0, 0.0]], [[1.0, 0.2]], [[2.0, 1.0]]], dtype=np.float32),
        mask=np.ones((3, 1, 2), dtype=np.float32),
        timestamps=np.arange(3),
        node_ids=["sensor"],
        channel_names=["analogue", "binary"],
        split=SplitInfo(
            train=np.asarray([0, 1]), val=np.asarray([2]), test=np.asarray([], dtype=np.int64)
        ),
    )
    with pytest.raises(ValueError, match="binary_digital"):
        data.fit_normalization(
            method="mixed_q7_semantic",
            channel_semantics={"analogue": "analogue", "binary": "binary_digital"},
        )
    with pytest.raises(ValueError, match="exactly cover"):
        data.fit_normalization(
            method="mixed_q7_semantic",
            channel_semantics={"analogue": "analogue"},
        )


def test_mixed_q7_fit_is_invariant_to_valid_held_out_values_and_preserves_mask() -> None:
    def fitted(val_analogue: float, test_binary: float):
        values = np.asarray(
            [[-2.0, 1.0], [2.0, 1.0], [val_analogue, 0.0], [9.0, test_binary]],
            dtype=np.float32,
        )
        mask = np.ones((4, 1, 2), dtype=np.float32)
        mask[2, 0, 1] = 0.0
        data = SensorGraphData(
            x=values[:, None, :],
            mask=mask,
            timestamps=np.arange(4),
            node_ids=["sensor"],
            channel_names=["analogue", "binary"],
            split=SplitInfo(
                train=np.asarray([0, 1]),
                val=np.asarray([2]),
                test=np.asarray([3]),
            ),
        )
        stats = data.fit_normalization(
            method="mixed_q7_semantic",
            channel_semantics={"analogue": "analogue", "binary": "binary_digital"},
            percentile=100.0,
            q7_target=0.5,
        )
        return data, stats

    first, first_stats = fitted(10.0, 0.0)
    second, second_stats = fitted(1_000_000.0, 1.0)
    np.testing.assert_array_equal(first_stats.mean, second_stats.mean)
    np.testing.assert_array_equal(first_stats.std, second_stats.std)
    assert first_stats.contract == second_stats.contract
    normalized = first.normalized_copy()
    assert normalized.x[2, 0, 1] == 0.0 and normalized.mask[2, 0, 1] == 0.0
    assert normalized.x[3, 0, 1] == -0.5 and normalized.mask[3, 0, 1] == 1.0


@pytest.mark.parametrize("invalid", [np.nan, -1.0, 0.5, 2.0])
def test_mixed_q7_normalization_rejects_nonbinary_masks(invalid: float) -> None:
    data = _data()
    data.mask[0, 0, 0] = invalid
    with pytest.raises(ValueError, match="finite binary 0/1"):
        data.fit_normalization(
            method="mixed_q7_semantic",
            channel_semantics={"value": "analogue"},
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "unknown"},
        {"method": "q7_robust_symmetric", "percentile": 49.0},
        {"method": "q7_robust_symmetric", "q7_target": 1.0},
    ],
)
def test_normalization_contract_rejects_invalid_settings(kwargs) -> None:
    with pytest.raises(ValueError):
        _data().fit_normalization(**kwargs)
