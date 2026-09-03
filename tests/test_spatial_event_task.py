from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from autorole.data.spatial_event_task import (
    density_rosters,
    generate_event_plan,
    prepare_spatial_source,
)
from autorole.data.types import SensorGraphData, SplitInfo


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml").read_text())


def spatial_fixture() -> SensorGraphData:
    steps, nodes = 200, 12
    time = np.arange(steps, dtype=np.float64)[:, None]
    node = np.arange(nodes, dtype=np.float64)[None, :]
    values = (
        20.0 + 0.35 * np.sin(time / 5.0 + node / 7.0)
        + 0.12 * np.cos(time / 11.0 - node / 4.0)
        + 0.01 * node
    )[..., None].astype(np.float32)
    coords = np.asarray(
        [(10.0 * x, 8.0 * y) for y in range(3) for x in range(4)], dtype=np.float32
    )
    return SensorGraphData(
        x=values,
        mask=np.ones_like(values),
        timestamps=np.arange(steps),
        node_ids=[f"n{index}" for index in range(nodes)],
        channel_names=["temperature"],
        coords=coords,
        split=SplitInfo(np.arange(96), np.arange(96, 168), np.arange(168, 200)),
    )


def prepare(data: SensorGraphData | None = None):
    return prepare_spatial_source(
        data or spatial_fixture(),
        "fixture",
        "temperature",
        CONFIG["preprocessing"],
        resample_seed=CONFIG["event_process"]["background_resample_seed"],
        native_change_threshold=CONFIG["native_change_diagnostic"][
            "threshold_abs_standardized_innovation"
        ],
    )


def test_preparation_is_train_fitted_and_reserved_test_poison_invariant() -> None:
    data = spatial_fixture()
    original = prepare(data)
    poisoned_x = data.x.copy()
    poisoned_mask = data.mask.copy()
    poisoned_x[data.split.test] = 1.0e9
    poisoned_mask[data.split.test, ::2] = 0.0
    poisoned = prepare(replace(data, x=poisoned_x, mask=poisoned_mask))

    assert np.array_equal(original.native_background, poisoned.native_background)
    assert np.array_equal(original.resampled_background, poisoned.resampled_background)
    assert np.array_equal(original.availability, poisoned.availability)
    assert np.array_equal(original.train_raw_innovations, poisoned.train_raw_innovations)
    assert np.array_equal(original.train_pair_available, poisoned.train_pair_available)
    assert np.array_equal(original.train_innovation_steps, poisoned.train_innovation_steps)
    assert original.calibration == poisoned.calibration
    assert original.native_change == poisoned.native_change
    assert original.calibration["test_rows_used"] == 0
    assert np.array_equal(original.validation_steps, data.split.val[1:])
    assert np.array_equal(original.train_innovation_steps, data.split.train[1:])


def test_contiguous_train_innovations_preserve_order_and_ignore_validation() -> None:
    data = spatial_fixture()
    original = prepare(data)
    poisoned_x = data.x.copy()
    poisoned_mask = data.mask.copy()
    poisoned_x[data.split.val] = -1.0e8
    poisoned_mask[data.split.val, 1::2] = 0.0
    poisoned = prepare(replace(data, x=poisoned_x, mask=poisoned_mask))

    assert original.train_raw_innovations is not None
    assert original.train_pair_available is not None
    assert original.train_raw_innovations.shape == (len(data.split.train) - 1, 12)
    assert original.train_pair_available.shape == original.train_raw_innovations.shape
    assert np.array_equal(original.train_raw_innovations, poisoned.train_raw_innovations)
    assert np.array_equal(original.train_pair_available, poisoned.train_pair_available)

    channel = data.channel_names.index("temperature")
    values = data.x[data.split.train, :, channel].astype(np.float64)
    center = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - center), axis=0)
    expected = np.diff((values - center) / scale, axis=0)
    assert np.allclose(original.train_raw_innovations, expected)


def test_train_fitted_robust_screen_masks_validation_sensor_fault() -> None:
    data = spatial_fixture()
    broken = data.x.copy()
    broken[data.split.val[20], 3, 0] = 122.15
    prepared = prepare(replace(data, x=broken))

    # Both innovations touching the corrupt value are unavailable; no clipped
    # version of the corrupt reading is silently treated as event evidence.
    assert not prepared.availability[19, 3]
    assert not prepared.availability[20, 3]
    assert prepared.native_background[19, 3] == 0.0
    assert prepared.native_background[20, 3] == 0.0
    assert prepared.calibration["train_rows"] == 96


def test_train_only_calibration_excludes_sparse_node_without_validation_peeking() -> None:
    data = spatial_fixture()
    sparse_mask = data.mask.copy()
    sparse_mask[data.split.train, 0, 0] = 0.0
    prepared = prepare(replace(data, mask=sparse_mask))

    assert prepared.source_node_indices == tuple(range(1, 12))
    assert prepared.node_ids == tuple(f"n{node}" for node in range(1, 12))
    assert prepared.coords_xy.shape == (11, 2)
    assert prepared.native_background.shape[1] == 11
    assert prepared.calibration["source_nodes"] == 12
    assert prepared.calibration["train_calibrated_nodes"] == 11
    assert prepared.calibration["excluded_nodes"] == [{
        "source_node_index": 0,
        "node_id": "n0",
        "train_observed_values": 0,
        "train_clean_innovation_pairs": 0,
    }]


def test_density_rosters_are_deterministic_unique_and_spatially_spread() -> None:
    coords = spatial_fixture().coords
    first = density_rosters(coords)
    second = density_rosters(coords.copy())

    assert first == second
    assert first["native_full"] == tuple(range(12))
    half = first["geometry_farthest_half"]
    assert len(half) == 6
    assert len(set(half)) == 6
    assert min(coords[list(half), 0]) == 0.0
    assert max(coords[list(half), 0]) == 30.0
    assert min(coords[list(half), 1]) == 0.0
    assert max(coords[list(half), 1]) == 16.0


def test_moving_gaussian_plan_is_seeded_bounded_and_paired_across_amplitudes() -> None:
    source = prepare()
    event = dict(CONFIG["event_process"])
    first = generate_event_plan(
        source.coords_xy, 140, source.sigma_m, 4.0, event, seed=71
    )
    repeated = generate_event_plan(
        source.coords_xy, 140, source.sigma_m, 4.0, event, seed=71
    )
    stronger = generate_event_plan(
        source.coords_xy, 140, source.sigma_m, 6.0, event, seed=71
    )
    different = generate_event_plan(
        source.coords_xy, 140, source.sigma_m, 4.0, event, seed=73
    )

    assert np.array_equal(first.signal, repeated.signal)
    assert np.array_equal(first.active, repeated.active)
    assert np.array_equal(first.centers_xy, repeated.centers_xy, equal_nan=True)
    assert np.array_equal(first.centers_xy, stronger.centers_xy, equal_nan=True)
    assert np.allclose(stronger.signal, first.signal * 1.5)
    assert not np.array_equal(first.signal, different.signal)
    active_centers = first.centers_xy[first.active]
    assert np.all(active_centers >= source.coords_xy.min(axis=0))
    assert np.all(active_centers <= source.coords_xy.max(axis=0))
    assert set(first.quadrants) >= {"inactive"}
    assert np.all(np.isfinite(first.signal))


def test_native_change_diagnostic_is_explicitly_ineligible() -> None:
    row = prepare().native_change
    assert row["native_event_label_available"] is False
    assert row["admission_eligible"] is False
    assert row["windows"] == 71
    assert 0.0 <= row["temporal_jaccard"] <= 1.0
