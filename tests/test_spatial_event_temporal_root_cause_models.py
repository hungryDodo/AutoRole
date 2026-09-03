from __future__ import annotations

import numpy as np

from autorole.data.spatial_event_task import PreparedSpatialSource
from autorole.data.spatial_event_temporal_root_cause_models import (
    MODEL_NAMES,
    fit_temporal_root_cause_models,
    materialize_contiguous_temporal_blocks,
    temporal_root_cause_codes,
)


def _source() -> PreparedSpatialSource:
    steps, nodes = 400, 6
    rng = np.random.default_rng(91)
    raw = np.zeros((steps, nodes), dtype=np.float64)
    noise = rng.normal(scale=0.6, size=raw.shape)
    for step in range(1, steps):
        raw[step] = 0.68 * raw[step - 1] + noise[step]
    available = np.ones_like(raw, dtype=bool)
    available[::31, 2] = False
    raw[~available] = 0.0
    return PreparedSpatialSource(
        source_id="fixture", channel="temperature",
        node_ids=tuple(f"n{node}" for node in range(nodes)),
        source_node_indices=tuple(range(nodes)),
        coords_xy=np.column_stack((np.arange(nodes), np.arange(nodes) % 2)),
        native_background=np.zeros((80, nodes)),
        resampled_background=np.zeros((80, nodes)),
        availability=np.ones((80, nodes), dtype=bool),
        train_pair_availability_rate=np.mean(available, axis=0),
        train_innovation_pools=tuple(raw[:, node] for node in range(nodes)),
        validation_steps=np.arange(80), sigma_m=1.0,
        calibration={}, native_change={},
        train_raw_innovations=raw,
        train_pair_available=available,
        train_innovation_steps=np.arange(1000, 1000 + steps),
    )


def test_contiguous_blocks_keep_order_and_fit_only_the_prefix() -> None:
    source = _source()
    blocks = materialize_contiguous_temporal_blocks(source)
    assert len(blocks.calibration_steps) == 320
    assert len(blocks.tune_steps) == 80
    assert blocks.calibration_steps[-1] + 1 == blocks.tune_steps[0]
    assert blocks.diagnostics["validation_rows_used"] == 0
    assert blocks.diagnostics["test_rows_used"] == 0
    assert blocks.diagnostics["calibration_lag_one_mean"] > 0.5
    assert blocks.diagnostics["tune_lag_one_mean"] > 0.5

    poisoned = _source()
    poisoned.train_raw_innovations[350:] = 1.0e6
    repeated = materialize_contiguous_temporal_blocks(poisoned)
    assert np.array_equal(blocks.calibration_background, repeated.calibration_background)


def test_parallel_models_include_iid_negative_control_and_contiguous_families() -> None:
    blocks = materialize_contiguous_temporal_blocks(_source())
    models = fit_temporal_root_cause_models(
        blocks.calibration_background, blocks.calibration_availability, iid_seed=202609307,
    )
    assert tuple(model.name for model in models) == MODEL_NAMES
    assert len({model.model_sha256 for model in models}) == len(models)
    assert models[0].fit_background == "iid_resampled"
    assert all(model.fit_background == "contiguous" for model in models[1:])
    assert 0.4 < np.mean(models[-1].ar1_phi) < 0.9


def test_iid_negative_control_is_keyed_by_source_node_across_density_subsets() -> None:
    blocks = materialize_contiguous_temporal_blocks(_source())
    full = fit_temporal_root_cause_models(
        blocks.calibration_background, blocks.calibration_availability,
        iid_seed=202609307, node_keys=(10, 11, 12, 13, 14, 15),
    )[0]
    subset = fit_temporal_root_cause_models(
        blocks.calibration_background[:, [1, 4]],
        blocks.calibration_availability[:, [1, 4]],
        iid_seed=202609307, node_keys=(11, 14),
    )[0]
    assert subset.calibration_center == (
        full.calibration_center[1], full.calibration_center[4],
    )
    assert subset.calibration_scale == (
        full.calibration_scale[1], full.calibration_scale[4],
    )


def test_observed_nonfinite_contiguous_innovation_fails_closed() -> None:
    source = _source()
    source.train_raw_innovations[350, 1] = np.inf
    with np.testing.assert_raises_regex(ValueError, "must be finite"):
        materialize_contiguous_temporal_blocks(source)


def test_inner_split_rejects_a_late_station_before_model_fitting() -> None:
    source = _source()
    source.train_pair_available[:330, 2] = False
    with np.testing.assert_raises_regex(ValueError, "undercovers"):
        materialize_contiguous_temporal_blocks(source)


def test_mechanisms_are_causal_missing_aware_and_combined_has_fast_path() -> None:
    blocks = materialize_contiguous_temporal_blocks(_source())
    models = fit_temporal_root_cause_models(
        blocks.calibration_background, blocks.calibration_availability, iid_seed=202609307,
    )
    observations = blocks.tune_background.copy()
    availability = blocks.tune_availability.copy()
    observations[12, 0] += 4.0
    outputs = {
        model.name: temporal_root_cause_codes(observations, availability, model)
        for model in models
    }
    assert outputs[MODEL_NAMES[3]][12, 0] >= outputs[MODEL_NAMES[1]][12, 0]
    for codes in outputs.values():
        assert codes.dtype == np.uint8
        assert np.all(codes[~availability] == 255)

    poisoned = observations.copy()
    poisoned[50:] = -4.0
    for model in models:
        before = temporal_root_cause_codes(observations, availability, model)
        after = temporal_root_cause_codes(poisoned, availability, model)
        assert np.array_equal(before[:50], after[:50])

    invalid = observations.copy()
    invalid[4, 1] = np.nan
    with np.testing.assert_raises_regex(ValueError, "inference arrays"):
        temporal_root_cause_codes(invalid, availability, models[0])
