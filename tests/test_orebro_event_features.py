from __future__ import annotations

import numpy as np

from autorole.data.orebro_3dsen import OrebroExperiment, OrebroExperimentCondition
from autorole.data.orebro_event_features import (
    average_tie_rank,
    bout_amplitudes,
    build_signal_blocks,
    feature_values,
)


def _experiment(duration_s: int = 120) -> OrebroExperiment:
    timestamps = np.arange(0.0, float(duration_s), 0.5)
    base = np.sin(2.0 * np.pi * timestamps / 12.0)
    concentrations = np.column_stack([
        base * (1.0 + node / 27.0) + 0.01 * node for node in range(27)
    ]).astype(np.float32)
    condition = OrebroExperimentCondition(
        1, (2.7, 0.5, 0.9), (1, 0, 1), "small", "off", "closed", "train"
    )
    return OrebroExperiment(
        condition=condition,
        timestamps_s=timestamps,
        concentration_ppm=concentrations,
        temperature_deg_c=np.zeros((len(timestamps), 4), dtype=np.float32),
        humidity_percent=np.zeros((len(timestamps), 4), dtype=np.float32),
        wind_direction_deg=np.zeros(len(timestamps), dtype=np.float32),
        wind_speed_m_s=np.zeros(len(timestamps), dtype=np.float32),
        protocol_phase=np.zeros(len(timestamps), dtype=np.int8),
    )


def test_bout_state_is_continuous_across_window_boundaries() -> None:
    experiment = _experiment()
    blocks_30 = build_signal_blocks(
        experiment,
        window_seconds=30,
        minimum_sample_coverage=0.98,
        raw_half_life_s=2.5,
        derivative_half_life_s=0.3,
    )
    blocks_60 = build_signal_blocks(
        experiment,
        window_seconds=60,
        minimum_sample_coverage=0.98,
        raw_half_life_s=2.5,
        derivative_half_life_s=0.3,
    )
    assert len(blocks_30) == 4
    assert len(blocks_60) == 2
    for node in range(27):
        fine = np.concatenate([block.bout_amplitudes[node] for block in blocks_30])
        coarse = np.concatenate([block.bout_amplitudes[node] for block in blocks_60])
        assert np.array_equal(fine, coarse)


def test_author_port_bout_amplitudes_are_finite_nonnegative_and_causal() -> None:
    signal = np.asarray([0, 0, 1, 3, 2, 1, 0, 2, 4, 1, 0], dtype=np.float64)
    original = bout_amplitudes(
        signal,
        sample_rate_hz=2.0,
        raw_half_life_s=0.5,
        derivative_half_life_s=0.3,
    )
    poison = np.concatenate([signal, np.asarray([1000.0, -1000.0])])
    extended = bout_amplitudes(
        poison,
        sample_rate_hz=2.0,
        raw_half_life_s=0.5,
        derivative_half_life_s=0.3,
    )
    assert np.all(np.isfinite(original))
    assert np.all(original >= 0.0)
    assert np.array_equal(extended[: len(original)], original)


def test_rank_fusion_is_tie_stable_and_node_id_neutral() -> None:
    tied = np.asarray([0.0] * 9 + [1.0] * 9 + [2.0] * 9)
    ranks = average_tie_rank(tied)
    assert np.all(ranks[:9] == ranks[0])
    assert np.all(ranks[9:18] == ranks[9])
    assert np.all(ranks[18:] == ranks[18])
    assert ranks[0] < ranks[9] < ranks[18]

    block = build_signal_blocks(
        _experiment(60),
        window_seconds=30,
        minimum_sample_coverage=0.98,
        raw_half_life_s=2.5,
        derivative_half_life_s=0.3,
    )[0]
    values = feature_values(
        block,
        "variance_bout_rank_fusion",
        bout_threshold=0.01,
        variance_weight=0.5,
    )
    assert values.shape == (27,)
    assert np.all(np.isfinite(values))
    assert not values.flags.writeable
