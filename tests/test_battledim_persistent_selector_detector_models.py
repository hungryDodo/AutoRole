from __future__ import annotations

import numpy as np
import pytest

from autorole.data.battledim_persistent_selector_detector_models import (
    CURRENT,
    DETECTOR_ROSTER,
    LAGGED,
    PERSISTENT,
    build_selector_roster,
    fit_detector,
    selector_switch_work,
    transform_detector_stream,
    _window_limited_cusum,
)


def _scores(steps: int = 120, nodes: int = 8) -> np.ndarray:
    time = np.arange(steps, dtype=np.float64)
    return np.stack(
        [np.sin(time * (node + 1) * 0.13) + node * 0.01 for node in range(nodes)],
        axis=1,
    )


def test_persistent_selectors_use_prior_scores_and_bound_switching() -> None:
    scores = _scores()
    roster = build_selector_roster(scores, reports_per_step=4, static_subset=(0, 1, 2, 3))

    assert np.array_equal(roster[LAGGED][1], np.sort(roster[CURRENT][0]))
    rates = [selector_switch_work(roster[name])["selection_change_rate"] for name in PERSISTENT]
    assert rates[0] <= 1 / 6 + 1e-12
    assert rates[1] <= 1 / 12 + 1e-12
    assert rates[2] <= 1 / 72 + 1e-12

    poisoned = scores.copy()
    poisoned[50] += np.arange(scores.shape[1]) * 1000.0
    changed = build_selector_roster(poisoned, reports_per_step=4, static_subset=(0, 1, 2, 3))
    for name in (LAGGED, *PERSISTENT):
        np.testing.assert_array_equal(roster[name][:51], changed[name][:51])


def test_switch_work_counts_replaced_reporters_without_double_counting() -> None:
    selected = np.asarray(
        [[0, 1, 2], [0, 1, 2], [0, 2, 3], [3, 4, 5], [3, 4, 5]], dtype=np.int16
    )
    work = selector_switch_work(selected)

    assert work["selection_change_steps"] == 2
    assert work["replaced_reporters"] == 3
    assert work["minimum_dwell_steps"] == 1


@pytest.mark.parametrize("name", DETECTOR_ROSTER)
def test_detector_fit_and_transform_are_prefix_causal_and_partition_reset(name: str) -> None:
    raw = np.linspace(0.0, 2.0, 40)
    mask = np.zeros(40, dtype=bool)
    mask[:18] = True
    fit = fit_detector(name, raw, mask)
    baseline = transform_detector_stream(raw, fit, partitions=((0, 20), (20, 40)))

    poisoned = raw.copy()
    poisoned[30:] += 1000.0
    changed = transform_detector_stream(poisoned, fit, partitions=((0, 20), (20, 40)))
    np.testing.assert_array_equal(baseline[:30], changed[:30])

    isolated = transform_detector_stream(raw, fit, partitions=((20, 40),))
    np.testing.assert_array_equal(baseline[20:], isolated[20:])
    assert np.all(np.isfinite(baseline))
    assert np.all(baseline >= 0.0)


def test_windowed_and_cusum_detectors_accumulate_repeated_not_future_evidence() -> None:
    raw = np.asarray([0.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    mask = np.asarray([True, True, False, False, False, False])

    window_fit = fit_detector(DETECTOR_ROSTER[1], raw, mask)
    windowed = transform_detector_stream(raw, window_fit, partitions=((0, 6),))
    cusum_fit = fit_detector(DETECTOR_ROSTER[2], raw, mask)
    cusum = transform_detector_stream(raw, cusum_fit, partitions=((0, 6),))

    assert windowed[2] > windowed[1]
    assert windowed[4] > windowed[2]
    assert cusum[2] > cusum[1]
    assert cusum[4] > cusum[2]


def test_window_limited_cusum_matches_all_legal_suffix_sums() -> None:
    values = np.asarray([0.1, 1.5, 0.2, 2.0, 0.0], dtype=np.float64)
    drift = 0.5
    window = 3
    expected = []
    increments = values - drift
    for stop in range(1, len(values) + 1):
        starts = range(max(0, stop - window), stop)
        expected.append(max(0.0, *(float(np.sum(increments[start:stop])) for start in starts)))

    np.testing.assert_allclose(_window_limited_cusum(values, window, drift), expected)
