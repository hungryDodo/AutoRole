import numpy as np
import pytest

from autorole.data.indoor_spatial_rank_replay import replay_rank_belief
from autorole.data.indoor_spatial_temporal_state import replay_temporal_state


def _inputs():
    rng = np.random.default_rng(73)
    values = rng.normal(size=(17, 4))
    actions = np.array([[i % 4, (i + 1) % 4] for i in range(16)])
    qroot = rng.normal(size=(4, 4))
    proot = rng.normal(size=(12, 12))
    return values, actions, [.3, -.1], qroot @ qroot.T + .1 * np.eye(4), proot @ proot.T, np.full(4, .2)


def test_full_rank_matches_existing_dense_ar2_replay():
    args = _inputs()
    dense = replay_temporal_state(*args)
    reduced = replay_rank_belief(*args, rank=12)
    np.testing.assert_allclose(reduced['base'], dense['base'], rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(reduced['final_state'], dense['final_state'], rtol=1e-10, atol=1e-11)
    factor = reduced['final_factor']
    np.testing.assert_allclose(factor @ factor.T, dense['final_covariance'], rtol=1e-10, atol=1e-11)


def test_hidden_values_and_future_values_do_not_enter_recurrence():
    values, actions, *rest = _inputs()
    hidden = values.copy()
    for step, reporters in enumerate(actions):
        hidden[step + 1, np.setdiff1d(np.arange(4), reporters)] = np.nan
    first = replay_rank_belief(values, actions, *rest, rank=3)
    masked = replay_rank_belief(hidden, actions, *rest, rank=3)
    np.testing.assert_array_equal(masked['base'], first['base'])
    future = hidden.copy()
    future[9:] += 1000
    changed = replay_rank_belief(future, actions, *rest, rank=3)
    np.testing.assert_array_equal(changed['base'][:8], first['base'][:8])
    for step, reporters in enumerate(actions):
        np.testing.assert_array_equal(first['base'][step, reporters], values[step + 1, reporters])
    assert first['work']['posterior_factor_scalars'] == 36
    assert first['work']['dense_transition_scalars'] == 144
    assert not first['work']['total_peak_memory_measured']


def test_selected_nan_is_rejected_and_no_report_steps_work():
    values, actions, *rest = _inputs()
    values[1, actions[0, 0]] = np.nan
    with pytest.raises(ValueError):
        replay_rank_belief(values, actions, *rest, rank=3)
    result = replay_rank_belief(values, np.empty((16, 0), dtype=int), *rest, rank=3)
    assert np.isfinite(result['base']).all()
    assert not result['report_mask'].any()
