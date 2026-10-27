import numpy as np
import pytest

from autorole.data.paid_timeline import simulate


def _provider(tick, selected):
    return np.array([[.1, .2, .7] if node == 0 else [.7, .2, .1] for node in selected])


def test_bootstrap_is_shared_and_delays_are_causal():
    k1 = simulate(_provider, 3, 1, [0, 0, 0])
    k2 = simulate(_provider, 2, 2, [1, 0, 0])
    assert np.flatnonzero(k1["action_mask"][0]).tolist() == [0]
    assert [np.flatnonzero(row).tolist() for row in k2["action_mask"]] == [[0, 1], [0, 2]]
    assert k2["decision_cache_source_tick"][0].tolist() == [-1, -1, -1]
    assert k2["cache_source_tick"][0].tolist() == [-1, 0, -1]


def test_provider_cannot_poison_current_future_or_unselected_selection():
    calls = []
    def provider(tick, selected):
        calls.append((tick, selected)); return np.full((len(selected), 3), 1 / 3)
    result = simulate(provider, 4, 1, [0, 0, 0])
    assert calls == [(0, (0,)), (1, (1,)), (2, (2,)), (3, (0,))]
    assert result["action_mask"].sum(axis=1).tolist() == [1, 1, 1, 1]


def test_value_cut_ignores_confidence_but_readout_uses_reports_and_pending_is_charged():
    result = simulate(_provider, 2, 2, [1, 1, 1], policy="value_cut")
    assert np.all(result["decision_confidence"] == 1 / 3)
    assert not np.allclose(result["readout"][1], [1 / 3, 1 / 3, 1 / 3])
    assert result["cost"]["selected_windows"] == 4 and result["cost"]["pending_reports_at_end"] > 0


def test_static_ties_stale_weights_and_validation():
    result = simulate(_provider, 4, 1, [0, 1, 1], policy="static", subset=[2])
    assert [np.flatnonzero(mask).tolist() for mask in result["action_mask"]] == [[2], [2], [2], [2]]
    assert result["cost"]["membership_state_changes"] >= 1
    with pytest.raises(ValueError): simulate(lambda t, s: np.zeros((len(s), 3)), 1, 1, [0, 0, 0])
    with pytest.raises(ValueError): simulate(_provider, 1, 4, [0, 0, 0])
    with pytest.raises(ValueError): simulate(_provider, 32768, 1, [0, 0, 0])


def test_current_future_and_unselected_values_cannot_change_current_dynamic_action():
    def provider_a(tick, selected): return np.tile([.9, .05, .05], (len(selected), 1))
    def provider_b(tick, selected):
        assert all(node in range(3) for node in selected)
        return np.tile([.01, .01, .98] if tick == 3 else [.9, .05, .05], (len(selected), 1))
    left = simulate(provider_a, 5, 1, [0, 0, 0])
    right = simulate(provider_b, 5, 1, [0, 0, 0])
    assert np.array_equal(left["action_mask"][3], right["action_mask"][3])
    assert np.array_equal(left["action_mask"][:3], np.eye(3, dtype=bool))


def test_value_cut_trajectory_ignores_posteriors_but_readout_does_not():
    low = simulate(lambda t, s: np.tile([.98, .01, .01], (len(s), 1)), 5, 1, [0, 0, 0], policy="value_cut")
    high = simulate(lambda t, s: np.tile([.01, .01, .98], (len(s), 1)), 5, 1, [0, 0, 0], policy="value_cut")
    assert np.array_equal(low["action_mask"], high["action_mask"])
    assert not np.allclose(low["readout"], high["readout"])


def test_age_weighted_readout_and_delayed_report_accounting():
    def provider(tick, selected):
        return np.array([[1., 0., 0.] if node == 0 else [0., 1., 0.] if node == 1 else [0., 0., 1.] for node in selected])
    aged = simulate(provider, 2, 1, [0, 0, 0])
    assert np.allclose(aged["readout"][1], [1 / 3, 2 / 3, 0])
    delayed = simulate(provider, 3, 2, [1, 1, 1])
    assert delayed["cost"]["pending_reports_at_end"] == 2
    assert delayed["cost"]["unique_reports_delivered_by_lastdeadline"] == 4


def test_first_prior_budget_static_and_unequal_delay_decision_boundary():
    prior = [2., 1., 1.]
    first = simulate(_provider, 1, 1, [1, 1, 1], prior=prior)
    assert np.allclose(first["readout"][0], [.5, .25, .25])
    for budget in (1, 2, 3):
        dynamic = simulate(_provider, 4, budget, [0, 1, 0])
        assert np.all(dynamic["action_mask"].sum(axis=1) == budget)
        for tick, source in enumerate(dynamic["decision_cache_source_tick"]):
            assert np.all(source[source >= 0] <= tick - 1)
    static = simulate(_provider, 2, 2, [0, 0, 0], policy="static", subset=[1, 2])
    assert np.flatnonzero(static["action_mask"][0]).tolist() == [1, 2]
