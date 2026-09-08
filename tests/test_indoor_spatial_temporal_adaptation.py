"""Causal, augmented-AR2 checks for opt-in temporal Q adaptation."""
from __future__ import annotations

import numpy as np

from autorole.data.indoor_spatial_temporal_state import replay_temporal_state


def _case(nodes: int = 3, steps: int = 4):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(steps + 1, nodes))
    actions = np.array([[(step + 1) % nodes, (step + 2) % nodes] for step in range(steps)])
    coefficients = np.array([.37, -.16])
    process = np.array([[.30, .07, .03], [.07, .24, .04], [.03, .04, .28]])[:nodes, :nodes]
    initial = np.eye(3 * nodes) * .45
    initial[:nodes, :nodes] += .04
    measurement = np.linspace(.08, .12, nodes)
    return values, actions, coefficients, process, initial, measurement


def test_ar2_conditional_moment_uses_process_free_projected_prior_exactly():
    values, actions, coefficients, process, initial, measurement = _case()
    result = replay_temporal_state(values[:2], actions[:1], coefficients, process, initial, measurement,
                                   adaptation="full", gamma=1., retain_q_history=True)
    n = len(process)
    i, z = np.eye(n), np.zeros((n, n))
    f = np.block([[i, coefficients[0] * i, coefficients[1] * i],
                  [z, coefficients[0] * i, coefficients[1] * i], [z, i, z]])
    projected_prior = (f @ initial @ f.T)[:n, :n]
    innovation = values[1, actions[0]] - (f @ np.r_[values[0], np.zeros(2 * n)])[actions[0]]
    # Independent joint Gaussian block conditioning of [w, y], not the helper
    # used by the implementation. H G = I on the observed level coordinates.
    chosen = actions[0]
    cross = process[:, chosen]
    s = (projected_prior + process)[np.ix_(chosen, chosen)] + np.diag(measurement[chosen])
    gain = cross @ np.linalg.inv(s)
    mean = gain @ innovation
    oracle = process - gain @ cross.T + np.outer(mean, mean)
    np.testing.assert_allclose(result["q_history"][0], oracle, atol=1e-12, rtol=1e-12)


def test_zero_gamma_and_first_step_predictions_match_fixed_and_q_is_postreceipt():
    values, actions, coefficients, process, initial, measurement = _case()
    fixed = replay_temporal_state(values, actions, coefficients, process, initial, measurement)
    zero = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                 adaptation="full", gamma=0., retain_q_history=True)
    np.testing.assert_allclose(zero["base"], fixed["base"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(zero["final_state"], fixed["final_state"], atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(zero["q_history"], np.broadcast_to(process, zero["q_history"].shape))

    first_fixed = replay_temporal_state(values[:2], actions[:1], coefficients, process, initial, measurement)
    first_adaptive = replay_temporal_state(values[:2], actions[:1], coefficients, process, initial, measurement,
                                           adaptation="full", gamma=1.)
    # The first receipt is assimilated with old Q; its new Q is next-step only.
    np.testing.assert_allclose(first_adaptive["base"], first_fixed["base"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(first_adaptive["final_state"], first_fixed["final_state"], atol=1e-12, rtol=1e-12)
    assert not np.allclose(first_adaptive["final_process_covariance"], process)


def test_adaptation_is_received_only_psd_permutation_and_variance_only_keeps_correlation():
    values, actions, coefficients, process, initial, measurement = _case()
    hidden = values.copy()
    reported = np.zeros_like(hidden, dtype=bool)
    reported[0] = True
    reported[np.arange(1, len(hidden))[:, None], actions] = True
    hidden[~reported] = np.nan
    result = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                   adaptation="full", gamma=.3, retain_q_history=True)
    missing = replay_temporal_state(hidden, actions, coefficients, process, initial, measurement,
                                    adaptation="full", gamma=.3, retain_q_history=True)
    for key in ("base", "final_state", "final_process_covariance", "q_history"):
        np.testing.assert_allclose(result[key], missing[key], atol=1e-12, rtol=1e-12)
    assert min(np.linalg.eigvalsh(q).min() for q in result["q_history"]) >= -1e-10

    variance = replay_temporal_state(values, actions, coefficients, process, initial, measurement,
                                     adaptation="variance_only", gamma=.3, retain_q_history=True)
    correlation = process / np.sqrt(np.outer(np.diag(process), np.diag(process)))
    for q in variance["q_history"]:
        scale = np.sqrt(np.outer(np.diag(q), np.diag(q)))
        np.testing.assert_allclose(q / scale, correlation, atol=1e-12, rtol=1e-12)

    permutation = np.array([2, 0, 1])
    inverse = np.argsort(permutation)
    state_order = np.r_[permutation, permutation + 3, permutation + 6]
    permuted = replay_temporal_state(values[:, permutation], inverse[actions], coefficients,
        process[np.ix_(permutation, permutation)], initial[np.ix_(state_order, state_order)], measurement[permutation],
        adaptation="full", gamma=.3, retain_q_history=True)
    np.testing.assert_allclose(permuted["base"][:, inverse], result["base"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(permuted["q_history"][:, inverse][:, :, inverse], result["q_history"], atol=1e-12, rtol=1e-12)
    assert result["work"]["adaptation_conditional_moment_solves"] == 2 * len(actions)
    assert result["work"]["adaptation_psd_projections"] == len(actions)
    assert result["claims"]["parameter_fitting"] is True


def test_future_received_values_do_not_change_prefix_predictions_or_q():
    values, actions, *parameters = _case(steps=6)
    changed = values.copy()
    changed[4:] += 1000
    for mode in ('variance_only', 'full'):
        first = replay_temporal_state(values, actions, *parameters, adaptation=mode, retain_q_history=True)
        second = replay_temporal_state(changed, actions, *parameters, adaptation=mode, retain_q_history=True)
        np.testing.assert_array_equal(first['base'][:3], second['base'][:3])
        np.testing.assert_array_equal(first['q_history'][:3], second['q_history'][:3])


def test_runner_readiness_never_loads_native_data_or_parent_results(monkeypatch, capsys):
    import importlib.util
    import json
    from pathlib import Path
    import sys
    import autorole.data.indoor_spatial_patterns_loader as loader
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('temporal_adaptation_runner',
        root / 'scripts/data/run_indoor_spatial_temporal_adaptation.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        raise AssertionError('readiness must not access results, sources or output')
    monkeypatch.setattr(loader, 'load_development_campaign', forbidden)
    monkeypatch.setattr(module, '_load_bound_result', forbidden)
    monkeypatch.setattr(module, '_exclusive_json', forbidden)
    assert module.main([]) == 0
    assert json.loads(capsys.readouterr().out) == {
        'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}
