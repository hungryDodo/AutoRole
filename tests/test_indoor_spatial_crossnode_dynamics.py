import numpy as np
import pytest

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel, fit_crossnode_model, fit_random_walk_model, run_dynamics
from autorole.data.indoor_spatial_patterns_reporting import FieldModel, decode_action_trace, fit_field_model
from autorole.data.indoor_spatial_grouped_causal_bridge import grouped_schedules


def test_full_matrix_adapter_matches_diagonal_filter_and_covariance():
    rng = np.random.default_rng(3)
    base = fit_field_model(rng.normal(size=(200, 5)))
    model = LinearFieldModel(base.mean, np.diag(base.alpha), base.initial_covariance,
                             base.process_covariance, base.measurement_variance)
    trace = grouped_schedules(30, [base.initial_covariance], count=3)[0]['rotating']
    x = rng.normal(size=(30, 5))
    kwargs = dict(block_steps=10, retain_squared_error=True, retain_posterior_variance=True)
    a = decode_action_trace(x, base, trace, 'full_received', **kwargs)
    b = decode_action_trace(x, model, trace, 'full_received', **kwargs)
    np.testing.assert_allclose(a.squared_error, b.squared_error, atol=1e-12)
    np.testing.assert_allclose(a.posterior_variance, b.posterior_variance, atol=1e-12)
    with pytest.raises(ValueError, match='full'):
        model.predict_covariance(np.eye(5), diagonal=True)


def test_crossnode_fit_recovers_known_stable_transition_and_frozen_parameters():
    rng = np.random.default_rng(4)
    transition = np.array([[.6, .2, 0.], [0., .5, .3], [.1, 0., .4]])
    x = np.zeros((10000, 3))
    for t in range(1, len(x)):
        x[t] = transition @ x[t - 1] + rng.normal(size=3) * .1
    base = fit_field_model(x, covariance_shrinkage=0)
    model, audit = fit_crossnode_model(x, base)
    assert audit['accepted']
    np.testing.assert_allclose(model.transition, transition, atol=.03)
    for key in ('mean', 'initial_covariance', 'measurement_variance'):
        np.testing.assert_array_equal(getattr(model, key), getattr(base, key))
    assert not model.transition.flags.writeable
    np.testing.assert_allclose(model.predict_mean(x[:3]), model.mean + (x[:3] - model.mean) @ model.transition.T)


def test_full_matrix_filter_cannot_use_unreported_raw_values(monkeypatch):
    from autorole.data import indoor_spatial_patterns_reporting as reporting
    rng = np.random.default_rng(12)
    a = np.eye(5) * .6 + .04
    model = LinearFieldModel(np.zeros(5), a, np.eye(5), np.eye(5) * .1, np.ones(5) * 1e-5)
    trace = grouped_schedules(30, [np.eye(5)], count=3)[0]['rotating']
    x = rng.normal(size=(30, 5))
    y = x.copy()
    y[~trace.actions] += 100
    snapshots = []
    original = reporting._kalman_update
    def capture(*args):
        result = original(*args)
        snapshots.append(result[0].copy())
        return result
    monkeypatch.setattr(reporting, '_kalman_update', capture)
    reporting.decode_action_trace(x, model, trace, 'full_received', block_steps=10)
    first = np.asarray(snapshots).copy()
    snapshots.clear()
    reporting.decode_action_trace(y, model, trace, 'full_received', block_steps=10)
    np.testing.assert_array_equal(first, snapshots)


def test_rank_deficient_and_unstable_fits_are_rejected_without_clipping():
    rank_deficient = np.tile(np.sin(np.arange(200) / 3)[:, None], (1, 3))
    model, audit = fit_crossnode_model(rank_deficient, fit_field_model(rank_deficient))
    assert model is None and audit['reason'] == 'rank_deficient'
    rng = np.random.default_rng(18)
    x = np.zeros((150, 3))
    for t in range(1, len(x)):
        x[t] = 1.03 * x[t - 1] + rng.normal(size=3)
    model, audit = fit_crossnode_model(x, fit_field_model(x))
    assert model is None and audit['reason'] == 'unstable_transition'
    assert audit['spectral_radius'] >= 1
    with pytest.raises(ValueError):
        LinearFieldModel(np.zeros(3), np.eye(3) * 1.01, np.eye(3), np.eye(3), np.ones(3))


@pytest.mark.parametrize('dynamic_model', ['full_var1', 'fixed_random_walk'])
def test_small_paired_dynamics_matrix_reproduces_parent_and_preserves_work(dynamic_model):
    import json
    from autorole.data.indoor_spatial_bounded_refresh import refresh_trace
    from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, run_bridge
    from autorole.data.indoor_spatial_innovation_covariance import prepare_fields, risk_summary
    from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
    rng = np.random.default_rng(35)
    names = ['temperature_c', 'humidity_percent']
    native, rep = {}, {}
    for n in names:
        x = rng.normal(size=(500, 7))
        for t in range(1, len(x)):
            x[t] += .5 * x[t - 1] + .15 * np.roll(x[t - 1], 1)
        native[n], rep[n] = x[:400], x[400:]
    covariance = np.eye(7) + .2
    empirical = {'channels': {n: {'train_mean': native[n][:200].mean(axis=0).tolist(),
        'train_scale': native[n][:200].std(axis=0).tolist(),
        'models': {'empirical': {'fit': {'covariance': covariance.tolist()}}}} for n in names}}
    config = {'dynamic_model': dynamic_model, 'channels': names, 'rows_per_bin': 1, 'reports_per_step': 3, 'temporal_shrinkage': .15,
              'day_block_steps': 10, 'block_days': [1, 3], 'bootstrap_samples': 20, 'bootstrap_seed': 8,
              'maximum_decoder_projection_seconds': 300, 'bytes_per_channel': 4, 'packet_overhead_bytes': 9}
    bridge = {'result': run_bridge(native, rep, empirical, config)}
    models, splits, scales, _, covariances = prepare_fields(native, rep, empirical, bridge, config)
    coverage = {'result': {'phases': {}}}
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        traces = {'refresh': refresh_trace(steps, covariances, anchor_count=2)[0]}
        for arm, policy in (('exact_legacy', 'exact_covariance'), ('coverage_legacy', 'coverage_covariance')):
            traces[arm] = covariance_schedule(steps, [models[n]['legacy'] for n in names], count=3, policy=policy)
        arms = {}
        for arm, trace in traces.items():
            channels = {}
            for name in names:
                channels[name] = {}
                for q in ('legacy', 'empirical'):
                    m = models[name][q]
                    r = decode_action_trace(splits[name][phase], m, trace, 'full_received', block_steps=10,
                                            retain_squared_error=True, retain_posterior_variance=True)
                    channels[name][q] = {'loss': _summary(r.squared_error, trace.actions, scales[name]),
                        'risk': risk_summary(r.squared_error, r.posterior_variance, trace.actions, m.measurement_variance)}
            arms[arm] = {'channels': channels, 'action_sha256': trace.action_sha256}
        coverage['result']['phases'][phase] = {'arms': arms}
    result = run_dynamics(native, rep, empirical, bridge, coverage, config)
    assert result['parents_actions_losses_and_risks_reproduced_exactly']
    assert result['held_opened'] is False
    assert all(x['accepted'] for x in result['fits'].values())
    for phase in result['phases'].values():
        assert len(phase['contrasts']) == 9
        assert len({r['work']['steady_reports'] for r in phase['arms'].values()}) == 1
    json.dumps(result, allow_nan=False)
    coverage['result']['phases']['selection']['arms']['refresh']['action_sha256'] = 'changed'
    with pytest.raises(ValueError, match='replay differs'):
        run_dynamics(native, rep, empirical, bridge, coverage, config)


def test_random_walk_is_explicit_identity_not_relaxed_VAR_stability():
    rng = np.random.default_rng(42)
    train = np.cumsum(rng.normal(size=(300, 5)), axis=0)
    base = fit_field_model(train)
    model, audit = fit_random_walk_model(train, base)
    assert audit['accepted'] and audit['transition_fitted'] is False
    np.testing.assert_array_equal(model.transition, np.eye(5))
    x = rng.normal(size=(10, 5))
    np.testing.assert_array_equal(model.predict_mean(x), x)
    np.testing.assert_allclose(model.predict_covariance(np.eye(5), diagonal=False), np.eye(5) + model.process_covariance)
    with pytest.raises(ValueError):
        LinearFieldModel(base.mean, np.eye(5) * 1.01, base.initial_covariance,
                         model.process_covariance, base.measurement_variance, fixed_random_walk=True)
    with pytest.raises(ValueError):
        LinearFieldModel(base.mean, np.eye(5), base.initial_covariance,
                         model.process_covariance, base.measurement_variance)
    trace = grouped_schedules(30, [base.initial_covariance], count=3)[0]['rotating']
    source = rng.normal(size=(30, 5))
    offset = np.arange(5) * 8
    kwargs = dict(block_steps=10, retain_squared_error=True, retain_posterior_variance=True)
    a = decode_action_trace(source, model, trace, 'full_received', **kwargs)
    b = decode_action_trace(source + offset, model, trace, 'full_received', **kwargs)
    np.testing.assert_allclose(a.squared_error, b.squared_error, atol=1e-11)
    np.testing.assert_array_equal(a.posterior_variance, b.posterior_variance)
