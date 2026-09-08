import numpy as np
import pytest

from autorole.data.indoor_spatial_grouped_causal_bridge import grouped_schedules
from autorole.data.indoor_spatial_patterns_reporting import decode_action_trace, fit_field_model
from autorole.data.indoor_spatial_innovation_covariance import innovation_variants, risk_summary, run_innovation


def example():
    rng = np.random.default_rng(19)
    train = np.cumsum(rng.normal(size=(200, 5)), axis=0)
    model = fit_field_model(train)
    trace = grouped_schedules(30, [model.initial_covariance], count=3)[0]['rotating']
    return train, model, trace, rng.normal(size=(30, 5))


def test_innovation_intervention_changes_only_process_covariance():
    train, base, _, _ = example()
    variants = innovation_variants(train, base)
    raw = fit_field_model(train, covariance_shrinkage=0)
    assert variants['legacy'] is base
    for model in variants.values():
        for key in ('mean', 'alpha', 'initial_covariance', 'measurement_variance'):
            np.testing.assert_array_equal(getattr(model, key), getattr(base, key))
    np.testing.assert_array_equal(variants['empirical'].process_covariance, raw.process_covariance)
    np.testing.assert_array_equal(variants['diagonal'].process_covariance,
                                  np.diag(np.diag(base.process_covariance)))
    assert not np.allclose(variants['empirical'].process_covariance, base.process_covariance)


def test_risk_collection_leaves_parent_predictions_and_summary_exact():
    _, model, trace, values = example()
    kwargs = dict(block_steps=10, retain_squared_error=True)
    parent = decode_action_trace(values, model, trace, 'full_received', **kwargs)
    result = decode_action_trace(values, model, trace, 'full_received',
                                 retain_posterior_variance=True, **kwargs)
    assert parent.summary == result.summary
    np.testing.assert_array_equal(parent.squared_error, result.squared_error)
    assert parent.posterior_variance is None
    assert not result.posterior_variance.flags.writeable
    hidden = values.copy()
    hidden[~trace.actions] += 100
    other = decode_action_trace(hidden, model, trace, 'full_received',
                                retain_posterior_variance=True, **kwargs)
    np.testing.assert_array_equal(result.posterior_variance, other.posterior_variance)


def test_collected_covariance_matches_direct_riccati_recursion():
    _, model, trace, values = example()
    result = decode_action_trace(values, model, trace, 'full_received', block_steps=10,
                                 retain_posterior_variance=True)
    p = model.initial_covariance.copy()
    expected = []
    for mask in trace.actions[1:]:
        p = model.alpha[:, None] * p * model.alpha[None, :] + model.process_covariance
        nodes = np.flatnonzero(mask)
        p = p - p[:, nodes] @ np.linalg.solve(
            p[np.ix_(nodes, nodes)] + np.diag(model.measurement_variance[nodes]), p[nodes])
        p = (p + p.T) / 2
        expected.append(np.diag(p))
    np.testing.assert_allclose(result.posterior_variance, expected, atol=1e-12)


def test_risk_scores_exclude_copied_reporters_and_include_measurement_noise():
    loss = np.array([[999., 2.], [2., 999.]])
    posterior = np.ones((2, 2))
    actions = np.array([[True, True], [True, False], [False, True]])
    row = risk_summary(loss, posterior, actions, np.ones(2))
    assert row['unreported_cells'] == 2
    assert row['sse_over_posterior_variance'] == 2
    assert row['sse_over_target_variance'] == 1
    assert row['target_95_coverage'] == 1
    np.testing.assert_allclose(row['target_gaussian_nll'], .5 * (np.log(4 * np.pi) + 1))
    assert row['per_node'][0]['unreported_cells'] == 1
    actions[:] = True
    with pytest.raises(ValueError):
        risk_summary(loss, posterior, actions, np.ones(2))


def test_small_factorial_replays_parent_and_rejects_changed_parent():
    from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, run_bridge
    from autorole.data.indoor_spatial_bounded_refresh import refresh_trace
    from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
    rng = np.random.default_rng(14)
    names = ['temperature_c', 'humidity_percent']
    native = {n: np.cumsum(rng.normal(size=(400, 7)), axis=0) for n in names}
    rep = {n: rng.normal(size=(65, 7)) for n in names}
    covariance = np.eye(7) + .2
    parent = {'channels': {n: {'train_mean': native[n][:200].mean(axis=0).tolist(),
        'train_scale': native[n][:200].std(axis=0).tolist(),
        'models': {'empirical': {'fit': {'covariance': covariance.tolist()}}}} for n in names}}
    config = {'channels': names, 'rows_per_bin': 1, 'reports_per_step': 3,
              'temporal_shrinkage': .15, 'day_block_steps': 10, 'block_days': [1, 3],
              'bootstrap_samples': 20, 'bootstrap_seed': 7, 'maximum_scheduler_projection_seconds': 300,
              'bytes_per_channel': 4, 'packet_overhead_bytes': 9}
    bridge = {'result': run_bridge(native, rep, parent, config)}
    models = [fit_field_model((native[n][:200] - parent['channels'][n]['train_mean']) /
                             parent['channels'][n]['train_scale']) for n in names]
    attribution = {'result': {'phases': {}}}
    for phase, values in (('selection', {n: v[200:] for n, v in native.items()}), ('replication', rep)):
        steps = len(values[names[0]])
        standard = grouped_schedules(steps, [covariance] * 2, count=3)[0]
        traces = {'old_static': standard['static'],
                  'refresh': refresh_trace(steps, [covariance] * 2, anchor_count=2)[0],
                  'exact_covariance': covariance_schedule(steps, models, count=3, policy='exact_covariance')}
        arms = {}
        for arm, trace in traces.items():
            channels = {}
            for name, model in zip(names, models):
                mean = np.asarray(parent['channels'][name]['train_mean'])
                scale = np.asarray(parent['channels'][name]['train_scale'])
                result = decode_action_trace((values[name] - mean) / scale, model, trace, 'full_received',
                                              block_steps=10, retain_squared_error=True)
                channels[name] = {'full_received': _summary(result.squared_error, trace.actions, scale)}
            arms[arm] = {'channels': channels, 'action_sha256': trace.action_sha256}
        attribution['result']['phases'][phase] = {'arms': arms}
    result = run_innovation(native, rep, parent, bridge, attribution, config)
    assert result['legacy_actions_and_mean_losses_reproduced_exactly']
    assert len(result['phases']['replication']['contrasts']) == 11
    assert result['held_opened'] is False
    assert len({row['work']['steady_reports'] for row in result['phases']['replication']['arms'].values()}) == 1
    from autorole.data.indoor_spatial_coverage_control import run_coverage
    coverage = run_coverage(native, rep, parent, bridge, {'result': result}, config)
    assert coverage['parents_actions_losses_and_risks_reproduced_exactly']
    assert len(coverage['phases']['replication']['arms']) == 6
    for name, row in coverage['phases']['replication']['arms'].items():
        if name.startswith('coverage_'):
            assert max(row['maximum_unreported_age_by_node']) <= 6
    attribution['result']['phases']['selection']['arms']['old_static']['action_sha256'] = 'changed'
    with pytest.raises(ValueError, match='replay differs'):
        run_innovation(native, rep, parent, bridge, attribution, config)


def test_offline_residual_audit_distinguishes_white_and_colored_noise():
    from autorole.data.indoor_spatial_coverage_control import residual_audit
    from autorole.data.indoor_spatial_patterns_reporting import FieldModel
    rng = np.random.default_rng(8)
    white = rng.normal(size=(10000, 5))
    model = FieldModel(np.zeros(5), np.zeros(5), np.eye(5), np.eye(5), np.ones(5) * 1e-5)
    colored = white.copy()
    for t in range(1, len(colored)):
        colored[t] += .8 * colored[t - 1]
    a, b = residual_audit(white, model), residual_audit(colored, model)
    assert max(abs(x) for x in a['lags']['1']['self_correlation']) < .03
    assert min(b['lags']['1']['self_correlation']) > .75
    with pytest.raises(ValueError):
        residual_audit(white[:5], model)
