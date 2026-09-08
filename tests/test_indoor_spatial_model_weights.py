import numpy as np
import pytest

from autorole.data.indoor_spatial_model_weights import predictive_log_density, model_weights, mix_predictions
from autorole.data.indoor_spatial_patterns_reporting import decode_action_trace, fit_field_model
from autorole.data.indoor_spatial_grouped_causal_bridge import grouped_schedules


def test_predictive_density_matches_scalar_and_correlated_gaussian():
    assert predictive_log_density(np.array([2.]), np.array([[4.]]), np.array([4.])) == pytest.approx(
        -.5 * (np.log(2 * np.pi * 4) + 1))
    covariance = np.array([[2., .4], [.4, 3.]])
    mean, value = np.array([1., -1.]), np.array([2., 2.])
    delta = value - mean
    expected = -.5 * (2 * np.log(2 * np.pi) + np.log(np.linalg.det(covariance)) + delta @ np.linalg.inv(covariance) @ delta)
    assert predictive_log_density(mean, covariance, value) == pytest.approx(expected)
    with pytest.raises(ValueError):
        predictive_log_density(mean, -covariance, value)


def test_weights_match_direct_update_prefix_and_permutation():
    scores = np.random.default_rng(4).normal(size=(30, 3))
    weights = model_weights(scores, alpha=.99, floor=.001 / 3)
    p = np.ones(3) / 3
    expected = []
    for score in scores:
        prior = p ** .99 + .001 / 3
        p = prior * np.exp(score)
        p /= p.sum()
        expected.append(p.copy())
    np.testing.assert_allclose(weights, expected)
    np.testing.assert_array_equal(weights[:8], model_weights(scores[:8], alpha=.99, floor=.001 / 3))
    np.testing.assert_allclose(weights[:, [2, 0, 1]], model_weights(scores[:, [2, 0, 1]], alpha=.99, floor=.001 / 3))
    extreme = model_weights(np.array([[1e8, -1e8], [-1e8, 1e8]]), alpha=.99, floor=.001 / 2)
    np.testing.assert_array_equal(extreme, [[1, 0], [0, 1]])
    np.testing.assert_allclose(model_weights(np.zeros((8, 3)), alpha=1, floor=.001 / 3), 1 / 3)


def test_diagnostics_preserve_parent_outputs_and_exclude_hidden_values():
    rng = np.random.default_rng(12)
    m = fit_field_model(rng.normal(size=(200, 5)))
    trace = grouped_schedules(30, [m.initial_covariance], count=3)[0]['rotating']
    source = rng.normal(size=(30, 5))
    kwargs = dict(block_steps=10, retain_squared_error=True, retain_posterior_variance=True)
    old = decode_action_trace(source, m, trace, 'full_received', **kwargs)
    new = decode_action_trace(source, m, trace, 'full_received', retain_predictive_diagnostics=True, **kwargs)
    assert old.summary == new.summary
    np.testing.assert_array_equal(old.squared_error, new.squared_error)
    np.testing.assert_array_equal(old.posterior_variance, new.posterior_variance)
    np.testing.assert_allclose((new.predictions - source[1:]) ** 2, new.squared_error)
    assert not new.predictions.flags.writeable and not new.received_log_density.flags.writeable
    corrupted = source.copy()
    corrupted[~trace.actions] += 100
    other = decode_action_trace(corrupted, m, trace, 'full_received', retain_predictive_diagnostics=True, **kwargs)
    np.testing.assert_array_equal(new.predictions, other.predictions)
    np.testing.assert_array_equal(new.received_log_density, other.received_log_density)
    selected = np.flatnonzero(trace.actions[1])
    p = m.predict_covariance(m.initial_covariance, diagonal=False)
    expected = predictive_log_density(m.predict_mean(source[0])[selected],
        p[np.ix_(selected, selected)] + np.diag(m.measurement_variance[selected]), source[1, selected])
    assert new.received_log_density[0] == expected
    assert old.predictions is old.received_log_density is None


def test_mixture_averages_predictions_not_squared_losses():
    predictions = np.array([[[1., 3.], [4., 8.]]])
    weights = np.array([[.25, .75]])
    np.testing.assert_allclose(mix_predictions(predictions, weights), [[2.5, 7]])
    with pytest.raises(ValueError):
        mix_predictions(predictions, weights * 2)


def test_small_model_identification_matrix_preserves_parents_and_cost_boundary():
    import json
    from autorole.data.indoor_spatial_crossnode_dynamics import fit_crossnode_model, fit_random_walk_model
    from autorole.data.indoor_spatial_bounded_refresh import refresh_trace
    from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, run_bridge
    from autorole.data.indoor_spatial_innovation_covariance import prepare_fields, risk_summary
    from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
    from autorole.data.indoor_spatial_model_identification import run_identification
    rng = np.random.default_rng(35)
    names = ['temperature_c', 'humidity_percent']
    native, rep = {}, {}
    for name in names:
        x = rng.normal(size=(500, 7))
        for t in range(1, len(x)):
            x[t] += .5 * x[t - 1] + .15 * np.roll(x[t - 1], 1)
        native[name], rep[name] = x[:400], x[400:]
    empirical = {'channels': {n: {'train_mean': native[n][:200].mean(axis=0).tolist(),
        'train_scale': native[n][:200].std(axis=0).tolist(),
        'models': {'empirical': {'fit': {'covariance': (np.eye(7) + .2).tolist()}}}} for n in names}}
    config = {'channels': names, 'rows_per_bin': 1, 'reports_per_step': 3, 'temporal_shrinkage': .15,
              'day_block_steps': 10, 'block_days': [1, 3], 'bootstrap_samples': 20, 'bootstrap_seed': 8,
              'maximum_filter_projection_seconds': 300, 'bytes_per_channel': 4, 'packet_overhead_bytes': 9}
    bridge = {'result': run_bridge(native, rep, empirical, config)}
    models, splits, scales, _, covariances = prepare_fields(native, rep, empirical, bridge, config)
    bank = {}
    for name in names:
        base = models[name]['empirical']
        train = (native[name][:200] - empirical['channels'][name]['train_mean']) / scales[name]
        bank[name] = {'diagonal': base, 'var': fit_crossnode_model(train, base)[0], 'rw': fit_random_walk_model(train, base)[0]}
    parents = {expert: {'result': {'phases': {}}} for expert in ('diagonal', 'var', 'rw')}
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        traces = {'coverage_legacy': covariance_schedule(steps, [models[n]['legacy'] for n in names], count=3, policy='coverage_covariance'),
                  'refresh': refresh_trace(steps, covariances, anchor_count=2)[0]}
        for expert, parent in parents.items():
            arms = {}
            for arm, trace in traces.items():
                channels = {}
                for name in names:
                    model = bank[name][expert]
                    d = decode_action_trace(splits[name][phase], model, trace, 'full_received', block_steps=10,
                                            retain_squared_error=True, retain_posterior_variance=True)
                    key = {'diagonal': 'empirical', 'var': 'var_joint', 'rw': 'rw_joint'}[expert]
                    channels[name] = {key: {'loss': _summary(d.squared_error, trace.actions, scales[name]),
                        'risk': risk_summary(d.squared_error, d.posterior_variance, trace.actions, model.measurement_variance)}}
                arms[arm] = {'channels': channels, 'action_sha256': trace.action_sha256}
            parent['result']['phases'][phase] = {'arms': arms}
    result = run_identification(native, rep, empirical, bridge, parents, config)
    assert result['parents_reproduced_exactly'] and result['held_opened'] is False
    assert result['compute_boundary']['filters_per_channel_mixture'] == 3
    assert result['compute_boundary']['filters_per_channel_static'] == 1
    for phase in result['phases'].values():
        for arm in phase['arms'].values():
            assert len(arm['contrasts']) == 4
            for channel in arm['channels'].values():
                assert all(v['reported_normalized_mse'] == 0 for v in channel['variants'].values())
                for summary in channel['weights'].values():
                    assert sum(summary['mean_weights']) == pytest.approx(1)
    json.dumps(result, allow_nan=False)
    parents['rw']['result']['phases']['selection']['arms']['refresh']['action_sha256'] = 'changed'
    with pytest.raises(ValueError, match='replay differs'):
        run_identification(native, rep, empirical, bridge, parents, config)

    # Same frozen bank and evaluator, but now change only the reporting information cut.
    from autorole.data.indoor_spatial_local_access import run_local_access
    access = run_local_access(native, rep, empirical, bridge, {'result': result}, config)
    assert access['parent_coverage_reproduced_exactly'] and access['held_opened'] is False
    for phase in access['phases'].values():
        assert len(phase['contrasts']) == 4
        for arm in phase['arms'].values():
            for channel in arm['channels'].values():
                assert all(v['reported_normalized_mse'] == 0 for v in channel['variants'].values())
    json.dumps(access, allow_nan=False)
    guarded = run_local_access(native, rep, empirical, bridge, {'result': result},
        dict(config, coverage_guard=True), {'result': access})
    assert guarded['unguarded_parent_reproduced_exactly']
    for phase in guarded['phases'].values():
        assert len(phase['contrasts']) == 8
        assert phase['arms']['current']['work']['unreported_age_p95'] <= 6
        assert phase['arms']['lagged']['work']['unreported_age_p95'] <= 6
    json.dumps(guarded, allow_nan=False)
    from autorole.data.indoor_spatial_counterfactual import run_counterfactual
    counter = run_counterfactual(native, rep, empirical, bridge, {'result': result},
        dict(config, probe_stride=2, maximum_projection_seconds=300))
    assert counter['parent_all_bin_replay_exact'] and counter['held_opened'] is False
    assert counter['subset_count'] == 35 and counter['reserved_subset_count'] == 15
    for phase in counter['phases'].values():
        for probe in phase['probes']:
            assert (probe['step'] - 1) % 2 == 0
            for scope, decoders in probe['scopes'].items():
                for choices in decoders.values():
                    assert sum(choices['hindsight']['mse_by_channel']) <= sum(choices['coverage']['mse_by_channel']) + 1e-12
                    if scope == 'reserved':
                        assert all((probe['step'] - 1) % 7 in row['nodes'] for row in choices.values())
    json.dumps(counter, allow_nan=False)
    copy = run_counterfactual(native, rep, empirical, bridge, {'result': result},
        dict(config, probe_stride=2, maximum_projection_seconds=300, copy_only_control=True), {'result': counter})
    assert copy['original_probes_replayed_exactly']
    for phase in copy['phases'].values():
        for probe in phase['probes']:
            for scope in probe['scopes'].values():
                choices = scope['uniform_copy']
                np.testing.assert_allclose(sum(choices['receiver_error']['mse_by_channel']),
                    sum(choices['hindsight']['mse_by_channel']), atol=1e-12, rtol=1e-12)
                # Same fixed actions for each full/copy contrast except its own oracle.
                for method in ('coverage', 'local', 'receiver_error', 'receiver_displacement', 'nominal_covariance'):
                    assert choices[method]['nodes'] == scope['uniform'][method]['nodes']
    json.dumps(copy, allow_nan=False)
    risk = run_counterfactual(native, rep, empirical, bridge, {'result': result},
        dict(config, probe_stride=2, maximum_projection_seconds=300, predictive_risk_control=True), {'result': counter})
    assert risk['original_probes_replayed_exactly'] and risk['predictive_risk_control']
    for phase in risk['phases'].values():
        for probe in phase['probes']:
            for scope in ('all', 'reserved'):
                for key in ('predictive_full', 'predictive_within'):
                    audit = probe['predictive_risk'][scope][key]['selected']
                    assert sum(audit[key]['predicted_mse_by_channel']) <= sum(audit['coverage']['predicted_mse_by_channel']) + 1e-12
                    if scope == 'reserved':
                        assert (probe['step'] - 1) % 7 in probe['scopes'][scope]['uniform'][key]['nodes']
    json.dumps(risk, allow_nan=False)
    counter['phases']['selection']['probes'][0]['step'] = 999
    with pytest.raises(ValueError, match='probe replay differs'):
        run_counterfactual(native, rep, empirical, bridge, {'result': result},
            dict(config, probe_stride=2, maximum_projection_seconds=300, predictive_risk_control=True), {'result': counter})
    with pytest.raises(ValueError, match='probe replay differs'):
        run_counterfactual(native, rep, empirical, bridge, {'result': result},
            dict(config, probe_stride=2, maximum_projection_seconds=300, copy_only_control=True), {'result': counter})
    from autorole.data.indoor_spatial_ensemble_schedule import run_ensemble_schedule
    matched = run_ensemble_schedule(native, rep, empirical, bridge, {'result': result},
        dict(config, maximum_projection_seconds=300))
    assert matched['parent_coverage_reproduced_exactly'] and not matched['held_opened']
    for phase in matched['phases'].values():
        assert phase['selected_schedule_frozen_from_selection'] == matched['selected_on_sample00']
        for arm in phase['arms'].values():
            assert sum(arm['work']['per_node_report_counts']) == arm['work']['steady_reports']
            assert arm['work']['steady_reports'] == 3 * arm['work']['steady_steps']
            assert arm['work']['schedule_control_bytes'] == 0
        assert phase['arms']['ensemble_coverage']['work']['unreported_age_p95'] <= 6
    json.dumps(matched, allow_nan=False)
    from autorole.data.indoor_spatial_shared_residual import run_shared_residual, audit_shared_residual
    positions = rng.normal(size=(7, 2))
    learned_config = dict(config, maximum_projection_seconds=300, hidden=4, updates=2, batch_size=8,
        learning_rate=.001, seeds=[8], mask_seed=9)
    learned = run_shared_residual(native, rep, empirical, bridge, {'result': matched},
        learned_config, positions)
    assert learned['parent_reproduced_exactly'] and not learned['held_opened']
    for phase in learned['phases'].values():
        for schedule in phase.values():
            for arm in schedule['arms'].values():
                assert all(c['reported_normalized_mse'] == 0 for c in arm['seed_mean_channels'].values())
    json.dumps(learned, allow_nan=False)
    audit = audit_shared_residual(native, rep, empirical, bridge, {'result': learned}, learned_config, positions)
    assert audit['restored_eval_exact'] and audit['training_masks_exact'] and audit['new_optimization_steps'] == 0
    centered = run_shared_residual(native, rep, empirical, bridge, {'result': matched},
        dict(learned_config, history_centering=True, primary_arm='nonlinear'), positions, {'result': learned})
    assert centered['history_centering'] and centered['uncentered_parent_restored_exactly']
    assert centered['primary_arm_rule'] == 'predeclared' and centered['selected_on_sample00'] == 'nonlinear'
    for phase in centered['phases'].values():
        for schedule in phase.values():
            assert all(arm + '_vs_uncentered' in schedule['contrasts'] for arm in ('linear', 'nonlinear', 'no_current'))
    json.dumps(centered, allow_nan=False)
    from autorole.data.indoor_spatial_exact_linear import run_exact_linear
    exact = run_exact_linear(native, rep, empirical, bridge, {'absolute': {'result': learned}, 'centered': {'result': centered}},
        dict(learned_config, svd_rcond=1e-10), positions)
    assert exact['parent_replay_exact'] and exact['native_affine_max_difference'] < 1e-6
    assert exact['feature_columns'] == 24 and not exact['held_opened']
    for fit in exact['fits'].values():
        assert fit['normal_equation_residual_max'] < 1e-8
    json.dumps(exact, allow_nan=False)
    mask_matched = run_exact_linear(native, rep, empirical, bridge, {'absolute': {'result': learned}, 'centered': {'result': centered}},
        dict(learned_config, svd_rcond=1e-10), positions, {'result': exact})
    assert mask_matched['mixture_parent_replay_exact'] and mask_matched['training_mask_control']
    for name, fit in mask_matched['fits'].items():
        np.testing.assert_allclose(fit['train_mse'], fit['train_loss_by_mask'][name])
        assert fit['fit_rows'] * 3 == exact['fits']['centered']['fit_rows']
    json.dumps(mask_matched, allow_nan=False)
    from autorole.data.indoor_spatial_affine_support import audit_affine_support
    support = audit_affine_support(native, rep, empirical, bridge, {'result': learned}, {'result': exact},
        {'result': mask_matched}, learned_config, positions)
    assert support['saved_eval_exact'] and support['training_masks_and_losses_exact']
    assert support['new_residual_fits'] == 0 and not support['held_opened']
    json.dumps(support, allow_nan=False)
    channel = run_exact_linear(native, rep, empirical, bridge, {'absolute': {'result': learned}, 'centered': {'result': centered}},
        dict(learned_config, svd_rcond=1e-10, channel_control=True), positions, {'result': exact})
    assert channel['channel_control'] and channel['mixture_parent_replay_exact']
    assert {k: v['parameter_count'] for k, v in channel['fits'].items()} == {'separate': 30, 'tied': 15, 'separate_no_current': 28}
    json.dumps(channel, allow_nan=False)
    from autorole.data.indoor_spatial_residual_regimes import run_residual_regimes
    regimes = run_residual_regimes(native, rep, empirical, bridge, {'result': centered}, learned_config, positions)
    assert regimes['parent_replay_exact'] and regimes['all_partitions_additive'] and regimes['no_exclusions']
    assert regimes['new_residual_fits'] == 0 and not regimes['held_opened']
    json.dumps(regimes, allow_nan=False)
    calibrated = run_residual_regimes(native, rep, empirical, bridge, {'result': centered},
        dict(learned_config, calibration_control=True), positions)
    assert calibrated['training_masks_exact'] and calibrated['calibration_before_evaluation']
    for arm, fits in calibrated['calibration_fits'].items():
        assert arm in ('nonlinear', 'no_current')
        assert all(len(f['mean']) == len(f['worst_excess']) == 2 for f in fits)
    assert calibrated['phases']['replication']['coverage_legacy']['arms']['nonlinear']['calibrated']
    json.dumps(calibrated, allow_nan=False)
    from autorole.data.indoor_spatial_calibrated_information import run_information
    information = run_information(native, rep, empirical, bridge, {'result': centered}, {'result': calibrated},
        dict(learned_config, coordinate_seed=2026090804), positions)
    assert information['parent_replay_exact'] and information['no_new_fits'] and not information['held_opened']
    for phase in information['phases'].values():
        for schedule in phase.values():
            assert len(schedule['contrasts']) == 7
            assert all(c['reported_normalized_mse'] == 0 for arm in schedule['arms'].values() for c in arm['channels'].values())
    json.dumps(information, allow_nan=False)
    from autorole.data.indoor_spatial_geometry_free import run_geometry_free
    geo = run_geometry_free(native, rep, empirical, bridge, {'result': matched}, {'result': centered},
        {'result': calibrated}, dict(learned_config, geometry_free=True, history_centering=True, primary_arm='nonlinear'), positions)
    assert geo['training_masks_exact'] and geo['reference_replay_exact'] and geo['geometry_free']
    assert geo['inactive_geometry_coefficients_per_model'] == 12
    assert geo['analysis']['parent_replay_exact'] and not geo['held_opened']
    for phase in geo['analysis']['phases'].values():
        for schedule in phase.values():
            assert 'calibrated_content_contrast' in schedule
            assert schedule['arms']['nonlinear']['geometry_contrasts']['reference_replay_exact']
    json.dumps(geo, allow_nan=False)
    from autorole.data.indoor_spatial_portable_bank import run_portable
    portable = run_portable(native, rep, empirical, bridge, {'result': matched}, dict(config, maximum_projection_seconds=300,
        portable_families=['independent', 'common', 'matern'],
        portable_grid={'length_ratios': [.5, 1., 2.], 'common_weights': [0., .5, .9], 'nuggets': [.05, .2, .5, 1.]}), positions)
    assert portable['parent_replay_exact'] and not portable['held_opened']
    for phase in portable['phases'].values():
        for schedule in phase.values():
            assert len(schedule['contrasts']) == 5
            assert all(c['reported_normalized_mse'] == 0 for arm in schedule['arms'].values() for c in arm['channels'].values())
    json.dumps(portable, allow_nan=False)
    from autorole.data.indoor_spatial_portable_components import run_components
    components = run_components(native, rep, empirical, bridge, {'result': portable}, dict(config,
        maximum_projection_seconds=300,
        portable_grid={'length_ratios': [.5, 1., 2.], 'common_weights': [0., .5, .9], 'nuggets': [.05, .2, .5, 1.]}), positions)
    assert components['parent_replay_exact'] and components['fits_replayed_exact']
    assert components['maximum_native_affine_physical_error'] < 1e-9
    assert not components['held_opened']
    for phase in components['phases'].values():
        for schedule in phase.values():
            assert len(schedule['contrasts']) == 12
            assert len(schedule['arms']) == 14
            assert all(c['reported_normalized_mse'] == 0 for arm in schedule['arms'].values() for c in arm['channels'].values())
    json.dumps(components, allow_nan=False)
    from autorole.data.indoor_spatial_covariance_factorial import run_factorial
    factorial = run_factorial(native, rep, empirical, bridge, {'result': portable}, {'result': components},
        dict(config, maximum_projection_seconds=300,
        portable_grid={'length_ratios': [.5, 1., 2.], 'common_weights': [0., .5, .9], 'nuggets': [.05, .2, .5, 1.]}), positions)
    assert factorial['parent_replay_within_declared_tolerance'] and not factorial['held_opened']
    for phase in factorial['phases'].values():
        for schedule in phase.values():
            assert len(schedule['factor_edges']) == 24
            assert len(schedule['arms']) == 17
            for arm in schedule['arms'].values():
                assert all(c['reported_normalized_mse'] == 0 for c in arm['channels'].values())
                assert arm['first_day']['steps'] + arm['later']['steps'] > 0
    json.dumps(factorial, allow_nan=False)
    json.dumps(audit, allow_nan=False)
    with pytest.raises(RuntimeError, match='pilot exceeds'):
        run_ensemble_schedule(native, rep, empirical, bridge, {'result': result},
            dict(config, maximum_projection_seconds=0))
    result['phases']['selection']['arms']['coverage_legacy']['action_sha256'] = 'changed'
    with pytest.raises(ValueError, match='replay differs'):
        run_ensemble_schedule(native, rep, empirical, bridge, {'result': result},
            dict(config, maximum_projection_seconds=300))
    with pytest.raises(ValueError, match='replay differs'):
        run_local_access(native, rep, empirical, bridge, {'result': result}, config)
