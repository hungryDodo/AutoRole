"""Contract checks for the opt-in local-student pilot runner."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/data'))
    monkeypatch.syspath_prepend(str(ROOT / 'src'))
    spec = importlib.util.spec_from_file_location('local_student_runner', ROOT / 'scripts/data/run_indoor_local_student.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_readiness_opens_no_source_or_output(monkeypatch, capsys):
    runner = _runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('readiness opened campaign'))
    assert runner.main([]) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def test_config_freezes_six_fit_cost_and_persistent_capacity(monkeypatch):
    runner = _runner(monkeypatch)
    config, _, _, _ = runner.load_config()
    assert len(config['models']) * len(config['model_seeds']) == 6
    assert runner._projected_seconds(1., 1., 1., 0., config)[1]['fit_equivalents'] == 6
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    mesh, _ = geometry_connected_radius(np.eye(13))
    trace, _ = _trimmed_pair_schedule(105, config['schedule'])
    histories, sensing, delivery = runner._histories(np.zeros((105, 13, 2)), trace, mesh)
    assert sensing[0].all() and not delivery[0].any()
    assert all(max(frame.received_count for frame in history) <= 3 for history in histories)


def test_labels_are_not_features_and_gru_rollout_matches_manual_state(monkeypatch):
    runner = _runner(monkeypatch)
    from autorole.data.local_observer_sequence import observer_snapshots
    from autorole.data.local_set_decoder import LocalSetDecoder, snapshot_batch
    values = np.array([[[0.], [2.]], [[1.], [3.]], [[4.], [5.]]])
    sensed = np.array([[1, 0], [0, 1], [0, 0]], dtype=bool)
    histories = [observer_snapshots(values, sensed, sensed, observer=i, max_sources=1) for i in range(2)]
    # The runner accepts only histories for rollout; labels cannot be supplied as features.
    with pytest.raises(TypeError):
        runner._rollout(LocalSetDecoder(1, 3, mode='gru'), histories, 1, labels=values)  # type: ignore[call-arg]
    torch.manual_seed(5); model = LocalSetDecoder(1, 3, mode='gru')
    actual = runner._rollout(model, histories, 1)
    state, manual = None, []
    with torch.no_grad():
        for step in range(3):
            row, state = model(snapshot_batch([history[step] for history in histories], 1), state)
            manual.append(row.numpy())
    np.testing.assert_allclose(actual, np.asarray(manual))
    assert not np.allclose(actual[0], actual[1])


def test_primary_full_field_and_secondary_unreported_masks_have_correct_direction(monkeypatch):
    runner = _runner(monkeypatch)
    values = np.zeros((3, 2, 1))
    prediction = np.array([[[0.], [0.]], [[2.], [4.]], [[6.], [8.]]])
    actions = np.array([[1, 1], [1, 0], [0, 1]], dtype=bool)
    loss, summary = runner._losses(prediction, values, actions)
    assert summary['full_field_mse'] == pytest.approx((4 + 16 + 36 + 64) / 4)
    assert summary['unreported_mse'] == pytest.approx((16 + 36) / 2)
    assert summary['full_field_mse'] > summary['unreported_mse']
    assert loss.shape == (2, 2, 1)


def test_metric_rejects_broadcast_and_nonfinite_predictions(monkeypatch):
    runner = _runner(monkeypatch)
    values = np.zeros((3, 2, 2))
    actions = np.array([[1, 1], [1, 0], [0, 1]], dtype=bool)
    for prediction in (np.zeros((3, 2, 1)), np.full(values.shape, np.nan)):
        with pytest.raises(ValueError):
            runner._losses(prediction, values, actions)


def test_cost_refusal_never_opens_native_data(monkeypatch, tmp_path):
    runner = _runner(monkeypatch)
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('cost refusal opened data'))
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(runner, '_inside_output', lambda _: tmp_path / 'refusal.json')
    monkeypatch.setattr(runner, '_sourcefree_cost', lambda _: ((601., {}), {}))
    assert runner.main(['--allow-source-check']) == 0
    import json
    result = json.loads((tmp_path / 'refusal.json').read_text())['result']
    assert result['status'] == 'SOURCEFREE_COST_EXCEEDED'
    assert not result['native_evaluation_executed']


def test_training_audit_uses_exact_loss_positions_not_burnin(monkeypatch):
    _runner(monkeypatch)
    import audit_local_student_training as audit
    labels = np.arange(8 * 2 * 2, dtype=np.float32).reshape(8, 2, 2)
    hold = np.zeros_like(labels)
    starts = np.array([[0, 2], [1, 3]])
    observers = np.array([[0, 1], [1, 0]])
    actual = audit.window_hold_risk(hold, labels, starts, observers, 2, 2)
    expected = np.array([
        [(sum(float(labels[t + o, n, c]) ** 2
              for t, n in zip(times, nodes) for o in (2, 3)) / 4)
         for c in range(2)] for times, nodes in zip(starts, observers)])
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError):
        audit.window_hold_risk(hold, labels, starts + 8, observers, 2, 2)
    with pytest.raises(ValueError):
        audit.window_hold_risk(hold[:, :, :1], labels, starts, observers, 2, 2)


def test_residual_pilot_has_matched_initialization_and_eight_fits(monkeypatch):
    runner = _runner(monkeypatch)
    config, _, _, _ = runner.load_config(runner.RESIDUAL_CONFIG)
    assert len(config['models']) == 4
    assert all(row['zero_head'] is True for row in config['models'])
    assert {row['prediction_mode'] for row in config['models']} == {'absolute', 'hold_residual'}
    cost, factors = runner._projected_seconds(1., 2., 3., 0., config)
    assert cost == pytest.approx(2 * (1 + 2 * 100) + 3 * 2 * 4 * 858 / 104)
    assert factors['fit_equivalents'] == 8 and factors['evaluation_panels'] == 32


def test_nopeer_training_history_preserves_own_information_only(monkeypatch):
    runner = _runner(monkeypatch)
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    mesh, _ = geometry_connected_radius(np.eye(13))
    trace, _ = _trimmed_pair_schedule(105, 'pair_balanced_13')
    values = np.random.default_rng(7).normal(size=(105, 13, 2))
    peer, sense_peer, _ = runner._histories(values, trace, mesh)
    own, sense_own, delivery = runner._histories(values, trace, mesh, peer_messages=False)
    np.testing.assert_array_equal(sense_peer, sense_own)
    assert not delivery.any()
    for a_rows, b_rows in zip(peer, own):
        for a, b in zip(a_rows, b_rows):
            assert b.received_count == 0
            assert (a.own_prior_known, a.own_current_known, a.own_prior_age) == (
                b.own_prior_known, b.own_current_known, b.own_prior_age)
            np.testing.assert_array_equal(a.own_prior_value, b.own_prior_value)
            np.testing.assert_array_equal(a.own_current_value, b.own_current_value)
    changed = values.copy()
    changed[:, 1:] = 123456.
    hidden, _, _ = runner._histories(changed, trace, mesh, peer_messages=False)
    for a, b in zip(own[0], hidden[0]):
        np.testing.assert_array_equal(a.own_prior_value, b.own_prior_value)
        np.testing.assert_array_equal(a.own_current_value, b.own_current_value)
        assert a.received_count == b.received_count == 0


def test_peer_control_design_matches_fit_budget_and_capacity(monkeypatch):
    runner = _runner(monkeypatch)
    config, _, _, _ = runner.load_config(runner.PEER_CONFIG)
    assert [row['peer_messages'] for row in config['models']] == [True, False]
    for row in config['models']:
        assert row['mode'] == 'direct' and row['hidden_dim'] == 30
        assert row['zero_head'] and row['prediction_mode'] == 'hold_residual'
    _, factors = runner._projected_seconds(1., 2., 3., 0., config)
    assert factors['fit_equivalents'] == 4 and factors['evaluation_panels'] == 16


def test_peer_reference_rejects_weight_metric_and_panel_drift(monkeypatch):
    import copy
    runner = _runner(monkeypatch)
    models, tapes, weights, old_tapes = {}, {}, {}, {}
    for seed in (2026091217, 2026091218):
        name, old = f'direct_h30_peer_seed{seed}', f'direct_h30_hold_residual_seed{seed}'
        models[name] = torch.nn.Linear(1, 1)
        tapes[name] = {'curve': [1.], 'window_starts': [[0]], 'observer_indices': [[0]]}
        weights[old] = {k: v.detach().tolist() for k, v in models[name].state_dict().items()}
        old_tapes[old] = copy.deepcopy(tapes[name])
    metric = {'perstep_squared_errors': [[[1.]]], 'per_node_channel_mse': [[1.]],
              'full_field_mse': 1., 'unreported_mse': 1., 'daily_node_channel_losses': [[1.]]}
    rosters, old_rosters = {}, {}
    for roster in ('2026090801', '2026090802'):
        rosters[roster], old_rosters[roster] = {}, {}
        for phase in ('selection', 'replication'):
            rosters[roster][phase] = {'arms': {n: copy.deepcopy(metric) for n in models}}
            old_rosters[roster][phase] = {'arms': {n: copy.deepcopy(metric) for n in weights}}
    reference = {'result': {'training': {'weights': weights, 'tapes': old_tapes}, 'rosters': old_rosters}}
    runner._assert_reference_exact(reference, models, tapes, rosters)
    changed = copy.deepcopy(rosters)
    changed['2026090801']['selection']['arms']['direct_h30_peer_seed2026091217']['full_field_mse'] = 2.
    with pytest.raises(ValueError):
        runner._assert_reference_exact(reference, models, tapes, changed)
    changed = copy.deepcopy(rosters)
    del changed['2026090801']['selection']
    with pytest.raises(ValueError):
        runner._assert_reference_exact(reference, models, tapes, changed)
    with torch.no_grad():
        models['direct_h30_peer_seed2026091217'].bias.add_(1.)
    with pytest.raises(ValueError):
        runner._assert_reference_exact(reference, models, tapes, rosters)
