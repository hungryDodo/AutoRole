import numpy as np
import pytest
import torch

import autorole.data.indoor_spatial_shared_residual as shared_residual
from autorole.data.indoor_spatial_counterfactual import anchor_history
from autorole.data.indoor_spatial_grouped_causal_bridge import grouped_schedules
from autorole.data.indoor_spatial_patterns_reporting import fit_field_model
from autorole.data.indoor_spatial_shared_residual import (
    SharedResidual, received_features, fit_residual, residual_predictions,
)


def test_received_features_hide_unreported_values_and_future_and_match_scalar_parent():
    rng = np.random.default_rng(4)
    banks = [[fit_field_model(rng.normal(size=(200, 7))) for _ in range(3)] for _ in range(2)]
    x = rng.normal(size=(30, 7, 2))
    trace = grouped_schedules(30, [b[0].initial_covariance for b in banks], count=3)[0]['rotating']
    f = received_features(x, banks, trace.actions)
    old, _ = anchor_history(x, banks, trace, stride=4)
    old = old.mean(axis=-1)
    old[trace.actions[1:]] = x[1:][trace.actions[1:]]
    np.testing.assert_array_equal(f['base'], old)
    corrupted = x.copy()
    corrupted[~trace.actions] += 10000
    other = received_features(corrupted, banks, trace.actions)
    for key in f:
        np.testing.assert_array_equal(f[key], other[key])
        assert not f[key].flags.writeable
    corrupted = x.copy()
    corrupted[15:] += 99
    later = received_features(corrupted, banks, trace.actions)
    for key in f:
        np.testing.assert_array_equal(f[key][:14], later[key][:14])
    geometry = rng.normal(size=(7, 2))
    model = SharedResidual(f['node'].shape[-1], 2)
    np.testing.assert_array_equal(residual_predictions(model, f, geometry), f['base'])


def test_received_features_optin_empty_rows_use_prediction_only_and_track_receipt_age(monkeypatch):
    rng = np.random.default_rng(61)
    field = fit_field_model(rng.normal(size=(200, 4)))
    banks = [[field]]
    values = rng.normal(size=(5, 4, 1))
    actions = np.zeros((5, 4), dtype=bool)
    actions[0] = True
    actions[3] = True
    actions[4, 0] = True

    calls, update = [], shared_residual._kalman_update

    def tracked_update(*args):
        calls.append(args[2].copy())
        return update(*args)

    monkeypatch.setattr(shared_residual, '_kalman_update', tracked_update)
    actual = received_features(values, banks, actions, allow_empty_reports=True)
    first_prediction = field.predict_mean(values[0, :, 0])
    second_prediction = field.predict_mean(first_prediction)
    np.testing.assert_allclose(actual['base'][0, :, 0], first_prediction, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(actual['base'][1, :, 0], second_prediction, atol=1e-14, rtol=1e-14)
    np.testing.assert_array_equal(actual['innovation'][:2], np.zeros((2, 4, 1)))
    np.testing.assert_allclose(actual['node'][0, :, -2], values[0, :, 0], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(actual['node'][0, :, -1], np.log1p(1), atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(actual['node'][1, :, -1], np.log1p(2), atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(actual['node'][3, :, -2], values[3, :, 0], atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(actual['node'][3, :, -1], np.log1p(1), atol=1e-7, rtol=1e-7)
    assert len(calls) == 2
    assert all(selected.size for selected in calls)

    hidden = values.copy()
    hidden[1:3] += 10000
    for key, value in actual.items():
        np.testing.assert_array_equal(value, received_features(hidden, banks, actions, allow_empty_reports=True)[key])


def test_received_features_optin_preserves_nonempty_streams_and_output_only_behavior():
    rng = np.random.default_rng(62)
    banks = [[fit_field_model(rng.normal(size=(200, 4))) for _ in range(2)]]
    values = rng.normal(size=(12, 4, 1))
    actions = np.zeros((12, 4), dtype=bool)
    actions[0] = True
    actions[1:, :2] = True
    for reporter_copy in ('state_and_output', 'output_only'):
        default = received_features(values, banks, actions, reporter_copy=reporter_copy)
        optin = received_features(values, banks, actions, reporter_copy=reporter_copy, allow_empty_reports=True)
        for key in default:
            np.testing.assert_array_equal(optin[key], default[key])
    assert not np.array_equal(
        received_features(values, banks, actions, reporter_copy='state_and_output')['base'],
        received_features(values, banks, actions, reporter_copy='output_only')['base'],
    )


def test_received_features_rejects_empty_rows_without_optin_and_invalid_empty_flag():
    rng = np.random.default_rng(63)
    banks = [[fit_field_model(rng.normal(size=(200, 4)))]]
    values = rng.normal(size=(4, 4, 1))
    actions = np.zeros((4, 4), dtype=bool)
    actions[0] = True
    actions[2, 0] = True
    with pytest.raises(ValueError, match='invalid received feature stream'):
        received_features(values, banks, actions)
    for invalid in (None, 1, 'yes'):
        with pytest.raises(ValueError, match='allow_empty_reports must be bool'):
            received_features(values, banks, actions, allow_empty_reports=invalid)


def test_shared_decoder_permutation_variable_nodes_masks_and_content_ablation():
    torch.manual_seed(3)
    model = SharedResidual(9, 2, hidden=8)
    torch.nn.init.normal_(model.readout[-1].weight)
    for count in (5, 7):
        node, innovation, geometry = torch.randn(2, count, 9), torch.randn(2, count, 2), torch.randn(count, 2)
        mask = torch.zeros(2, count, dtype=torch.bool)
        mask[:, :3] = True
        perm = torch.randperm(count)
        result = model(node, innovation, mask, geometry)
        other = model(node[:, perm], innovation[:, perm], mask[:, perm], geometry[perm])
        torch.testing.assert_close(other, result[:, perm], atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(result[mask], torch.zeros_like(result[mask]))
        hidden = innovation.clone()
        hidden[~mask] += 10000
        torch.testing.assert_close(result, model(node, hidden, mask, geometry), atol=0, rtol=0)
        control = SharedResidual(9, 2, hidden=8, no_current=True)
        control.load_state_dict(model.state_dict())
        changed = innovation + 100
        torch.testing.assert_close(control(node, innovation, mask, geometry), control(node, changed, mask, geometry), atol=0, rtol=0)
        assert not torch.allclose(result, model(node, changed, mask, geometry))


def test_training_learns_signal_and_serialized_weights_reproduce_predictions():
    rng = np.random.default_rng(9)
    f = {'node': rng.normal(size=(40, 5, 9)).astype(np.float32),
        'innovation': rng.normal(size=(40, 5, 2)).astype(np.float32),
        'base': np.zeros((40, 5, 2)), 'mask': np.zeros((40, 5), dtype=bool)}
    f['mask'][:, :3] = True
    target = f['node'][:, :, :2] * .2
    positions = rng.normal(size=(5, 2))
    model, fit = fit_residual(f, target, positions,
        {'hidden': 8, 'learning_rate': .02, 'updates': 80, 'batch_size': 16}, seed=7, arm='linear')
    pred = residual_predictions(model, f, positions)
    assert ((pred - target) ** 2)[~f['mask']].mean() < (target ** 2)[~f['mask']].mean() * .1
    restored = SharedResidual(9, 2, hidden=8, nonlinear=False)
    restored.load_state_dict({k: torch.tensor(v) for k, v in fit['weights'].items()})
    np.testing.assert_array_equal(pred, residual_predictions(restored, f, positions))


def test_centered_history_is_per_channel_level_invariant_without_batch_or_future_statistics():
    torch.manual_seed(17)
    model = SharedResidual(9, 2, hidden=8, center_history=True).double()
    torch.nn.init.normal_(model.readout[-1].weight)
    node, innovation = torch.randn(3, 7, 9, dtype=torch.float64), torch.randn(3, 7, 2, dtype=torch.float64)
    positions = torch.randn(7, 2, dtype=torch.float64)
    mask = torch.zeros(3, 7, dtype=torch.bool)
    mask[:, :3] = True
    original = node.clone()
    expected = model(node, innovation, mask, positions)
    shift = torch.tensor([17., -11., 23.], dtype=torch.float64)[:, None, None]
    altered = node.clone()
    altered[:, :, :3] += shift
    altered[:, :, 6:7] += shift
    altered[:, :, 3:6] -= 2 * shift
    altered[:, :, 7:8] -= 2 * shift
    torch.testing.assert_close(expected, model(altered, innovation, mask, positions), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(node, original, atol=0, rtol=0)
    torch.testing.assert_close(expected[:1], model(node[:1], innovation[:1], mask[:1], positions))
    perm = torch.randperm(7)
    torch.testing.assert_close(expected[:, perm], model(node[:, perm], innovation[:, perm], mask[:, perm], positions[perm]))
    hidden = innovation.clone()
    hidden[~mask] += 1000
    torch.testing.assert_close(expected, model(node, hidden, mask, positions), atol=0, rtol=0)
    model.no_current = True
    torch.testing.assert_close(model(node, innovation, mask, positions), model(node, innovation + 100, mask, positions))


def test_geometry_free_training_and_restoration_ignore_coordinates_only():
    torch.manual_seed(24)
    model = SharedResidual(9, 2, hidden=8, center_history=True, geometry_free=True)
    torch.nn.init.normal_(model.readout[-1].weight)
    node, innovation, positions = torch.randn(3, 7, 9), torch.randn(3, 7, 2), torch.randn(7, 2)
    mask = torch.zeros(3, 7, dtype=torch.bool)
    mask[:, :3] = True
    old = model(node, innovation, mask, positions)
    torch.testing.assert_close(old, model(node, innovation, mask, positions * 99 + 12), atol=0, rtol=0)
    old.square().sum().backward()
    assert torch.count_nonzero(model.message[0].weight.grad[:, -3:]) == 0
    assert torch.count_nonzero(model.message[0].weight.grad[:, :-3]) > 0
    assert not torch.allclose(old, model(node, innovation + 20, mask, positions))
    restored = SharedResidual(9, 2, hidden=8, center_history=True, geometry_free=True)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(old, restored(node, innovation, mask, positions), atol=0, rtol=0)
