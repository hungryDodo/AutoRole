import numpy as np
import torch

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
