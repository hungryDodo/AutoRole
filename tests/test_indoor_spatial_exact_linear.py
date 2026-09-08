import numpy as np
import torch

from autorole.data.indoor_spatial_shared_residual import SharedResidual
from autorole.data.indoor_spatial_exact_linear import affine_features, collapsed_weights, solve_affine


def test_affine_map_matches_factorized_network_and_masks_and_permutations():
    torch.manual_seed(19)
    rng = np.random.default_rng(19)
    for count in (5, 13):
        f = {'node': rng.normal(size=(8, count, 9)).astype(np.float32),
             'innovation': rng.normal(size=(8, count, 2)).astype(np.float32),
             'mask': np.zeros((8, count), dtype=bool)}
        f['mask'][:, :3] = True
        pos = rng.normal(size=(count, 2))
        for centered, no_current in ((False, False), (True, False), (True, True)):
            model = SharedResidual(9, 2, nonlinear=False, center_history=centered, no_current=no_current)
            torch.nn.init.normal_(model.readout[-1].weight)
            torch.nn.init.normal_(model.readout[-1].bias)
            weights = {k: v.detach().tolist() for k, v in model.state_dict().items()}
            z = affine_features(f, pos, centered=centered, no_current=no_current)
            actual = z @ collapsed_weights(weights)
            actual[f['mask']] = 0
            expected = model(*(torch.tensor(f[k]) for k in ('node', 'innovation', 'mask')),
                             torch.tensor(pos, dtype=torch.float32)).detach().numpy()
            np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-6)
            perm = rng.permutation(count)
            other = affine_features({k: v[:, perm] for k, v in f.items()}, pos[perm], centered=centered, no_current=no_current)
            np.testing.assert_allclose(other, z[:, perm], atol=1e-12)
            corrupted = dict(f, innovation=f['innovation'].copy())
            corrupted['innovation'][~f['mask']] += 10000
            np.testing.assert_array_equal(z, affine_features(corrupted, pos, centered=centered, no_current=no_current))


def test_svd_fit_handles_rank_deficiency_and_solves_same_unreported_objective():
    rng = np.random.default_rng(21)
    z = rng.normal(size=(40, 5, 24))
    z[..., -1] = 1
    z[..., 3] = z[..., 2]
    mask = np.zeros((40, 5), dtype=bool)
    mask[:, :3] = True
    coef = rng.normal(size=(24, 2))
    target = z @ coef
    target[mask] += 1000  # Reporter labels must not participate in fitting.
    fit = solve_affine(z, target, mask, rcond=1e-10)
    np.testing.assert_allclose((z @ fit['coefficients'])[~mask], target[~mask], atol=1e-11)
    assert fit['rank'] == 23
    assert max(fit['train_mse']) < 1e-20
    assert fit['normal_equation_residual_max'] < 1e-10


def test_selected_age_imputation_uses_training_mean_and_preserves_other_features_and_reporters():
    from autorole.data.indoor_spatial_affine_support import impute_selected_age, support_statistics
    rng = np.random.default_rng(31)
    z = rng.normal(size=(10, 5, 24))
    z[..., 23] = 1
    mask = np.zeros((10, 5), dtype=bool)
    mask[:, :3] = True
    weights = rng.normal(size=(24, 2))
    baseline = rng.normal(size=(10, 5, 2))
    stats = support_statistics(z[:4], mask[:4])
    prediction, imputed, delta = impute_selected_age(z, weights, baseline, mask, stats['mean'][17])
    other = z.copy()
    other[..., 17] = stats['mean'][17]
    expected = baseline + other @ weights
    expected[mask] = baseline[mask]
    np.testing.assert_allclose(imputed, expected, atol=1e-12)
    np.testing.assert_allclose(imputed - prediction, delta, atol=1e-12)
    np.testing.assert_array_equal(imputed[mask], baseline[mask])
    assert stats['mean'][17] != z[..., 17][~mask].mean()


def test_channel_controls_exclude_other_channel_inputs_and_can_tie_parameters():
    from autorole.data.indoor_spatial_exact_linear import channel_columns, solve_channel_affine
    rng = np.random.default_rng(41)
    z = rng.normal(size=(100, 5, 24))
    z[..., -1] = 1
    mask = np.zeros((100, 5), dtype=bool)
    mask[:, :3] = True
    coefficients = rng.normal(size=15)
    response = np.stack([z[..., channel_columns(c)] @ coefficients for c in range(2)], axis=-1)
    for arm in ('separate', 'tied', 'separate_no_current'):
        fit = solve_channel_affine(z, response, mask, arm=arm, rcond=1e-10)
        w = np.asarray(fit['coefficients'])
        for c in range(2):
            allowed = channel_columns(c, no_current=arm == 'separate_no_current')
            assert np.all(w[[i for i in range(24) if i not in allowed], c] == 0)
        if arm != 'separate_no_current':
            np.testing.assert_allclose((z @ w)[~mask], response[~mask], atol=1e-11)
        if arm == 'tied':
            np.testing.assert_array_equal(w[channel_columns(0), 0], w[channel_columns(1), 1])
