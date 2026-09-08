import numpy as np

from autorole.data.indoor_spatial_portable_bank import fit_portable, instantiate_bank
from autorole.data.indoor_spatial_portable_components import affine_model, combine_components, identity_transition
from autorole.data.indoor_spatial_shared_residual import received_features


def test_component_mixture_affine_equivalence_and_fixed_covariance_intervention():
    rng = np.random.default_rng(253)
    positions = rng.normal(size=(5, 2))
    fit = fit_portable(rng.normal(size=(200, 5)), positions,
        {'length_ratios': [.5, 1., 2.], 'common_weights': [0., .5, .9], 'nuggets': [.05, .2, .5, 1.]})
    bank = instantiate_bank(fit, positions, 'matern')
    x = rng.normal(size=(40, 5, 1))
    mask = np.zeros((40, 5), dtype=bool); mask[0] = True
    for step in range(1, 40):
        mask[step, (step + np.arange(3)) % 5] = True
    components = [received_features(x, [(m,)], mask)['base'] for m in bank]
    np.testing.assert_array_equal(combine_components(components, x, mask),
                                  received_features(x, [bank], mask)['base'])
    scale, offset = rng.uniform(.5, 2., 5), rng.normal(size=5)
    for model, prediction in zip(bank, components):
        transformed = affine_model(model, scale, offset)
        actual = received_features(x * scale[None, :, None] + offset[None, :, None], [(transformed,)], mask)['base']
        np.testing.assert_allclose(actual, prediction * scale[None, :, None] + offset[None, :, None], atol=1e-12)
    frozen = identity_transition(bank[1])
    for key in ('mean', 'initial_covariance', 'process_covariance', 'measurement_variance'):
        np.testing.assert_array_equal(getattr(frozen, key), getattr(bank[1], key))
    np.testing.assert_array_equal(frozen.predict_mean(np.arange(5.)), np.arange(5.))
    changed = x.copy(); changed[~mask] += 1000
    a = received_features(x, [(frozen,)], mask)
    b = received_features(changed, [(frozen,)], mask)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a[key][:10], received_features(x[:11], [(frozen,)], mask[:11])[key])
