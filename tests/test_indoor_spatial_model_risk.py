from itertools import combinations

import numpy as np
import pytest

from autorole.data.indoor_spatial_counterfactual import subset_predictions
from autorole.data.indoor_spatial_model_risk import predictive_affine_risk, uniform_affine


def mixture():
    rng = np.random.default_rng(42)
    mean = rng.normal(size=(3, 5))
    a = rng.normal(size=(3, 5, 5))
    covariance = a @ a.swapaxes(1, 2) + np.eye(5) * .1
    noise = np.full((3, 5), .02)
    return mean, covariance, noise


def test_uniform_affine_exactly_matches_existing_decoder_for_every_subset():
    means, covariances, noises = mixture()
    subsets = np.array(list(combinations(range(5), 3)))
    y = np.random.default_rng(9).normal(size=(len(subsets), 3))
    offset, gain = uniform_affine(means, covariances, noises, subsets)
    expected = np.mean([subset_predictions(m, p, r, subsets, y)
        for m, p, r in zip(means, covariances, noises)], axis=0)
    np.testing.assert_allclose(offset + np.einsum('bnk,bk->bn', gain, y), expected, atol=1e-12)


def test_expected_affine_risk_matches_exact_moment_quadrature():
    means, covariances, noises = mixture()
    subsets = np.array(list(combinations(range(5), 3)))
    offset, gain = uniform_affine(means, covariances, noises, subsets)
    expected = np.zeros((len(subsets), 5))
    # 2N symmetric points integrate this quadratic loss exactly for each component.
    for mean, covariance, noise in zip(means, covariances, noises):
        spread = np.linalg.cholesky(covariance + np.diag(noise)).T * np.sqrt(5)
        points = np.r_[mean + spread, mean - spread]
        for point in points:
            pred = offset + np.einsum('bnk,bk->bn', gain, point[subsets])
            expected += (pred - point) ** 2 / (len(means) * len(points))
    actual = predictive_affine_risk(means, covariances, noises, subsets)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual[np.arange(len(subsets))[:, None], subsets], 0, atol=1e-12)
    within = predictive_affine_risk(means, covariances, noises, subsets, include_disagreement=False)
    assert np.all(actual >= within - 1e-12) and np.max(actual - within) > .01
    np.testing.assert_allclose(actual, predictive_affine_risk(means[::-1], covariances[::-1], noises[::-1], subsets))
    same_means = np.repeat(means[:1], 3, axis=0)
    np.testing.assert_allclose(predictive_affine_risk(same_means, covariances, noises, subsets),
        predictive_affine_risk(same_means, covariances, noises, subsets, include_disagreement=False))


def test_affine_risk_rejects_invalid_models_and_subsets():
    m, p, r = mixture()
    with pytest.raises(ValueError):
        predictive_affine_risk(m, p, r, np.array([[0, 0, 1]]))
    with pytest.raises(ValueError):
        predictive_affine_risk(m, -p, r, np.array([[0, 1, 2]]))
    with pytest.raises(ValueError):
        predictive_affine_risk(m, p, r * 0, np.array([[0, 1, 2]]))
