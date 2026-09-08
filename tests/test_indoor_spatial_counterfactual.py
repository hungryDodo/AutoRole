from itertools import combinations
import numpy as np
import pytest

from autorole.data.indoor_spatial_counterfactual import subset_predictions, anchor_history, receiver_scores, probe_predictions, probe_risks
from autorole.data.indoor_spatial_patterns_reporting import _kalman_update, fit_field_model, decode_action_trace
from autorole.data.indoor_spatial_grouped_causal_bridge import grouped_schedules


def test_batch_predictions_match_scalar_and_cannot_mix_branches():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(7, 7))
    p, mean, noise = a @ a.T + np.eye(7), rng.normal(size=7), np.ones(7) * .1
    subsets = np.asarray(list(combinations(range(7), 3)))
    observations = rng.normal(size=subsets.shape)
    original = [x.copy() for x in (mean, p, noise, subsets, observations)]
    batch = subset_predictions(mean, p, noise, subsets, observations)
    for i, subset in enumerate(subsets):
        scalar = _kalman_update(mean, p, subset, observations[i], noise[subset])[0]
        scalar[subset] = observations[i]
        np.testing.assert_allclose(batch[i], scalar, rtol=1e-13, atol=1e-13)
    changed = observations.copy()
    changed[0] += 100
    other = subset_predictions(mean, p, noise, subsets, changed)
    np.testing.assert_array_equal(batch[1:], other[1:])
    for x, before in zip((mean, p, noise, subsets, observations), original):
        np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(batch[np.arange(len(batch))[:, None], subsets], observations)
    with pytest.raises(ValueError):
        subset_predictions(mean, p, noise, np.array([[1, 1, 2]]), observations[:1])
    with pytest.raises(ValueError):
        subset_predictions(mean, p, noise * 0, subsets, observations)


def test_anchor_history_is_exact_and_hidden_cells_cannot_change_later_states():
    rng = np.random.default_rng(17)
    banks = [[fit_field_model(rng.normal(size=(200, 7))) for _ in range(3)] for _ in range(2)]
    x = rng.normal(size=(40, 7, 2))
    trace = grouped_schedules(40, [b[0].initial_covariance for b in banks], count=3)[0]['rotating']
    predictions, probes = anchor_history(x, banks, trace, stride=4)
    for c, bank in enumerate(banks):
        for e, model in enumerate(bank):
            old = decode_action_trace(x[:, :, c], model, trace, 'full_received', block_steps=10, retain_predictions=True)
            np.testing.assert_array_equal(predictions[:, :, c, e], old.predictions)
    assert [p['step'] for p in probes] == list(range(1, 40, 4))
    modified = x.copy()
    modified[~trace.actions] += 100
    other, other_probes = anchor_history(modified, banks, trace, stride=4)
    np.testing.assert_array_equal(predictions, other)
    for p, q in zip(probes, other_probes):
        for key in ('means', 'covariances', 'last_delivered', 'age'):
            np.testing.assert_array_equal(p[key], q[key])
            assert not p[key].flags.writeable
    p = probes[2]
    with pytest.raises(ValueError):
        p['means'][0, 0, 0] = 123
    nodes = np.flatnonzero(trace.actions[p['step']])
    result = probe_predictions(x[p['step']], p, banks, nodes[None, :])
    np.testing.assert_allclose(result[0], predictions[p['step'] - 1], atol=1e-12, rtol=1e-12)

    # Displacement means exactly the update magnitude, not realized target-loss benefit.
    singletons = np.arange(7)[:, None]
    single = probe_predictions(x[p['step']], p, banks, singletons).mean(axis=-1)
    prior = p['means'].mean(axis=1).T
    noises = np.asarray([[m.measurement_variance for m in b] for b in banks])
    subsets = np.array(list(combinations(range(7), 3)))
    for before, after in zip(probes, other_probes):
        left, right = probe_risks(before, noises, subsets), probe_risks(after, noises, subsets)
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
            assert np.argmin(left[key].mean(axis=(1, 2))) == np.argmin(right[key].mean(axis=(1, 2)))
    scores = receiver_scores(x[p['step']], p['means'], p['covariances'], noises)
    np.testing.assert_allclose(scores['receiver_displacement'], ((single - prior) ** 2).sum(axis=(1, 2)))
    np.testing.assert_allclose(scores['receiver_error'], ((x[p['step']] - prior) ** 2).sum(axis=-1))
    future = x.copy()
    future[20:] += 77
    changed_predictions, changed_probes = anchor_history(future, banks, trace, stride=4)
    np.testing.assert_array_equal(predictions[:19], changed_predictions[:19])
    for before, after in zip(probes[:5], changed_probes[:5]):
        np.testing.assert_array_equal(before['means'], after['means'])
        np.testing.assert_array_equal(before['covariances'], after['covariances'])
