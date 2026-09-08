import numpy as np

from autorole.data.indoor_spatial_residual_regimes import change_cutoffs, change_labels, partition_errors


def test_change_cutoffs_use_only_train_and_partition_ties_and_extreme_eval():
    rng = np.random.default_rng(51)
    train = rng.normal(size=(100, 5, 2))
    cutoffs = change_cutoffs(train)
    labels = change_labels(train, cutoffs)
    assert labels.shape == (99, 2) and np.all((labels >= 0) & (labels < 4))
    old = cutoffs.copy()
    extreme = train * 1e6
    assert np.all(change_labels(extreme, cutoffs) == 3)
    np.testing.assert_array_equal(cutoffs, old)
    assert np.all(change_labels(np.zeros_like(train), cutoffs) == 0)


def test_partition_errors_are_additive_include_tail_empty_bins_and_keep_failures():
    rng = np.random.default_rng(52)
    base = rng.normal(size=(11, 5, 2)) ** 2
    loss = base + .1
    labels = np.broadcast_to((np.arange(11) // 4)[:, None], (11, 2))
    rows = partition_errors(base, loss, labels, 4)
    np.testing.assert_allclose(np.sum([r['base_sse'] for r in rows], axis=0), base.sum(axis=(0, 1)))
    np.testing.assert_allclose(np.sum([r['model_sse'] for r in rows], axis=0), loss.sum(axis=(0, 1)))
    assert rows[2]['cell_count'] == [15, 15]
    assert rows[3]['cell_count'] == [0, 0]
    assert all(v < 0 for r in rows[:3] for v in r['absolute_mse_improvement'])
