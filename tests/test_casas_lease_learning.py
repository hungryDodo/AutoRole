import numpy as np
import pytest

from autorole.data.casas_lease_learning import choose_modes, fit_utility, predict_utility, select_outer_pair


def outer_inputs():
    codes = np.zeros((10, 31), np.uint8)
    for row in range(10): codes[row, row % 31] = row % 16
    return codes, np.arange(10, dtype=np.int16) % 2, np.arange(10, dtype=np.int64) * 8640


def test_outer_pair_never_uses_held_labels_and_preserves_original_support():
    codes, y, ticks = outer_inputs(); base = select_outer_pair(codes, y, ticks, 0)
    poisoned = y.copy(); poisoned[:5] = 10
    changed = select_outer_pair(codes, poisoned, ticks, 0)
    assert base['selected_pair'].tolist() == changed['selected_pair'].tolist()
    np.testing.assert_array_equal(base['pooled_NLL'], changed['pooled_NLL'])
    assert base['original_train_row_indices'].tolist() == [5, 6, 7, 8, 9]
    assert base['original_held_row_indices'].tolist() == [0, 1, 2, 3, 4]
    assert base['train_day_ids'].tolist() == [5, 6, 7, 8, 9]


def test_ridge_normal_equation_objective_and_train_only_scaler():
    X = np.array([[0., 1.], [2., 1.], [4., 1.]]) ; y = np.array([1., -1., 2.])
    model = fit_utility(X, y); design = np.c_[np.ones(3), (X-model['mean'])/model['std']]
    np.testing.assert_allclose((design.T@design + 3*np.eye(3)) @ model['theta'], design.T@y, atol=1e-10)
    expected = ((design@model['theta']-y)**2).mean()/2 + (model['theta']**2).sum()/2
    assert model['objective'] == pytest.approx(expected) and model['std'][1] == 1
    shifted = fit_utility(X + np.array([100., -7.]), y)
    np.testing.assert_allclose(predict_utility(model, X), predict_utility(shifted, X + np.array([100., -7.])))


def test_modes_use_strict_positive_tie_and_small_width():
    model = {'theta': np.array([0., 1.]), 'mean': np.array([0.]), 'std': np.array([1.])}
    assert choose_modes(model, np.array([[-1.], [0.], [1.]])).tolist() == [0, 0, 1]


@pytest.mark.parametrize('X,y', [(np.empty((0, 2)), np.empty(0)), (np.ones((2, 2)), np.ones(3)), (np.array([[np.nan]]), np.ones(1))])
def test_impossible_utility_inputs_rejected(X, y):
    with pytest.raises(ValueError): fit_utility(X, y)


def test_impossible_outer_inputs_rejected():
    codes, y, ticks = outer_inputs()
    with pytest.raises(ValueError): select_outer_pair(codes[:, :30], y, ticks, 0)
    with pytest.raises(ValueError): select_outer_pair(codes, y, ticks, 2)
    with pytest.raises(ValueError): select_outer_pair(codes, np.where(np.arange(10) == 0, -1, y), ticks, 0)
