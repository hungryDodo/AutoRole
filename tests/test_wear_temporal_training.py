"""Synthetic fixed34 optimizer contract and checkpoint recovery checks."""
import copy

import numpy as np
import pytest

from autorole.models.wear_temporal_training import advance_training, initialize_training


def data():
    x = np.linspace(-1, 1, 12 * 34, dtype=np.float64).reshape(12, 34)
    return x, np.arange(12, dtype=np.int64) % 7, np.arange(12, dtype=np.int64) % 3


def assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], np.ndarray):
            assert np.array_equal(a[key], b[key]), key
        elif isinstance(a[key], list):
            assert all(np.array_equal(x, y) for x, y in zip(a[key], b[key])), key
        else:
            assert a[key] == b[key], key


def test_seed_initialization_and_zero_advance_are_exact():
    x, y, ids = data()
    a = initialize_training(x, y, ids, 17)
    b = initialize_training(x, y, ids, 17)
    assert a['architecture'] == 'mlp34-32relu6-19'
    assert [p.shape for p in a['params']] == [(34, 32), (32,), (32, 19), (19,)]
    assert a['weights'].mean() == pytest.approx(1)
    assert_same(a, b)
    advance_training(b, x, y, ids, 0)
    assert_same(a, b)


def test_checkpoint_resume_reproduces_uninterrupted_seven_updates():
    x, y, ids = data()
    a = initialize_training(x, y, ids, 29)
    b = copy.deepcopy(a)
    advance_training(a, x, y, ids, 7)
    advance_training(b, x, y, ids, 3)
    b = copy.deepcopy(b)
    advance_training(b, x, y, ids, 4)
    assert_same(a, b)


def test_changed_training_data_or_weights_rejected_without_mutation():
    x, y, ids = data()
    for which in ('x', 'y', 'ids', 'weights'):
        state = initialize_training(x, y, ids, 17)
        xx, yy, ii = x.copy(), y.copy(), ids.copy()
        if which == 'x':
            xx[0, 0] += .01
        elif which == 'y':
            yy[0] = 18
        elif which == 'ids':
            ii[0] = 99
        else:
            state['weights'][0] += .1
        before = copy.deepcopy(state)
        with pytest.raises(ValueError):
            advance_training(state, xx, yy, ii, 1)
        assert_same(state, before)


def test_invalid_state_and_budget_rejected_before_updates():
    x, y, ids = data()
    for which in ('paramshape', 'momentdtype', 'velocitynegative', 'step', 'rng', 'updates'):
        state = initialize_training(x, y, ids, 17)
        updates = 0
        if which == 'paramshape':
            state['params'][0] = np.zeros((18, 32), dtype=np.float64)
        elif which == 'momentdtype':
            state['moments'][0] = state['moments'][0].astype(np.float32)
        elif which == 'velocitynegative':
            state['velocity'][0][0, 0] = -1
        elif which == 'step':
            state['step'] = 4001
        elif which == 'rng':
            state['rng_state'] = {'bad': 1}
        else:
            updates = 501
        before = copy.deepcopy(state)
        with pytest.raises(ValueError):
            advance_training(state, x, y, ids, updates)
        assert_same(state, before)


def test_fixed_inputs_reject_bad_dimension_labels_and_seed():
    x, y, ids = data()
    for xx, yy, ii, seed in ((x[:, :18], y, ids, 17), (x.astype(np.float32), y, ids, 17),
                            (x, y + 19, ids, 17), (x, y, ids[:-1], 17), (x, y, ids, True),
                            (x[:0], y[:0], ids[:0], 17)):
        with pytest.raises(ValueError):
            initialize_training(xx, yy, ii, seed)
