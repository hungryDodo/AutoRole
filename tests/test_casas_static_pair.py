import numpy as np
import pytest

from autorole.data.casas_static_pair import fold_probabilities, select_pair


def test_literal_pair_table_and_pooled_nll():
    codes = np.array([[0, 0], [0, 1], [0, 0], [1, 1]], np.uint8)
    y = np.array([0, 1, 0, 1], np.int16); ticks = np.array([0, 1, 2, 3], np.int64)
    result = select_pair(codes, y, ticks, n_classes=2, day_ticks=2, n_days=2, history_ticks=1)
    counts, probability = fold_probabilities(np.array([0, 1, 0, 17], np.uint8), y, result['train_masks'][0], n_classes=2)
    assert counts[0].tolist() == [1, 0] and counts[17].tolist() == [0, 1]
    assert probability[0].tolist() == [2 / 3, 1 / 3] and probability[1].tolist() == [.5, .5]
    expected = np.array([[-np.log(2 / 3), -np.log(.5), -np.log(2 / 3), -np.log(.5)]])
    assert result['pairs'].tolist() == [[0, 1]]
    np.testing.assert_allclose(result['held_nll'], expected)
    np.testing.assert_allclose(result['pooled_NLL'], expected.mean(1))


def test_held_label_poison_never_changes_its_fold_train_counts():
    codes = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], np.uint8)
    y = np.array([0, 1, 0, 1], np.int16); ticks = np.array([0, 1, 2, 3], np.int64)
    base = select_pair(codes, y, ticks, n_classes=3, day_ticks=2, n_days=2, history_ticks=1)
    poisoned = select_pair(codes, np.array([2, 2, 0, 1], np.int16), ticks, n_classes=3, day_ticks=2, n_days=2, history_ticks=1)
    first_fold = lambda value: next(row for row in value['fold_stats'] if row['pair_index'] == 0 and row['day'] == 0)
    assert first_fold(base)['train_class_counts'] == first_fold(poisoned)['train_class_counts']
    assert first_fold(base)['held_class_counts'] != first_fold(poisoned)['held_class_counts']


def test_after_day_purge_is_exactly_twenty_nine_ticks():
    codes = np.zeros((5, 2), np.uint8); y = np.array([0, 0, 0, 0, 0], np.int16)
    ticks = np.array([0, 100, 199, 228, 229], np.int64)
    result = select_pair(codes, y, ticks, n_classes=2, day_ticks=100, n_days=3, history_ticks=30)
    assert result['held_masks'][1].tolist() == [False, True, True, False, False]
    assert result['train_masks'][1].tolist() == [True, False, False, False, True]
    assert result['purge_ticks_after_held'] == 29


def test_missing_fold_classes_allowed_but_empty_fold_or_train_rejected():
    codes = np.zeros((4, 2), np.uint8); y = np.array([0, 1, 0, 1], np.int16); ticks = np.array([0, 1, 2, 3], np.int64)
    result = select_pair(codes, y, ticks, n_classes=3, day_ticks=2, n_days=2, history_ticks=1)
    assert all(len(row['train_class_counts']) == 3 for row in result['fold_stats'])
    with pytest.raises(ValueError, match='nonempty'):
        select_pair(codes[:2], y[:2], ticks[:2], n_classes=3, day_ticks=2, n_days=2, history_ticks=1)


def test_pair_order_and_exact_tie_choose_first_lexicographic_pair():
    codes = np.zeros((4, 3), np.uint8); y = np.array([0, 1, 0, 1], np.int16); ticks = np.array([0, 1, 2, 3], np.int64)
    result = select_pair(codes, y, ticks, n_classes=2, day_ticks=2, n_days=2, history_ticks=1)
    assert result['pairs'].tolist() == [[0, 1], [0, 2], [1, 2]]
    assert result['winner_index'] == 0 and result['selected_pair'].tolist() == [0, 1]


@pytest.mark.parametrize('codes,y,ticks', [
    (np.zeros((2, 2), np.int16), np.array([0, 1], np.int16), np.array([0, 1], np.int64)),
    (np.array([[0, 16], [0, 0]], np.uint8), np.array([0, 1], np.int16), np.array([0, 1], np.int64)),
    (np.zeros((2, 2), np.uint8), np.array([0., 1.]), np.array([0, 1], np.int64)),
    (np.zeros((2, 2), np.uint8), np.array([-1, 1], np.int16), np.array([0, 1], np.int64)),
    (np.zeros((2, 2), np.uint8), np.array([0, 1], np.int16), np.array([-1, 1], np.int64)),
    (np.zeros((2, 2), np.uint8), np.array([0, 1], np.int16), np.array([1, 0], np.int64)),
])
def test_invalid_dtype_domain_and_tick_order_rejected(codes, y, ticks):
    with pytest.raises(ValueError):
        select_pair(codes, y, ticks, n_classes=2, day_ticks=2, n_days=1, history_ticks=1)


def test_negative_joint_codes_and_labels_rejected_before_table_indexing():
    with pytest.raises(ValueError):
        fold_probabilities(np.array([-1], np.int16), np.array([0], np.int16), np.array([True]), n_classes=2)
    with pytest.raises(ValueError):
        fold_probabilities(np.array([0], np.uint8), np.array([-1], np.int16), np.array([True]), n_classes=2)
