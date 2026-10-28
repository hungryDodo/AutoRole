import hashlib
import inspect
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'scripts' / 'data'))
from casas_teacher_roster import select_rosters


def ticks_by_day(counts):
    return np.array([day * 8640 + offset for day, count in enumerate(counts)
                     for offset in range(count)], dtype=np.int64)


def hash_order(ids):
    prefix = 'autorole-teacher-exposure-v1:'
    return sorted(ids, key=lambda tick: (hashlib.sha256((prefix + str(tick)).encode('ascii')).digest(), tick))


def test_literal_hash_selection_is_label_free_and_has_equal_stream_sizes():
    ticks = ticks_by_day([4, 3, 2, 1, 2])
    result = select_rosters(ticks, np.array([0, 1, 2, 3, 4]), 0)
    expected_target = sorted(hash_order([0, 1, 2, 3])[:3])
    expected_donor = sorted(hash_order([8640, 8641, 8642])[:3])
    assert result['selected_target_ids'].tolist() == expected_target
    assert result['selected_donor_ids'].tolist() == expected_donor
    assert result['N'] == 3 and result['exposure_fraction'] == .75
    assert result['common_ids'].tolist() == [17280, 17281, 25920, 34560, 34561]
    assert result['included_ids'].size == result['excluded_ids'].size == 8
    assert 'label' not in str(inspect.signature(select_rosters)).lower()


def test_wraparound_donor_and_unequal_counts_use_same_n_only():
    ticks = ticks_by_day([1, 2, 3, 4, 5])
    result = select_rosters(ticks, np.array([0, 1, 2, 3, 4]), 4)
    assert result['donor_day'] == 0 and result['N'] == 1
    assert result['exposure_fraction'] == .2
    assert result['selected_donor_ids'].tolist() == [0]
    assert result['common_ids'].size == 9


def test_outer_held_days_and_missing_days_are_rejected():
    with pytest.raises(ValueError):
        select_rosters(np.array([0, 8640, 17280, 25920, 34560, 43200]), np.arange(5), 0)
    with pytest.raises(ValueError):
        select_rosters(np.array([0, 8640, 17280, 25920]), np.arange(5), 0)


@pytest.mark.parametrize('ticks,days', [
    (np.array([0, 0, 8640, 17280, 25920, 34560]), np.arange(5)),
    (np.array([-1, 8640, 17280, 25920, 34560], dtype=np.int64), np.arange(5)),
    (np.array([False, True, True, True, True]), np.arange(5)),
    (ticks_by_day([1, 1, 1, 1, 1]), np.array([0, 1, 2, 3, 3])),
])
def test_duplicate_unsigned_negative_boolean_and_bad_days_rejected(ticks, days):
    with pytest.raises(ValueError):
        select_rosters(ticks, days, 0)
