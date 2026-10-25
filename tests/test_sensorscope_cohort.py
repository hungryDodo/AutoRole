from datetime import datetime, timezone
from itertools import combinations
import random

import pytest

from autorole.data.sensorscope_cohort import SearchBudgetExceeded, best_cohort_for_window, choose_window, clock_coverage


def row(station, hour, minute, *, epoch_delta=0):
    t = datetime(2007, 9, 1, hour, minute, tzinfo=timezone.utc)
    return dict(station_id=station, year=2007, month=9, day=1, hour=hour, minute=minute,
                second="0", epoch_seconds=str(int(t.timestamp()) + epoch_delta), source_line=1)


def test_fixed_calendar_windows_preserve_duplicates_and_reject_clock_ambiguity():
    rows = [row(2, 0, 0), row(2, 0, 9), row(2, 0, 10), row(2, 0, 10)]
    c = clock_coverage({2: rows})
    assert int(c['station_date_masks']['2']['2007-09-01'], 16) == 3
    assert c['diagnostics']['2']['rows'] == 4 and c['diagnostics']['2']['repeated_calendar_labels'] == 1
    assert c['ambiguous_station_dates']['2'] == []
    rows.append(row(2, 0, 10, epoch_delta=1))
    assert clock_coverage({2: rows})['ambiguous_station_dates']['2'] == ['2007-09-01']
    assert clock_coverage({2: [row(2, 1, 0), row(2, 0, 0)]})['diagnostics']['2']['raw_order_reversals'] == 1
    with pytest.raises(ValueError, match='only the eight-column'):
        clock_coverage({2: [dict(row(2, 0, 0), temperature=0)]})


def test_maximum_search_matches_independent_powerset_on_small_random_masks():
    rng = random.Random(71)
    for _ in range(40):
        masks = {str(i): {f'2007-09-0{d}': hex(rng.randrange(256)) for d in (1, 2)} for i in range(6)}
        c = {'bins_per_day': 8, 'station_date_masks': masks, 'ambiguous_station_dates': {}}
        legal = []
        for size in range(2, 7):
            for ids in combinations(range(6), size):
                counts = []
                for day in ('2007-09-01', '2007-09-02'):
                    joint = 255
                    for i in ids: joint &= int(masks[str(i)][day], 16)
                    counts.append(joint.bit_count())
                if min(counts) >= 2: legal.append((ids, counts))
        result = best_cohort_for_window(c, '2007-09-01', days=2, minimum_nodes=2, required_bins=2)
        expected = min(legal, key=lambda item: (-len(item[0]), item[0])) if legal else ((), [])
        assert result['cohort_ids'] == list(expected[0]) and result['daily_joint_bins'] == expected[1]


def test_joint_coverage_ambiguous_days_ties_and_incomplete_search():
    c = {'bins_per_day': 4, 'station_date_masks': {'1': {'2007-09-01': '0x7'}, '2': {'2007-09-01': '0xe'}}, 'ambiguous_station_dates': {}}
    assert not best_cohort_for_window(c, '2007-09-01', days=1, minimum_nodes=2, required_bins=3)['qualifies']
    c['station_date_masks']['2']['2007-09-01'] = '0x7'
    r = best_cohort_for_window(c, '2007-09-01', days=1, minimum_nodes=2, required_bins=3)
    assert r['cohort_ids'] == [1, 2]
    with pytest.raises(SearchBudgetExceeded):
        best_cohort_for_window(c, '2007-09-01', days=1, minimum_nodes=2, required_bins=3, maximum_search_nodes=1)
    c['ambiguous_station_dates']['2'] = ['2007-09-01']
    assert not best_cohort_for_window(c, '2007-09-01', days=1, minimum_nodes=2, required_bins=3)['qualifies']
    assert choose_window([dict(r, start='2007-09-02'), r])['start'] == '2007-09-01'
    with pytest.raises(ValueError): choose_window([dict(r, complete=False)])


def test_shorter_lexicographic_prefix_cannot_replace_larger_cohort():
    c = {'bins_per_day': 3, 'station_date_masks': {str(i): {'2007-09-01': hex(mask)}
         for i, mask in ((1, 3), (2, 3), (3, 7), (4, 6))}, 'ambiguous_station_dates': {}}
    result = best_cohort_for_window(c, '2007-09-01', days=1, minimum_nodes=2, required_bins=2)
    assert result['cohort_ids'] == [1, 2, 3] and result['daily_joint_bins'] == [2]


def test_high_precision_second_cannot_round_across_bin_boundary():
    value = row(2, 0, 9)
    value['second'] = '59.' + '9' * 70
    result = clock_coverage({2: [value]})
    assert result['station_date_masks']['2']['2007-09-01'] == '0x1'
