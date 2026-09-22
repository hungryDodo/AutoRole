"""A saved-score ceiling is privileged diagnosis, never a deployed policy."""
from copy import deepcopy
from datetime import datetime, timedelta
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_partial_history_metrics import episode_table

path = Path(__file__).resolve().parents[1] / 'scripts/data/audit_epa_aqs_pm25_periodic_thresholds.py'
spec = importlib.util.spec_from_file_location('periodic_threshold_audit', path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_threshold_dominates_every_feasible_threshold_even_with_ties():
    rng = np.random.default_rng(22)
    for _ in range(15):
        scores = rng.choice([0., .2, .5, .8, 1.], size=14)
        event = np.arange(14) % 3 == 0
        valid = np.arange(14) % 7 != 0
        event &= valid
        negative = valid & ~event
        for cap in range(int(negative.sum()) + 1):
            threshold = audit.lowest_feasible_threshold(scores, event, valid, cap)
            alarm = scores >= threshold
            assert int((alarm & negative).sum()) <= cap
            for other in np.r_[0., np.unique(scores), np.nextafter(np.unique(scores), np.inf)]:
                alternative = scores >= other
                if int((alternative & negative).sum()) <= cap:
                    assert np.all(~alternative | alarm)


@pytest.mark.parametrize('cap', [-1, 4, True, 1.5])
def test_invalid_false_alarm_caps_are_rejected(cap):
    with pytest.raises(ValueError, match='cap'):
        audit.lowest_feasible_threshold(np.array([.1, .5, .9]),
            np.array([False, True, False]), np.ones(3, dtype=bool), cap)


def test_invalid_or_missing_truth_and_nonfinite_scores_are_rejected():
    for scores, event, valid in [([.1, np.nan], [False, True], [True, True]),
                                  ([.1, .5], [True, False], [False, True]),
                                  ([.1, .5], [True, True], [True, True])]:
        with pytest.raises(ValueError):
            audit.lowest_feasible_threshold(np.array(scores), np.array(event), np.array(valid), 0)


def fixture():
    parent, frontier = {'fields': {}, 'rows': []}, {'fields': {}}
    hours, nodes = 40, 5
    event = np.zeros(hours, dtype=bool)
    event[4:10] = True
    event[20:28] = True
    valid = np.ones(hours, dtype=bool)
    months = tuple((datetime(2023, 1, 1) + timedelta(hours=h)).strftime('%Y-%m') for h in range(hours))
    truth = SimpleNamespace(field_event=event, field_valid=valid)
    for field in audit.FIELD_IDS:
        parent['fields'][field] = {'node_ids': list('abcde'), 'hours': hours,
            'field_event': event.tolist(), 'field_valid': valid.tolist(),
            'local_start': '2023-01-01T00:00:00'}
        rows = []
        for k in (1, 2, 4):
            scores = np.where(event, .8 if k == 4 else .4, .2)
            bits = [sum(1 << ((k*h+j) % nodes) for j in range(k)) for h in range(hours)]
            rows.append({'field': field, 'policy': f'public_periodic_K{k}', 'budget': k,
                'threshold': .7, 'field_scores': scores.tolist(), 'attempted_node_bitmasks': bits,
                'attempts': k*hours, 'attempts_per_node': [sum(bool(b & (1 << j)) for b in bits)
                                                       for j in range(nodes)],
                'negative_hours': int((~event).sum()), 'false_alarm_hours': 0,
                'false_alarm_fraction': 0., 'node_error': {'source_only': True},
                'episodes': episode_table(truth, scores >= .7, months)})
        reference = {key: value for key, value in rows[-1].items() if key != 'budget'}
        reference['policy'] = 'public_periodic'
        parent['rows'].append(reference)
        frontier['fields'][field] = {'rows': rows}
    return frontier, parent


def test_all_rates_receive_same_privilege_without_mutating_evidence():
    frontier, parent = fixture()
    original = deepcopy((frontier, parent))
    result = audit.audit_result(frontier, parent)
    assert (frontier, parent) == original
    assert len(result['rows']) == 12 and len(result['comparisons']) == 8
    assert all(row['oracle_detected_within6h'] == 2 for row in result['rows'])
    assert all(row['matches_oracle_K4_detection'] for row in result['comparisons'])
    assert result['boundaries']['evaluation_truth_used']
    assert not result['boundaries']['deployable_policy']
    assert not result['boundaries']['native_source_access']


def test_uninformative_score_cannot_be_rescued_by_privileged_threshold():
    frontier, parent = fixture()
    for group in frontier['fields'].values():
        group['rows'][0]['field_scores'] = [.2]*40
    result = audit.audit_result(frontier, parent)
    assert result['lower_rate_cells_below_frozen_K4'] == 4
    assert result['lower_rate_cells_below_oracle_K4'] == 4
    assert result['decision'] == 'FIXED_THRESHOLD_RECALIBRATION_ALONE_INSUFFICIENT_FOR_ALL_FIELDS'


def test_matching_frozen_K4_does_not_imply_matching_privileged_K4():
    frontier, parent = fixture()
    field = audit.FIELD_IDS[0]
    one, _, four = frontier['fields'][field]['rows']
    one['field_scores'][20:28] = [.2]*8
    four['field_scores'][4:10] = [.6]*6
    meta = parent['fields'][field]
    truth = SimpleNamespace(field_event=np.array(meta['field_event']), field_valid=np.array(meta['field_valid']))
    four['episodes'] = episode_table(truth, np.array(four['field_scores']) >= four['threshold'], ['2023-01']*40)
    reference = {key: value for key, value in four.items() if key != 'budget'}
    reference['policy'] = 'public_periodic'
    parent['rows'][0] = reference
    result = audit.audit_result(frontier, parent)
    comparison = next(r for r in result['comparisons'] if r['field'] == field and r['budget'] == 1)
    assert comparison['matches_frozen_K4_detection']
    assert not comparison['matches_oracle_K4_detection']


def test_dirty_tree_refuses_publication_before_reading_artifacts(monkeypatch, tmp_path):
    monkeypatch.setattr(audit.guard, '_state', lambda: {'tracked_diff': 'uncommitted'})
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    with pytest.raises(RuntimeError, match='commit diagnostic'):
        audit.main([])


def test_wrong_source_hash_refuses_publication(monkeypatch, tmp_path):
    (tmp_path/'input.json').write_text('{}')
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    monkeypatch.setattr(audit, 'SOURCES', {'frontier': ('input.json', '0'*64)})
    monkeypatch.setattr(audit.guard, '_state', lambda: {'tracked_diff': ''})
    monkeypatch.setattr(audit.guard, '_exclusive', lambda *a: pytest.fail('published mismatched source'))
    with pytest.raises(ValueError, match='artifact identity'):
        audit.main([])


@pytest.mark.parametrize('corruption', ['missing_field', 'bad_alarm', 'bad_actions', 'bad_K4'])
def test_missing_or_corrupted_saved_evidence_is_rejected(corruption):
    frontier, parent = fixture()
    field = audit.FIELD_IDS[0]
    if corruption == 'missing_field':
        del frontier['fields'][field]
    elif corruption == 'bad_alarm':
        frontier['fields'][field]['rows'][0]['false_alarm_hours'] = 1
    elif corruption == 'bad_actions':
        frontier['fields'][field]['rows'][0]['attempted_node_bitmasks'][0] = 3
    else:
        parent['rows'][0]['threshold'] = .6
    with pytest.raises(ValueError):
        audit.audit_result(frontier, parent)
