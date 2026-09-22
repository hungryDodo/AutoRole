#!/usr/bin/env python3
"""Post-hoc saved-score threshold ceilings: evaluator truth, not a legal policy."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_epa_aqs_pm25_task_loss_factorial as guard
from autorole.data.epa_aqs_pm25_opportunity import FIELD_IDS
from autorole.data.epa_aqs_pm25_partial_history_metrics import episode_table

SOURCES = {
    'frontier': ('outputs/p1r_epa_aqs/epa_aqs_pm25_periodic_cost_frontier_v1.json',
                 '947780758d26ec437e34f84bc6a524c7a24fddf2d709ab67d3e097ab38e39d41'),
    'parent': ('outputs/p1r_epa_aqs/epa_aqs_pm25_partial_history_feasibility_v2.json',
               'd910573024ce889ba72b165c73f9afb0e62b64069d1e1ed5873ebb372156016a'),
}
OUTPUT = 'outputs/p1r_epa_aqs/epa_aqs_pm25_periodic_threshold_audit_v1.json'


def lowest_feasible_threshold(scores, event, valid, cap):
    """Smallest nonnegative float threshold for >= alarms under an exact count cap.

    Lower thresholds weakly increase every episode's detection at every deadline.
    Excluding the (cap+1)-th largest negative score therefore gives the optimal
    fixed-threshold alarm set. nextafter excludes ALL ties at that boundary.
    """
    scores, event, valid = np.asarray(scores), np.asarray(event), np.asarray(valid)
    if (scores.ndim != 1 or event.shape != scores.shape or valid.shape != scores.shape
            or event.dtype != np.bool_ or valid.dtype != np.bool_
            or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or np.any(event & ~valid)):
        raise ValueError('invalid saved score or truth trace')
    negatives = scores[valid & ~event]
    if not len(negatives):
        raise ValueError('no negative-hour support')
    if type(cap) is not int or not 0 <= cap <= len(negatives):
        raise ValueError('invalid false-alarm cap')
    if cap == len(negatives):
        return 0.
    boundary = float(np.sort(negatives)[::-1][cap])
    return float(np.nextafter(boundary, np.inf))


def audit_result(frontier, parent):
    if set(frontier['fields']) != set(FIELD_IDS) or set(parent['fields']) != set(FIELD_IDS):
        raise ValueError('missing or extra diagnostic field')
    output, comparisons = [], []
    for field in FIELD_IDS:
        saved = frontier['fields'][field]['rows']
        if [row['budget'] for row in saved] != [1, 2, 4]:
            raise ValueError('missing or extra diagnostic budget')
        four = {key: value for key, value in saved[-1].items() if key != 'budget'}
        four['policy'] = 'public_periodic'
        references = [row for row in parent['rows'] if row['field'] == field
                      and row['policy'] == 'public_periodic']
        if references != [four]:
            raise ValueError('K4 parent reference changed')
        details = parent['fields'][field]
        hours, nodes = details['hours'], len(details['node_ids'])
        event, valid = np.asarray(details['field_event']), np.asarray(details['field_valid'])
        if event.shape != (hours,) or valid.shape != event.shape:
            raise ValueError('truth clock mismatch')
        truth = SimpleNamespace(field_event=event, field_valid=valid)
        months = tuple((datetime.fromisoformat(details['local_start']) + timedelta(hours=h))
                       .strftime('%Y-%m') for h in range(hours))
        cap = saved[-1]['false_alarm_hours']
        rows = []
        for row in saved:
            budget = row['budget']
            if row['field'] != field or row['policy'] != f'public_periodic_K{budget}':
                raise ValueError('saved field or policy identity changed')
            scores = np.asarray(row['field_scores'], dtype=float)
            threshold = lowest_feasible_threshold(scores, event, valid, cap)
            bits = row['attempted_node_bitmasks']
            expected = [sum(1 << ((budget*h+j) % nodes) for j in range(budget)) for h in range(hours)]
            counts = [sum(bool(b & (1 << j)) for b in bits) for j in range(nodes)]
            if (bits != expected or counts != row['attempts_per_node']
                    or sum(counts) != row['attempts'] or row['attempts'] != budget*hours):
                raise ValueError('saved acquisition trace changed')
            negative = valid & ~event
            frozen = scores >= row['threshold']
            episodes = episode_table(truth, frozen, months)
            if (not np.isfinite(row['threshold']) or episodes != row['episodes']
                    or row['negative_hours'] != int(negative.sum())
                    or row['false_alarm_hours'] != int((negative & frozen).sum())
                    or row['false_alarm_fraction'] != float((negative & frozen).sum()/negative.sum())):
                raise ValueError('saved episode or false-alarm accounting changed')
            alarm = scores >= threshold
            oracle = episode_table(truth, alarm, months)
            false_count = int((negative & alarm).sum())
            if false_count > cap:
                raise ValueError('threshold ceiling violates common false-alarm cap')
            rows.append({'field': field, 'budget': budget, 'policy': row['policy'],
                'attempts_unchanged': row['attempts'], 'frozen_threshold': row['threshold'],
                'oracle_threshold': threshold, 'negative_hours': int(negative.sum()),
                'common_false_alarm_cap': cap, 'frozen_false_alarm_hours': row['false_alarm_hours'],
                'oracle_false_alarm_hours': false_count,
                'oracle_false_alarm_fraction': false_count/int(negative.sum()),
                'known_onsets': episodes['known_onsets'],
                'frozen_detected_within6h': episodes['detected_within6h'],
                'oracle_detected_within6h': oracle['detected_within6h'],
                'oracle_episodes': oracle, 'node_error_copied_unchanged': row['node_error']})
        for row in rows[:-1]:
            oracle_hits = row['oracle_detected_within6h']
            comparisons.append({'field': field, 'budget': row['budget'],
                'known_onsets': row['known_onsets'],
                'frozen_gap_vs_frozen_K4': row['frozen_detected_within6h']-rows[-1]['frozen_detected_within6h'],
                'oracle_gap_vs_frozen_K4': oracle_hits-rows[-1]['frozen_detected_within6h'],
                'oracle_gap_vs_oracle_K4': oracle_hits-rows[-1]['oracle_detected_within6h'],
                'matches_frozen_K4_detection': oracle_hits >= rows[-1]['frozen_detected_within6h'],
                'matches_oracle_K4_detection': oracle_hits >= rows[-1]['oracle_detected_within6h']})
        output.extend(rows)
    unresolved = sum(not row['matches_frozen_K4_detection'] for row in comparisons)
    return {'schema': 'autorole.epa_periodic_threshold_audit.v1', 'rows': output,
        'comparisons': comparisons, 'lower_rate_cells_below_frozen_K4': unresolved,
        'lower_rate_cells_below_oracle_K4': sum(not r['matches_oracle_K4_detection'] for r in comparisons),
        'decision': ('FIXED_THRESHOLD_RECALIBRATION_ALONE_INSUFFICIENT_FOR_ALL_FIELDS' if unresolved else
                     'ORACLE_THRESHOLDS_CAN_MATCH_FROZEN_K4_DETECTION_NOT_DEPLOYABLE'),
        'boundaries': {'posthoc': True, 'evaluation_truth_used': True, 'deployable_policy': False,
            'native_source_access': False, 'policy_replay_or_refit': False, 'action_space_oracle': False,
            'confirmation_or_statistical_guarantee': False, 'independent_reviewer': False,
            'node_error_copied_not_recomputed': True, 'adaptive_or_role_gain': False}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='recompute without writing and compare existing output')
    args = parser.parse_args(argv)
    launch = guard._state()
    if not args.check and launch['tracked_diff']:
        raise RuntimeError('commit diagnostic implementation before publishing evidence')
    inputs = {}
    for key, (relative, expected) in SOURCES.items():
        raw = (ROOT / relative).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'{key} artifact identity changed')
        inputs[key] = json.loads(raw)
    report = audit_result(**inputs)
    report['sources'] = {key: {'path': path, 'sha256': sha} for key, (path, sha) in SOURCES.items()}
    if args.check:
        path = ROOT / OUTPUT
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError('unsafe audit output path')
        if json.loads(path.read_bytes()) != report:
            raise ValueError('saved threshold diagnosis differs from recomputation')
    else:
        if guard._state() != launch:
            raise RuntimeError('repository changed during artifact audit')
        guard._exclusive(guard._output_path({'output_json': OUTPUT}), report)
    print(json.dumps({'output': OUTPUT, 'rows': len(report['rows']),
        'comparisons': len(report['comparisons']), 'decision': report['decision'],
        'recomputed_match': args.check}))
    return 0


if __name__ == '__main__':
    main()
