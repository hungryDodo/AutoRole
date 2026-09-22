#!/usr/bin/env python3
"""Artifact-only post-hoc review; synthetic probes are NOT native policy results."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from autorole.data.epa_aqs_pm25_paid_history import PaidWindow
from autorole.data.epa_aqs_pm25_window_gaussian import (
    GaussianWindowModel, posterior_window, select_information, threshold_brier_gain,
)

PARENT = ROOT / 'outputs/p1r_epa_aqs/epa_aqs_pm25_partial_history_feasibility_v2.json'
PARENT_SHA = 'd910573024ce889ba72b165c73f9afb0e62b64069d1e1ed5873ebb372156016a'
OUTPUT = ROOT / 'outputs/p1r_epa_aqs/epa_aqs_pm25_partial_history_result_audit_v1.json'


def trace_summary(row, field):
    """Recount saved actions, alarm errors and known-onset six-hour detections."""
    n, hours = len(field['node_ids']), field['hours']
    bits = row['attempted_node_bitmasks']
    budget = 4 if row['budget_matched'] else n
    if (len(bits) != hours or any(type(b) is not int or not 0 <= b < 1 << n
                               or b.bit_count() != budget for b in bits)):
        raise ValueError('invalid action roster or acquisition budget')
    counts = [sum(bool(b & (1 << node)) for b in bits) for node in range(n)]
    if counts != row['attempts_per_node'] or sum(counts) != row['attempts']:
        raise ValueError('saved acquisition counts disagree with action trace')
    event = np.asarray(field['field_event'], dtype=bool)
    valid = np.asarray(field['field_valid'], dtype=bool)
    score = np.asarray(row['field_scores'], dtype=float)
    if (event.shape != (hours,) or valid.shape != event.shape or score.shape != event.shape
            or not np.isfinite(score).all() or np.any(event & ~valid)):
        raise ValueError('invalid field truth or score trace')
    alarm = score >= row['threshold']
    negative = valid & ~event
    if (int(negative.sum()) != row['negative_hours']
            or int((negative & alarm).sum()) != row['false_alarm_hours']):
        raise ValueError('saved alarm counts disagree with trace')
    expected_fpr = float((negative & alarm).sum() / negative.sum()) if negative.any() else None
    if expected_fpr != row['false_alarm_fraction']:
        raise ValueError('saved false alarm fraction disagrees with trace')
    transitions = np.diff(np.r_[False, event, False].astype(int))
    starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    table = row['episodes']['rows']
    if len(table) != len(starts):
        raise ValueError('saved episode segments disagree with trace')
    known_count = hit_count = 0
    for start, stop, saved in zip(starts, stops, table):
        known = bool(start and valid[start - 1] and not event[start - 1])
        hits = np.flatnonzero(alarm[start:stop])
        delay = int(hits[0]) if len(hits) else None
        hit = delay is not None and delay <= 6
        if (saved['start'] != start or saved['stop_exclusive'] != stop
                or saved['known_onset'] != known or saved['delay_hours'] != delay
                or saved['detected_by']['6'] != hit):
            raise ValueError('saved episode decision disagrees with trace')
        known_count += known
        hit_count += known and hit
    if (known_count != row['episodes']['known_onsets']
            or hit_count != row['episodes']['detected_within6h']):
        raise ValueError('saved primary detection counts disagree with trace')
    first_four = np.asarray(bits) == 15
    fraction = lambda mask: float(first_four[mask].mean()) if mask.any() else None
    return {'field': row['field'], 'policy': row['policy'], 'known_onsets': known_count,
            'detected_within6h': hit_count, 'false_alarm_fraction': expected_fpr,
            'event_AP': row['event_AP'], 'attempts_per_node': counts,
            'first_four_action_hours': int(first_four.sum()),
            'first_four_action_fraction': float(first_four.mean()),
            'first_four_nonevent_fraction': fraction(negative),
            'first_four_event_fraction': fraction(event),
            'first_four_attempt_share': sum(counts[:4]) / sum(counts),
            'MSE_ug_m3_squared': row['node_error']['all_valid_nodes']['MSE_ug_m3_squared'],
            'complete_window_Brier': row['node_error']['native_complete']['node_exceedance_Brier']}


def synthetic_probe(model, value):
    """One 24-hour periodic paid history with constant synthetic values, no native data."""
    n = len(model.mean)
    history = PaidWindow(nodes=n, budget=4)
    for hour in range(24):
        selected = tuple((4 * hour + index) % n for index in range(4))
        history.advance(hour, selected, [value] * 4)
    prior = posterior_window(model, history.view(), before_next=True)
    variance = np.diag(prior.covariance)[:n]
    gains = [float(threshold_brier_gain(prior.mean[:n], variance,
        prior.covariance[:n, n + k] ** 2 / (prior.covariance[n + k, n + k]
        + model.measurement_nugget[k])).sum()) for k in range(n)]
    # Product of both tails avoids losing the tiny upper tail through 1-CDF cancellation.
    z = (prior.mean[:n] - 15.) / np.sqrt(variance)
    brier = sum(.25 * math.erfc(float(x) / math.sqrt(2))
                * math.erfc(-float(x) / math.sqrt(2)) for x in z)
    return {'synthetic_paid_value_ug_m3': value, 'largest_singleton_Brier_gain': max(gains),
            'numeric_total_current_node_Brier': brier,
            'all_information_value_below_tie_tolerance_in_this_probe': brier < 1e-12,
            'selected': list(select_information(model, prior, budget=4, objective='threshold_brier'))}


def audit_result(result):
    rows = [trace_summary(row, result['fields'][row['field']]) for row in result['rows']]
    comparisons = []
    for row in result['comparisons']:
        months = row['months']
        counts = np.asarray([m['episodes'] for m in months])
        differences = np.asarray([m['candidate_detected'] - m['control_detected'] for m in months])
        draws = np.random.default_rng(row['seed']).integers(
            0, len(months), size=(row['bootstrap_samples'], len(months)))
        interval = np.quantile(differences[draws].sum(axis=1) / counts[draws].sum(axis=1), [.025, .975]).tolist()
        if interval != row['interval95'] or float(differences.sum() / counts.sum()) != row['absolute_detection_gain']:
            raise ValueError('saved paired interval or effect disagrees with monthly counts')
        comparisons.append({key: row[key] for key in ('field', 'control', 'absolute_detection_gain', 'interval95', 'pass')})
    probes = {key: [synthetic_probe(GaussianWindowModel(**fit['model']), value)
                   for value in (10., 15., 20.)] for key, fit in result['fits'].items()}
    return {'schema': 'autorole.epa_partial_history_result_audit.v1', 'rows': rows,
            'comparisons': comparisons, 'synthetic_probes': probes,
            'checks': {'action_and_alarm_traces': len(rows), 'paired_intervals': len(comparisons)},
            'boundaries': {'posthoc': True, 'native_replay_or_fit': False, 'independent_reviewer': False,
                          'synthetic_probes_are_native_rootcause_attribution': False,
                          'AP_and_node_error_are_copied_not_independently_recomputed': True},
            'interpretation': 'Observed action concentration plus a verified synthetic near-zero-utility mechanism; '
                'native per-decision utilities were not retained, so fraction of native ties and causal performance '
                'attribution remain unresolved. Do not reopen the rejected controller by tolerance-only tuning.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    payload = PARENT.read_bytes()
    if hashlib.sha256(payload).hexdigest() != PARENT_SHA:
        raise ValueError('result artifact identity changed')
    report = audit_result(json.loads(payload))
    report['source_artifact'] = {'path': str(PARENT.relative_to(ROOT)), 'sha256': PARENT_SHA}
    encoded = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if any(path.is_symlink() for path in (OUTPUT, *OUTPUT.parents)):
        raise ValueError('unsafe audit output path')
    if args.check:
        if OUTPUT.read_text() != encoded:
            raise ValueError('existing result audit differs from recomputation')
    else:
        with OUTPUT.open('x') as stream:
            stream.write(encoded)
    print(json.dumps({'output': str(OUTPUT), 'checks': report['checks'], 'recomputed_match': args.check}))


if __name__ == '__main__':
    main()
