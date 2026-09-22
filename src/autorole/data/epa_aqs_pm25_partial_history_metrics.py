"""Native rolling-truth metrics with explicit censoring and paired month counts."""
from __future__ import annotations

import numpy as np

from autorole.data.epa_aqs_pm25_causal_acquisition_metrics import comparison_seed
from autorole.data.epa_aqs_pm25_event_profile import average_precision


HORIZONS = (0, 2, 6, 12, 24)


def episode_table(label, alarm, months):
    event, valid = label.field_event, label.field_valid
    alarm, months = np.asarray(alarm), np.asarray(months)
    if (alarm.shape != event.shape or months.shape != event.shape or alarm.dtype != np.bool_
            or np.any(event & ~valid)):
        raise ValueError('episode inputs must share truth and clock')
    active = event & valid
    starts = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int)) == 1)
    stops = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int)) == -1)
    rows = []
    for start, stop in zip(starts, stops):
        known = bool(start > 0 and valid[start - 1] and not event[start - 1])
        hits = np.flatnonzero(alarm[start:stop])
        delay = None if not len(hits) else int(hits[0])
        rows.append({'start': int(start), 'stop_exclusive': int(stop),
                     'observed_duration_hours': int(stop - start), 'onset_month': str(months[start]),
                     'known_onset': known, 'left_censored': not known,
                     'right_censored': bool(stop == len(event) or not valid[stop]),
                     'delay_hours': delay,
                     'detected_by': {str(h): bool(delay is not None and delay <= h) for h in HORIZONS}})
    monthly = {}
    for month in sorted(set(months)):
        selected = [row for row in rows if row['known_onset'] and row['onset_month'] == month]
        monthly[str(month)] = {'episodes': len(selected),
                               'detected_by': {str(h): sum(row['detected_by'][str(h)] for row in selected)
                                               for h in HORIZONS}}
    known_rows = [row for row in rows if row['known_onset']]
    detected = sum(row['detected_by']['6'] for row in known_rows)
    return {'rows': rows, 'monthly': monthly, 'known_onsets': len(known_rows),
            'left_censored_segments': len(rows) - len(known_rows),
            'right_censored_known_onsets': sum(row['right_censored'] for row in known_rows),
            'detected_within6h': detected,
            'detection_fraction6h': detected / len(known_rows) if known_rows else None,
            'never_detected_known_onsets': sum(row['delay_hours'] is None for row in known_rows)}


def _masked_mean(values, mask):
    return float(np.mean(values[mask])) if mask.any() else None


def _ap(event, scores, valid):
    if np.any(valid & event) and np.any(valid & ~event):
        return average_precision(event, scores, valid)
    return None


def metric_row(trace, truth, run, *, threshold, months, policy):
    if (not np.isfinite(threshold) or not np.isfinite(run.field_scores).all()
            or run.attempted.shape != trace.values.shape
            or any(array.shape != trace.values.shape or not np.isfinite(array).all()
                   for array in (run.means, run.variances, run.node_scores))):
        raise ValueError('invalid replay metrics input')
    valid, event = truth.field_valid, truth.field_event
    if run.field_scores.shape != valid.shape or len(months) != len(valid):
        raise ValueError('metric clock mismatch')
    alarm = run.field_scores >= threshold
    negatives = valid & ~event
    false_count = int(np.sum(negatives & alarm))
    cumulative = np.vstack([np.zeros((1, trace.values.shape[1]), dtype=int),
                            np.cumsum(trace.observed, axis=0)])
    counts = np.zeros(trace.values.shape, dtype=int)
    counts[23:] = cumulative[24:] - cumulative[:-24]
    complete = truth.node_valid & (counts == 24)
    incomplete = truth.node_valid & ~complete
    squared = (run.means - truth.severity * 15.) ** 2
    brier = (run.node_scores - (truth.severity >= 1.)) ** 2
    error_rows = {}
    for name, mask in [('all_valid_nodes', truth.node_valid), ('native_complete', complete),
                       ('native_incomplete', incomplete),
                       ('currently_unselected', truth.node_valid & ~run.attempted)]:
        error_rows[name] = {'cells': int(mask.sum()), 'MSE_ug_m3_squared': _masked_mean(squared, mask),
                            'node_exceedance_Brier': _masked_mean(brier, mask)}
    changes = np.any(run.attempted[1:] != run.attempted[:-1], axis=1)
    boundaries = np.r_[0, np.flatnonzero(changes) + 1, len(valid)]
    episode = episode_table(truth, alarm, months)
    monthly = {}
    clock = np.asarray(months)
    for month in sorted(set(months)):
        selected = clock == month
        mask = selected & valid
        negative = mask & ~event
        monthly[month] = {'valid_hours': int(mask.sum()), 'event_hours': int((mask & event).sum()),
                           'negative_hours': int(negative.sum()),
                           'false_alarm_hours': int((negative & alarm).sum()),
                           'event_AP': _ap(event, run.field_scores, mask),
                           **episode['monthly'][month]}
    # A compact integer bitmask preserves the exact action trace without N booleans per hour.
    bits = np.sum(run.attempted.astype(np.int64) * (1 << np.arange(trace.values.shape[1])), axis=1)
    return {'policy': policy, 'threshold': float(threshold), 'episodes': episode,
            'negative_hours': int(negatives.sum()), 'false_alarm_hours': false_count,
            'false_alarm_fraction': false_count / int(negatives.sum()) if negatives.any() else None,
            'event_AP': _ap(event, run.field_scores, valid), 'monthly': monthly,
            'node_error': error_rows, 'attempts': run.total_attempts, 'successes': run.total_successes,
            'attempts_per_node': run.attempted.sum(axis=0).tolist(),
            'action_changes': int(changes.sum()), 'dwell_hours': np.diff(boundaries).tolist(),
            'field_scores': run.field_scores.tolist(), 'attempted_node_bitmasks': bits.tolist()}


def paired_episode_comparison(candidate, control, *, field, samples=4000, base_seed=2026092203):
    left, right = candidate['episodes']['monthly'], control['episodes']['monthly']
    if set(left) != set(right):
        raise ValueError('paired policies must share all month keys')
    rows = []
    for month in sorted(left):
        count = left[month]['episodes']
        if count != right[month]['episodes']:
            raise ValueError('paired policies must share episode denominators')
        a, b = left[month]['detected_by']['6'], right[month]['detected_by']['6']
        if not 0 <= a <= count or not 0 <= b <= count:
            raise ValueError('invalid episode success counts')
        if count:
            rows.append({'month': month, 'episodes': count, 'candidate_detected': a, 'control_detected': b})
    count = sum(row['episodes'] for row in rows)
    delta = sum(row['candidate_detected'] - row['control_detected'] for row in rows) / count if count else None
    output = {'field': field, 'candidate': candidate['policy'], 'control': control['policy'],
              'months': rows, 'episodes': count, 'absolute_detection_gain': delta,
              'relative_detection_gain': None, 'interval95': None, 'pass': False}
    control_rate = sum(row['control_detected'] for row in rows) / count if count else 0.
    if control_rate:
        output['relative_detection_gain'] = delta / control_rate
    if len(rows) < 3 or count < 5:
        return {**output, 'status': 'INCONCLUSIVE_EPISODE_SUPPORT'}
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError('invalid bootstrap size')
    seed = comparison_seed(base_seed, field, candidate['policy'], control['policy'])
    counts = np.asarray([row['episodes'] for row in rows])
    differences = np.asarray([row['candidate_detected'] - row['control_detected'] for row in rows])
    draws = np.random.default_rng(seed).integers(0, len(rows), size=(samples, len(rows)))
    gains = differences[draws].sum(axis=1) / counts[draws].sum(axis=1)
    interval = np.quantile(gains, [.025, .975]).tolist()
    rates = [candidate['false_alarm_fraction'], control['false_alarm_fraction']]
    valid_rates = all(rate is not None and np.isfinite(rate) and 0 <= rate <= 1 for rate in rates)
    output.update({'status': 'SUPPORTED_COMPARISON', 'interval95': interval, 'seed': seed,
                   'bootstrap_samples': samples, 'nonworse_false_alarm': bool(valid_rates and rates[0] <= rates[1]),
                   'pass': bool(delta > 0 and interval[0] > 0 and valid_rates and rates[0] <= rates[1])})
    return output
