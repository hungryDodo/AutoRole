"""Paid-history observability certificates for the native EPA AQS replay.

These are acquisition facts, not a controller, decoder, radio model, or an
estimate of an unobserved native mean.  In particular, 18 paid observations
make a site eligible for the task label but do not identify its 24-hour native
mean.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import _integer, _readonly, replay_paid_history
from autorole.data.epa_aqs_pm25_partial_history import _local_times, rolling_truth
from autorole.data.epa_aqs_pm25_partial_history_metrics import episode_table


def budget_bounds(nodes, budget, window=24, minimum=18):
    """Necessary slot bounds; ``eligible`` is not a full-mean guarantee."""
    nodes = _integer(nodes, 'nodes', minimum=1)
    budget = _integer(budget, 'budget', minimum=1)
    window = _integer(window, 'window', minimum=1)
    minimum = _integer(minimum, 'minimum', minimum=1)
    if budget > nodes:
        raise ValueError('budget exceeds nodes')
    if minimum > window:
        raise ValueError('minimum exceeds window')
    slots = window * budget
    complete = min(nodes, budget)
    return {
        'nodes': nodes, 'budget': budget, 'window_hours': window, 'minimum_successes': minimum,
        'available_attempt_slots': slots,
        'cold_minimum_sample_hours': minimum,
        'cold_minimum_last_index': minimum - 1,
        'full_calendar_startup_attempt_slots': window,
        'eligible_origin_upper_bound_necessary': min(nodes, slots // minimum),
        'eligible_origin_upper_bound_not_sufficient': True,
        'minimum18_does_not_identify_mean': True,
        'exact_all_nodes_window_attempts': nodes * window,
        'exact_complete_origin_upper_bound_necessary': complete,
        'exact_truth_requires_complete_24h_attempts_per_origin_under_unknown_missingness': True,
        'audit_slots_after_two_fully_attempted_origins': (budget - 2) * window,
        'cold_minimum_successful_hours_for_count_eligibility': minimum,
        'cold_earliest_sample_index_for_count_eligibility': minimum - 1,
        'cold_calendar_slots_for_complete_window': window,
        'assumptions': 'truthful native availability and ideal delivery; not a missingness guarantee',
    }


@dataclass(frozen=True)
class PaidCertificates:
    success_count: np.ndarray
    attempted_count: np.ndarray
    complete_attempt_window: np.ndarray
    known_valid_origin: np.ndarray
    known_positive_origin: np.ndarray
    positive_certificate: np.ndarray
    not_event_certificate: np.ndarray
    unknown_origins: np.ndarray


def paid_certificates(acquired, attempted, window=24, minimum=18, threshold=15., minimum_nodes=2):
    """Certificates from paid cells only; a non-alarm is not an observed negative.

    The certificates assume a truthful native source and ideal delivery.  They
    do not apply where a packet loss or synthetic acquisition failure hides an
    otherwise available source value.
    """
    window = _integer(window, 'window', minimum=1)
    minimum = _integer(minimum, 'minimum', minimum=1)
    minimum_nodes = _integer(minimum_nodes, 'minimum_nodes', minimum=1)
    if minimum > window:
        raise ValueError('minimum exceeds window')
    if not isinstance(threshold, (int, float, np.integer, np.floating)) or not np.isfinite(threshold):
        raise ValueError('threshold must be finite')
    if np.iscomplexobj(acquired):
        raise ValueError('acquired values must be real')
    values, mask = np.asarray(acquired, dtype=float), np.asarray(attempted)
    if values.ndim != 2 or values.shape[0] == 0 or mask.shape != values.shape or mask.dtype != np.bool_:
        raise ValueError('acquired and attempted must be nonempty matching matrices with a boolean mask')
    if np.isinf(values).any() or np.any(np.isfinite(values) & ~mask):
        raise ValueError('finite acquired values must be attempted')
    hours, nodes = values.shape
    if minimum_nodes > nodes:
        raise ValueError('minimum nodes exceeds origins')
    finite = np.isfinite(values)
    success_prefix = np.vstack((np.zeros((1, nodes), dtype=int), np.cumsum(finite, axis=0)))
    attempt_prefix = np.vstack((np.zeros((1, nodes), dtype=int), np.cumsum(mask, axis=0)))
    sum_prefix = np.vstack((np.zeros((1, nodes)), np.cumsum(np.where(finite, values, 0.), axis=0)))
    successes = np.zeros((hours, nodes), dtype=int)
    attempts = np.zeros((hours, nodes), dtype=int)
    paid_sum = np.zeros_like(values)
    endpoints = np.arange(hours)
    starts = np.maximum(0, endpoints + 1 - window)
    successes[endpoints] = success_prefix[endpoints + 1] - success_prefix[starts]
    attempts[endpoints] = attempt_prefix[endpoints + 1] - attempt_prefix[starts]
    paid_sum[endpoints] = sum_prefix[endpoints + 1] - sum_prefix[starts]
    complete = attempts == window
    valid = complete & (successes >= minimum)
    means = np.divide(paid_sum, successes, out=np.full(values.shape, np.nan), where=successes > 0)
    positive = valid & (means >= threshold)
    unknown = ~complete
    positive_certificate = positive.sum(axis=1) >= minimum_nodes
    not_event_certificate = (positive.sum(axis=1) + unknown.sum(axis=1)) < minimum_nodes
    return PaidCertificates(*(_readonly(item) for item in (
        successes, attempts, complete, valid, positive, positive_certificate, not_event_certificate, unknown)))


def _policy(nodes, budget, policy, static_nodes):
    if policy == 'public_periodic':
        if static_nodes is not None:
            raise ValueError('static nodes supplied to public periodic policy')
        return lambda hour, view: tuple((budget * hour + j) % nodes for j in range(budget))
    if policy != 'fit_static' or static_nodes is None:
        raise ValueError('policy must be public_periodic or fit_static with static nodes')
    selected = tuple(_integer(node, 'static node') for node in static_nodes)
    if len(selected) != budget or len(set(selected)) != budget or not selected or max(selected) >= nodes:
        raise ValueError('static nodes must contain exactly budget distinct in-range nodes')
    return lambda hour, view: selected


def evaluate_certificate_policy(trace, *, budget, policy, static_nodes=None, offset):
    """Replay only paid observations and evaluate positive certificates externally."""
    nodes = len(trace.node_ids)
    budget = _integer(budget, 'budget', minimum=1)
    if budget > nodes:
        raise ValueError('budget exceeds nodes')
    local = _local_times(trace, offset)  # rejects compressed or non-native clocks
    raw = np.asarray(trace.values, dtype=float)
    if raw.shape != (len(local), nodes) or not np.array_equal(np.isfinite(raw), trace.observed):
        raise ValueError('trace source values and availability disagree')
    replay = replay_paid_history(raw, budget=budget, policy=_policy(nodes, budget, policy, static_nodes))
    certificates = paid_certificates(replay.values, replay.attempted)
    truth = rolling_truth(trace)  # evaluator-only native rolling label
    alarm = certificates.positive_certificate
    if np.any(alarm & truth.field_valid & ~truth.field_event):
        raise ValueError('positive paid certificate contradicted truthful native rolling truth')
    months = tuple(stamp.strftime('%Y-%m') for stamp in local)
    episodes = episode_table(truth, alarm, months)
    negative = truth.field_valid & ~truth.field_event
    false_count = int(np.sum(negative & alarm))
    monthly = {}
    for month in sorted(set(months)):
        selected = np.asarray(months) == month
        mask, negatives = selected & truth.field_valid, selected & negative
        monthly[month] = {
            'valid_hours': int(mask.sum()), 'event_hours': int((mask & truth.field_event).sum()),
            'negative_hours': int(negatives.sum()), 'false_alarm_hours': int((negatives & alarm).sum()),
            **episodes['monthly'][month],
        }
    bits = np.sum(replay.attempted.astype(np.int64) * (1 << np.arange(nodes)), axis=1)
    return {
        'policy': policy, 'budget': budget, 'field_score_kind': 'positive_certificate_not_probability',
        'episodes': episodes, 'monthly': monthly, 'negative_hours': int(negative.sum()),
        'false_alarm_hours': false_count,
        'false_alarm_fraction': false_count / int(negative.sum()) if negative.any() else None,
        'attempts': replay.total_attempts, 'successes': replay.final_view.total_successes,
        'attempted_node_bitmasks': bits.tolist(), 'alarm_hours': alarm.tolist(),
        'complete_origin_counts': certificates.complete_attempt_window.sum(axis=1).astype(int).tolist(),
        'aggregate_known_sites': certificates.known_valid_origin.sum(axis=1).astype(int).tolist(),
        'positive_certificate_counts': certificates.known_positive_origin.sum(axis=1).astype(int).tolist(),
        'not_event_certificate_hours': certificates.not_event_certificate.tolist(),
        'positive_alarm_only': True, 'nonalarm_is_observed_negative': False,
        'native_truth_evaluator_only': True,
    }
