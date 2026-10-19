"""Shared acquisition/decoder replay and alarm calibration for the EPA successor.

No native loader or evaluation-year fitting is performed here. The caller owns
the recorded source/split boundary. A field score is a ranking score, not a
joint field-event probability.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta, timezone
from itertools import combinations
import math

import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import PaidView, PaidWindow, _integer, _readonly
from autorole.data.epa_aqs_pm25_event_profile import average_precision, who_rolling_label
from autorole.data.epa_aqs_pm25_window_gaussian import (
    GaussianWindowModel, WindowPosterior, condition_current, posterior_window,
    select_information, fit_window_model,
)


POLICIES = ('fit_static', 'public_periodic', 'fit_periodic', 'variance', 'threshold_brier', 'all_nodes')


def posterior_scores(posterior: WindowPosterior, *, threshold: float = 15.) -> np.ndarray:
    """Marginal latent rolling-mean exceedance probabilities, not native truth."""
    nodes = len(posterior.mean) // 2
    mean = posterior.mean[:nodes]
    variance = np.diag(posterior.covariance)[:nodes]
    if (not np.isfinite(threshold) or not np.isfinite(mean).all()
            or not np.isfinite(variance).all() or np.any(variance <= 0)):
        raise ValueError('invalid marginal Gaussian probability')
    return np.fromiter((.5 * math.erfc((threshold - m) / math.sqrt(2 * v))
                        for m, v in zip(mean, variance)), dtype=float, count=nodes)


@dataclass(frozen=True)
class WindowReplay:
    attempted: np.ndarray
    acquired: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    node_scores: np.ndarray
    field_scores: np.ndarray

    @property
    def total_attempts(self) -> int:
        return int(self.attempted.sum())

    @property
    def total_successes(self) -> int:
        return int(np.isfinite(self.acquired).sum())


def replay_window_policy(
    raw_values: np.ndarray, model: GaussianWindowModel, *, policy: str,
    budget: int = 4, static_nodes: tuple[int, ...] | None = None,
    stride: int | None = None, phase: int = 0,
) -> WindowReplay:
    """Same predecision, acquisition and posterior path for all comparison arms."""
    raw = np.asarray(raw_values)
    nodes = len(model.mean)
    if raw.ndim != 2 or raw.shape[1] != nodes or not raw.shape[0] or nodes < 2:
        raise ValueError('replay needs a nonempty trace matching at least two model nodes')
    if policy not in POLICIES:
        raise ValueError('unknown window policy')
    history = PaidWindow(nodes=nodes, budget=budget, window=model.window)
    if policy == 'fit_static':
        if static_nodes is None:
            raise ValueError('static policy needs fit-selected nodes')
        static_nodes = history.checked_nodes(static_nodes)
    elif static_nodes is not None:
        raise ValueError('static nodes supplied to a nonstatic policy')
    if policy == 'fit_periodic':
        if stride is None:
            raise ValueError('fitted periodic policy needs a selected stride')
        _integer(stride, 'stride', minimum=1)
        _integer(phase, 'phase')
        if stride not in (1, budget) or phase >= nodes:
            raise ValueError('periodic plan outside specified family')
    elif stride is not None or phase != 0:
        raise ValueError('periodic parameters supplied to an unfitted policy')
    if policy == 'all_nodes' and budget != nodes:
        raise ValueError('all-node reference must charge N attempts')
    acquired = np.full(raw.shape, np.nan)
    attempted = np.zeros(raw.shape, dtype=bool)
    means, variances, probabilities = (np.empty(raw.shape) for _ in range(3))
    for hour in range(len(raw)):
        prior = posterior_window(model, history.view(), before_next=True)
        if policy == 'fit_static':
            selected = static_nodes
        elif policy in ('public_periodic', 'fit_periodic'):
            selected = tuple(((budget if stride is None else stride) * hour + phase + j) % nodes
                             for j in range(budget))
        elif policy == 'all_nodes':
            selected = tuple(range(nodes))
        else:
            selected = select_information(model, prior, budget=budget, objective=policy)
        observations = raw[hour, list(selected)]
        # Advance validates selected data before it can change the decoding state.
        history.advance(hour, selected, observations)
        posterior = condition_current(model, prior, selected, observations)
        acquired[hour, list(selected)] = observations
        attempted[hour, list(selected)] = True
        means[hour] = posterior.mean[:nodes]
        variances[hour] = np.diag(posterior.covariance)[:nodes]
        probabilities[hour] = posterior_scores(posterior)
    field_scores = np.partition(probabilities, nodes - 2, axis=1)[:, -2]
    return WindowReplay(*(_readonly(array) for array in (
        attempted, acquired, means, variances, probabilities, field_scores)))


def fit_alarm_threshold(scores: np.ndarray, event: np.ndarray, valid: np.ndarray,
                        *, score_kind: str = 'probability') -> float:
    """Freeze a per-policy threshold at <=1% calibration negative-hour alarms.

    The exact order-statistic rule respects tied scores, including a no-alarm
    threshold above one. This makes no evaluation false-alarm guarantee.
    Explicit ranking scores use the identical rule in their original units;
    the default probability-range guard remains unchanged for existing callers.
    """
    score = np.asarray(scores, dtype=float)
    event, valid = np.asarray(event), np.asarray(valid)
    if (score_kind not in ('probability', 'ranking')
            or score.ndim != 1 or event.shape != score.shape or valid.shape != score.shape
            or event.dtype != np.bool_ or valid.dtype != np.bool_
            or not np.isfinite(score[valid]).all()
            or (score_kind == 'probability' and np.any((score[valid] < 0) | (score[valid] > 1)))):
        raise ValueError('invalid alarm calibration rows')
    negatives = score[valid & ~event]
    if len(negatives) < 100:
        raise ValueError('need at least 100 valid calibration negatives')
    allowed = len(negatives) // 100
    descending = np.sort(negatives)[::-1]
    return float(np.nextafter(descending[allowed], np.inf))


def rolling_truth(trace):
    return who_rolling_label(trace, threshold=15., window=24, minimum_observed=18, minimum_nodes=2)


def fixed_grid(length: int, *, count: int = 96, window: int = 24) -> np.ndarray:
    if length < window + count - 1:
        raise ValueError('too few distinct complete-window grid endpoints')
    return np.floor(np.linspace(window - 1, length - 1, count)).astype(int)


def _schedule_window(raw, endpoint, *, budget, static_nodes=None, stride=None, phase=0):
    """Exactly the last 24 charged hours of a fixed/periodic training policy."""
    hours = np.arange(endpoint - 23, endpoint + 1)
    attempted = np.zeros((24, raw.shape[1]), dtype=bool)
    if static_nodes is not None:
        attempted[:, list(static_nodes)] = True
    else:
        selected = (stride * hours[:, None] + phase + np.arange(budget)) % raw.shape[1]
        attempted[np.arange(24)[:, None], selected] = True
    paid = np.where(attempted, raw[hours], np.nan)
    return PaidView(_readonly(hours), _readonly(paid), _readonly(attempted),
                    24 * budget, int(np.isfinite(paid).sum()))


def select_fixed_plans(training_trace, model, *, budget=4):
    """Exhaustive prescribed training-grid search, not an evaluation-data search."""
    raw = training_trace.values
    nodes = raw.shape[1]
    if model.window != 24 or not 1 <= budget <= nodes:
        raise ValueError('selection needs the declared 24h model and valid budget')
    grid = fixed_grid(len(raw))
    truth = rolling_truth(training_trace)
    event, valid = truth.field_event[grid], truth.field_valid[grid]
    if np.sum(valid & event) < 2 or np.sum(valid & ~event) < 2:
        raise ValueError('training grid lacks two positive and two negative rows')
    rows = []
    specs = [('fit_static', {'static_nodes': subset}) for subset in combinations(range(nodes), budget)]
    specs += [('fit_periodic', {'stride': stride, 'phase': phase})
              for stride in sorted({1, budget}) for phase in range(nodes)]
    for policy, kwargs in specs:
        scores = []
        for endpoint in grid:
            view = _schedule_window(raw, int(endpoint), budget=budget, **kwargs)
            marginal = posterior_scores(posterior_window(model, view))
            scores.append(float(np.partition(marginal, nodes - 2)[-2]))
        scores = np.asarray(scores)
        rows.append({'policy': policy, **kwargs,
                     'event_AP': average_precision(event, scores, valid),
                     'squared_field_score_error': float(np.mean((scores[valid] - event[valid]) ** 2)),
                     'scores': scores.tolist()})
    def rank(row):
        tie = tuple(row['static_nodes']) if row['policy'] == 'fit_static' else (row['stride'], row['phase'])
        return (-row['event_AP'], row['squared_field_score_error'], tie)
    best_static = min((row for row in rows if row['policy'] == 'fit_static'), key=rank)
    best_periodic = min((row for row in rows if row['policy'] == 'fit_periodic'), key=rank)
    return {'static_nodes': tuple(best_static['static_nodes']),
            'stride': best_periodic['stride'], 'phase': best_periodic['phase'],
            'grid': grid.tolist(), 'grid_event': event.tolist(), 'grid_valid': valid.tolist(),
            'candidates': rows}


def plan_kwargs(plan, policy):
    if policy == 'fit_static':
        return {'static_nodes': tuple(plan['selection']['static_nodes'])}
    if policy == 'fit_periodic':
        return {key: plan['selection'][key] for key in ('stride', 'phase')}
    return {}


def _local_times(trace, offset):
    if any(stamp.utcoffset() != timedelta(0) for stamp in trace.timestamps_gmt):
        raise ValueError('GMT timestamps must be timezone-aware UTC')
    local = tuple(stamp.astimezone(timezone(timedelta(hours=offset))) for stamp in trace.timestamps_gmt)
    if (not local or any(stamp.year != trace.year for stamp in local)
            or any(right - left != timedelta(hours=1) for left, right in zip(local, local[1:]))):
        raise ValueError('trace must contain consecutive local-standard hours in its declared year')
    return local


def fit_window_plan(training_trace, calibration_trace, *, offset, calibration_start_month=9):
    """Shared core for full native splits and short source-free split fixtures."""
    training_local = _local_times(training_trace, offset)
    calibration_local = _local_times(calibration_trace, offset)
    if (training_trace.year != calibration_trace.year
            or training_trace.deployment != calibration_trace.deployment
            or training_trace.node_ids != calibration_trace.node_ids
            or not np.array_equal(training_trace.coordinates_lat_lon, calibration_trace.coordinates_lat_lon)
            or calibration_start_month not in (9, 10, 11, 12)
            or any(stamp.month >= calibration_start_month for stamp in training_local)
            or any(stamp.month < calibration_start_month for stamp in calibration_local)):
        raise ValueError('fit/calibration split or roster mismatch')
    model = fit_window_model(training_trace.values)
    selection = select_fixed_plans(training_trace, model)
    plan = {'model': model, 'selection': selection, 'offset': offset,
            'deployment': training_trace.deployment, 'fit_year': training_trace.year,
            'node_ids': training_trace.node_ids, 'coordinates_lat_lon': training_trace.coordinates_lat_lon,
            'calibration_start_month': calibration_start_month,
            'thresholds': {}, 'calibration': {},
            'training_hours': len(training_local), 'calibration_hours': len(calibration_local)}
    truth = rolling_truth(calibration_trace)
    for policy in POLICIES:
        budget = len(model.mean) if policy == 'all_nodes' else 4
        run = replay_window_policy(calibration_trace.values, model, policy=policy, budget=budget,
                                   **plan_kwargs(plan, policy))
        threshold = fit_alarm_threshold(run.field_scores, truth.field_event, truth.field_valid)
        negatives = truth.field_valid & ~truth.field_event
        plan['thresholds'][policy] = threshold
        plan['calibration'][policy] = {
            'negative_hours': int(negatives.sum()),
            'false_alarm_hours': int(np.sum(negatives & (run.field_scores >= threshold))),
            'sensing_attempts': run.total_attempts, 'successful_sensing': run.total_successes,
            'field_scores': run.field_scores.tolist(),
        }
    return plan


def choose_calibration_start(trace, *, offset):
    """v2 split decision uses FIT-YEAR AVAILABILITY ONLY, never values or labels."""
    local = _local_times(trace, offset)
    month = np.array([stamp.month for stamp in local])
    checks = []
    for cut in (9, 10, 11, 12):
        known = trace.observed[month < cut]
        common = known.astype(int).T @ known.astype(int)
        consecutive = (known[:-1] & known[1:]).sum(axis=0)
        counts = known.sum(axis=0)
        enough = bool(counts.min() >= 48 and common.min() >= 24 and consecutive.min() >= 24)
        checks.append({'calibration_start_month': cut, 'minimum_node_observed': int(counts.min()),
                       'minimum_pair_common': int(common.min()),
                       'minimum_node_consecutive_pairs': int(consecutive.min()), 'fit_support_pass': enough})
        if enough:
            return cut, checks
    raise ValueError('no fit-supported calendar cut leaving at least December for calibration')


def fit_annual_window_plan(trace, *, offset):
    local = _local_times(trace, offset)
    if len(local) != 8760 or (local[0].month, local[0].day, local[0].hour) != (1, 1, 0):
        raise ValueError('native plan requires a complete non-leap local-standard year')
    cut, support = choose_calibration_start(trace, offset=offset)
    split = next(index for index, stamp in enumerate(local) if stamp.month == cut)
    def segment(start, stop):
        return replace(trace, timestamps_gmt=trace.timestamps_gmt[start:stop],
                       values=_readonly(trace.values[start:stop]), observed=_readonly(trace.observed[start:stop]),
                       qualifiers=_readonly(trace.qualifiers[start:stop]))
    plan = fit_window_plan(segment(0, split), segment(split, len(local)), offset=offset,
                           calibration_start_month=cut)
    plan['availability_only_split_checks'] = support
    return plan


def sampled_current_oracle(trace, model, periodic_run, *, budget=4):
    """Illegal current-outcome search at fixed periodic-history states only."""
    truth = rolling_truth(trace)
    grid = fixed_grid(len(trace.values))
    nodes = len(model.mean)
    subsets = tuple(combinations(range(nodes), budget))
    if periodic_run.attempted.shape != trace.values.shape:
        raise ValueError('oracle periodic history shape mismatch')
    expected = (budget * np.arange(len(trace.values))[:, None] + np.arange(budget)) % nodes
    mask = np.zeros(trace.values.shape, dtype=bool)
    mask[np.arange(len(mask))[:, None], expected] = True
    if not np.array_equal(periodic_run.attempted, mask):
        raise ValueError('oracle requires prescribed public periodic history')
    if not np.array_equal(periodic_run.acquired, np.where(mask, trace.values, np.nan), equal_nan=True):
        raise ValueError('oracle reference paid observations differ from source')
    rows = []
    for endpoint in grid:
        hour = int(endpoint)
        if not truth.field_valid[hour]:
            rows.append({'hour': hour, 'valid': False})
            continue
        # The current row is blank before acquisition, including at hour 23.
        paid = np.full((24, nodes), np.nan)
        attempted = np.zeros((24, nodes), dtype=bool)
        paid[:-1] = periodic_run.acquired[hour - 23:hour]
        attempted[:-1] = periodic_run.attempted[hour - 23:hour]
        view = PaidView(np.arange(hour - 23, hour + 1), paid, attempted,
                        int(attempted.sum()), int(np.isfinite(paid).sum()))
        prior = posterior_window(model, view)
        target = bool(truth.field_event[hour])
        best = None
        reference_subset = tuple(np.flatnonzero(mask[hour]))
        reproduced_reference = None
        for subset in subsets:
            marginal = posterior_scores(condition_current(model, prior, subset, trace.values[hour, list(subset)]))
            score = float(np.partition(marginal, nodes - 2)[-2])
            if subset == reference_subset:
                reproduced_reference = score
            loss = (score - target) ** 2
            entry = (loss, subset, score)
            if best is None or entry < best:
                best = entry
        reference_score = float(periodic_run.field_scores[hour])
        if reproduced_reference is None or not np.isclose(reproduced_reference, reference_score, rtol=0, atol=1e-10):
            raise ValueError('oracle reference score does not reproduce under the shared decoder')
        reference_loss = (reference_score - target) ** 2
        if best[0] > reference_loss + 1e-10:
            raise ValueError('exhaustive oracle failed to dominate included periodic action')
        rows.append({'hour': hour, 'valid': True, 'field_event': target,
                     'periodic_score': reference_score, 'oracle_score': best[2],
                     'selected': best[1], 'periodic_squared_score_error': reference_loss,
                     'oracle_squared_score_error': best[0], 'loss_reduction': reference_loss - best[0]})
    return {'role': 'ILLEGAL_SAMPLED_ONE_STEP_NOT_A_TRAJECTORY_OR_DETECTION_CEILING',
            'rows': rows, 'subsets_per_valid_hour': len(subsets)}
