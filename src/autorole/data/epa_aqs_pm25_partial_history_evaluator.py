"""Six-arm/four-field assembly; native loading and resource guarding stay outside."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from autorole.data.epa_aqs_pm25_event_profile import sha256_path

from autorole.data.epa_aqs_pm25_paid_history import PaidView
from autorole.data.epa_aqs_pm25_partial_history import (
    POLICIES, _local_times, fit_annual_window_plan, fixed_grid, plan_kwargs,
    replay_window_policy, rolling_truth, sampled_current_oracle,
)
from autorole.data.epa_aqs_pm25_partial_history_metrics import metric_row, paired_episode_comparison
from autorole.data.epa_aqs_pm25_window_gaussian import posterior_window, select_information


ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_partial_history_feasibility.yaml'
FIELDS_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_causal_acquisition_feasibility.yaml'
CONTROLS = ('fit_static', 'public_periodic', 'fit_periodic', 'variance')


def load_config():
    config = yaml.safe_load(CONFIG.read_text())
    source = config['source']
    for key in ('development_boundary', 'reuse_fields_from'):
        relative = Path(source[key])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('invalid source configuration path')
        if sha256_path(ROOT / relative) != source[key + '_sha256']:
            raise ValueError('source configuration identity changed')
    if (source['allowed_years'] != [2021, 2022, 2023] or source['excluded_year'] != 2024
            or source['excluded_deployment'] != 'detroit'):
        raise ValueError('held source boundary changed')
    return config


def field_specs():
    load_config()
    return yaml.safe_load(FIELDS_CONFIG.read_text())['source']['fields']


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


def serialize_plan(plan):
    return json_value({**plan, 'model': asdict(plan['model'])})


def prepare_window_fields(traces):
    """Native full-year fitter caches the ENTIRE Philadelphia plan, not just priors."""
    specs = field_specs()
    allowed = {(spec[f'{kind}_deployment'], spec[f'{kind}_year'])
               for spec in specs for kind in ('fit', 'evaluation')}
    if set(traces) != allowed or any((trace.deployment, trace.year) != key for key, trace in traces.items()):
        raise ValueError('trace roster or identity differs from consumed development boundary')
    offsets = {'philadelphia': -5, 'chicago': -6, 'minneapolis': -6}
    cache, prepared = {}, {}
    for spec in specs:
        fit_key = spec['fit_deployment'], spec['fit_year']
        eval_key = spec['evaluation_deployment'], spec['evaluation_year']
        if fit_key not in cache:
            cache[fit_key] = fit_annual_window_plan(traces[fit_key], offset=offsets[fit_key[0]])
        prepared[spec['id']] = (traces[eval_key], cache[fit_key])
    return prepared


def mechanism_checks(trace, plan, original):
    """Bounded actual-trace interventions; not additional task performance rows."""
    model = plan['model']
    raw = trace.values[:96]
    hidden = raw.copy()
    hidden[~original.attempted[:len(raw)]] = np.nan
    rerun = replay_window_policy(hidden, model, policy='threshold_brier')
    hidden_ok = bool(np.array_equal(rerun.attempted, original.attempted[:len(raw)])
                     and np.array_equal(rerun.field_scores, original.field_scores[:len(raw)]))
    cut = len(raw) // 2
    future = raw.copy()
    future[cut:] += 10 * np.sqrt(np.diag(model.spatial_covariance))
    changed = replay_window_policy(future, model, policy='threshold_brier')
    prefix_ok = bool(np.array_equal(changed.attempted[:cut + 1], original.attempted[:cut + 1])
                     and np.array_equal(changed.field_scores[:cut], original.field_scores[:cut]))
    witness = None
    # A fixed endpoint/node/shift order avoids an open-ended perturbation search.
    for endpoint in fixed_grid(len(trace.values))[::12]:
        hour = int(endpoint) + 1
        values = original.acquired[hour - 24:hour].copy()
        attempted = original.attempted[hour - 24:hour]
        view = PaidView(np.arange(hour - 24, hour), values, attempted, int(attempted.sum()),
                        int(np.isfinite(values).sum()))
        before = select_information(model, posterior_window(model, view, before_next=True),
                                    budget=4, objective='threshold_brier')
        for node in range(values.shape[1]):
            known = np.isfinite(values[:, node])
            if not known[1:].any():
                continue
            for shift in (-5., 5.):
                mutated = values.copy()
                mutated[known, node] += shift * np.sqrt(model.spatial_covariance[node, node])
                altered = PaidView(view.hours, mutated, attempted, view.total_attempts, view.total_successes)
                after = select_information(model, posterior_window(model, altered, before_next=True),
                                           budget=4, objective='threshold_brier')
                if after != before:
                    witness = {'decision_hour': hour, 'node': node, 'shift_training_SD': shift,
                               'before': before, 'after': after}
                    break
            if witness is not None:
                break
        if witness is not None:
            break
    return {'hidden_value_and_missingness_prefix_invariance': hidden_ok,
            'future_value_action_prefix_invariance': prefix_ok,
            'observation_conditioned_action_difference': witness is not None,
            'value_response_witness': witness,
            'scope': '96hour_prefix_and_8_fixed_paid_history_views_not_exhaustive'}


def evaluate_window_field(trace, plan, *, field):
    """The same full per-field pipeline is used by production and resource gate."""
    local = _local_times(trace, plan['offset'])
    months = tuple(stamp.strftime('%Y-%m') for stamp in local)
    truth = rolling_truth(trace)
    by_policy, replays, rows = {}, {}, []
    for policy in POLICIES:
        budget = len(trace.node_ids) if policy == 'all_nodes' else 4
        replay = replay_window_policy(trace.values, plan['model'], policy=policy, budget=budget,
                                       **plan_kwargs(plan, policy))
        if not np.all(replay.attempted.sum(axis=1) == budget):
            raise ValueError('per-hour acquisition budget mismatch')
        row = metric_row(trace, truth, replay, threshold=plan['thresholds'][policy],
                         months=months, policy=policy)
        row.update({'field': field, 'budget_matched': policy != 'all_nodes',
                     'fit_id': f'{plan["deployment"]}_{plan["fit_year"]}'})
        rows.append(row)
        by_policy[policy] = row
        if policy in ('public_periodic', 'threshold_brier'):
            replays[policy] = replay
    comparisons = [paired_episode_comparison(by_policy['threshold_brier'], by_policy[control], field=field)
                   for control in CONTROLS]
    checks = mechanism_checks(trace, plan, replays['threshold_brier'])
    details = {'node_ids': trace.node_ids, 'coordinates_lat_lon': trace.coordinates_lat_lon,
               'hours': len(local), 'local_start': local[0].isoformat(), 'offset': plan['offset'],
               'field_event': truth.field_event, 'field_valid': truth.field_valid,
               'sampled_oracle': sampled_current_oracle(trace, plan['model'], replays['public_periodic'])}
    return rows, comparisons, checks, details


def evaluate_window_matrix(prepared, *, require_annual=True):
    specs = field_specs()
    if set(prepared) != {spec['id'] for spec in specs}:
        raise ValueError('incomplete or extra prepared field roster')
    previous_plans = {}
    for spec in specs:
        trace, plan = prepared[spec['id']]
        if (trace.deployment, trace.year) != (spec['evaluation_deployment'], spec['evaluation_year']):
            raise ValueError('evaluation source identity mismatch')
        if (plan['deployment'], plan['fit_year']) != (spec['fit_deployment'], spec['fit_year']):
            raise ValueError('fit source identity mismatch')
        if (tuple(plan['node_ids']) != trace.node_ids
                or not np.array_equal(plan['coordinates_lat_lon'], trace.coordinates_lat_lon)):
            raise ValueError('fit/evaluation node roster or physical coordinates mismatch')
        if set(plan['thresholds']) != set(POLICIES):
            raise ValueError('missing policy alarm calibration')
        local = _local_times(trace, plan['offset'])
        if require_annual and (len(local) != 8760 or (local[0].month, local[0].day, local[0].hour) != (1, 1, 0)):
            raise ValueError('native evaluation requires complete annual inputs')
        fit_key = plan['deployment'], plan['fit_year']
        serialized = serialize_plan(plan)
        if fit_key in previous_plans and previous_plans[fit_key] != serialized:
            raise ValueError('repeated fit identity must reuse complete plan including thresholds')
        previous_plans[fit_key] = serialized
    config = load_config()
    if require_annual and not config['resources']['native_replay_authorized_by_this_design_stage']:
        raise ValueError('native replay disabled until production resource gate is ready')
    fits = {f'{key[0]}_{key[1]}': value for key, value in previous_plans.items()}
    rows, comparisons, fields, checks = [], [], {}, {}
    for spec in specs:
        field = spec['id']
        trace, plan = prepared[field]
        field_rows, field_comparisons, checks[field], fields[field] = evaluate_window_field(trace, plan, field=field)
        rows.extend(field_rows)
        comparisons.extend(field_comparisons)
    mechanisms_pass = all(all(row[key] for key in (
        'hidden_value_and_missingness_prefix_invariance', 'future_value_action_prefix_invariance',
        'observation_conditioned_action_difference')) for row in checks.values())
    supported = all(row['status'] == 'SUPPORTED_COMPARISON' for row in comparisons)
    passed = bool(require_annual and mechanisms_pass and supported and all(row['pass'] for row in comparisons))
    decision = ('ADVANCE_GAUSSIAN_RISK_CONTROLLER' if passed else
                'REJECT_SPECIFIED_GAUSSIAN_RISK_CONTROLLER' if supported else 'INCONCLUSIVE_EPISODE_SUPPORT')
    if not all(row['hidden_value_and_missingness_prefix_invariance']
               and row['future_value_action_prefix_invariance'] for row in checks.values()):
        decision = 'INVALID_CAUSAL_CHECKS_NOT_SCIENTIFIC_NEGATIVE'
    elif not all(row['observation_conditioned_action_difference'] for row in checks.values()):
        decision = 'REJECT_NONRESPONSIVE_CONTROLLER'
    if not require_annual:
        decision = 'SOURCE_FREE_SHAPE_CHECK_ONLY'
    return json_value({'id': config['id'], 'fits': fits, 'fields': fields, 'rows': rows,
                        'comparisons': comparisons, 'mechanism_checks': checks, 'pass': passed,
                        'decision': decision, 'annual_inputs': require_annual,
                        'held_values_opened': False,
                        'claim_boundary': 'Centralized_consumed_development_only_no_role_radio_or_deployment_claim'})
