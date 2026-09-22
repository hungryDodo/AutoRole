"""The cost frontier changes only acquisition rate, never hidden information or fit."""
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
from autorole.data.epa_aqs_pm25_periodic_frontier import (
    calibrate_budget, calibrate_frontier_plan, evaluate_frontier_field, preservation_comparison,
)


def trace(year=2022, hours=384):
    t = np.arange(hours)
    values = 14 + 6 * np.sin(t[:, None] / 15 + np.arange(6)[None, :] / 8)
    values[20:23, 2] = np.nan
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    return EPAAQSFieldTrace('philadelphia', year, tuple(start + timedelta(hours=int(h)) for h in t),
        tuple(f'n{i}' for i in range(6)), _readonly(np.zeros((6, 2))), _readonly(values),
        _readonly(np.isfinite(values)), _readonly(np.full(values.shape, '', dtype='<U8')), {})


def test_rate_calibration_uses_cold_paid_history_and_charges_missing_attempts():
    model = GaussianWindowModel(np.full(6, 14.), np.eye(6) * 16, .95)
    data = trace()
    calibrations = {str(k): calibrate_budget(data, model, k) for k in (1, 2, 4)}
    assert [calibrations[str(k)]['sensing_attempts'] for k in (1, 2, 4)] == [384, 768, 1536]
    assert all(c['successful_sensing'] < c['sensing_attempts'] for c in calibrations.values())
    assert all(c['false_alarm_hours'] <= c['negative_hours'] // 100 for c in calibrations.values())
    assert len({c['threshold'] for c in calibrations.values()}) > 1
    plan = {'model': asdict(model), 'offset': 0, 'fit_id': 'philadelphia_2021',
            'calibration': calibrations}
    result = evaluate_frontier_field(data, plan, field='synthetic', reference=None)
    assert [row['attempts'] for row in result['rows']] == [384, 768, 1536]
    assert [row['budget'] for row in result['rows']] == [1, 2, 4]
    assert len(result['comparisons']) == 2
    reference = {k: v for k, v in result['rows'][-1].items() if k != 'budget'}
    reference['policy'] = 'public_periodic'
    checked = evaluate_frontier_field(data, plan, field='synthetic', reference=reference)
    assert checked['K4_parent_reproduced']
    reference['field_scores'][50] += .01
    with pytest.raises(ValueError, match='K4 parent'):
        evaluate_frontier_field(data, plan, field='synthetic', reference=reference)


def row(policy, hits, false_rate):
    return {'policy': policy, 'false_alarm_fraction': false_rate,
            'episodes': {'known_onsets': 6, 'detected_within6h': sum(hits), 'monthly': {
                f'2023-{i+1:02d}': {'episodes': 2, 'detected_by': {'6': h}}
                for i, h in enumerate(hits)}}}


def test_preservation_is_not_significant_superiority_or_noninferiority():
    baseline = row('public_periodic_K4', [2, 1, 2], .01)
    candidate = row('public_periodic_K1', [2, 1, 2], .01)
    result = preservation_comparison(candidate, baseline, field='x')
    assert result['observed_primary_preservation']
    assert not result['inherited_strict_superiority_pass']
    assert not result['statistical_noninferiority_claim']
    candidate['false_alarm_fraction'] = .011
    assert not preservation_comparison(candidate, baseline, field='x')['observed_primary_preservation']


def test_episode_denominator_change_is_rejected():
    baseline = row('public_periodic_K4', [2, 1, 2], .01)
    candidate = row('public_periodic_K1', [2, 1, 2], .01)
    candidate['episodes']['known_onsets'] = 5
    with pytest.raises(ValueError, match='denominator'):
        preservation_comparison(candidate, baseline, field='x')


def test_reuses_frozen_model_without_reading_training_values_and_reproduces_calibration():
    full = trace(year=2021, hours=8760)
    model = GaussianWindowModel(np.full(6, 14.), np.eye(6) * 16, .95)
    split = 8016
    suffix = replace(full, timestamps_gmt=full.timestamps_gmt[split:],
        values=_readonly(full.values[split:]), observed=_readonly(full.observed[split:]),
        qualifiers=_readonly(full.qualifiers[split:]))
    calibration = calibrate_budget(suffix, model, 4)
    parent = {'model': asdict(model), 'offset': 0, 'training_hours': split,
        'fit_year': 2021, 'deployment': 'philadelphia', 'node_ids': full.node_ids,
        'coordinates_lat_lon': full.coordinates_lat_lon.tolist(), 'calibration_hours': 744,
        'calibration_start_month': 12, 'thresholds': {'public_periodic': calibration['threshold']},
        'calibration': {'public_periodic': {key: value for key, value in calibration.items() if key != 'threshold'}}}
    plan = calibrate_frontier_plan(full, parent)
    altered = full.values.copy()
    altered[:split] *= 1e6
    replay = calibrate_frontier_plan(replace(full, values=_readonly(altered)), parent)
    assert plan['calibration'] == replay['calibration']
    assert plan['K4_calibration_parent_reproduced']
    parent['thresholds']['public_periodic'] += .01
    with pytest.raises(ValueError, match='K4 parent calibration'):
        calibrate_frontier_plan(full, parent)
