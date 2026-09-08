import json

import numpy as np
import pytest

from autorole.data.indoor_spatial_bounded_refresh import refresh_trace, run_refresh
from autorole.data.indoor_spatial_grouped_causal_bridge import run_bridge


def test_two_anchors_and_one_refresh_keep_budget_prefix_and_bounded_age() -> None:
    covariance = [np.eye(13), np.eye(13)]
    trace, anchors = refresh_trace(40, covariance, anchor_count=2)
    longer, again = refresh_trace(60, covariance, anchor_count=2)
    assert anchors == again == (0, 1)
    np.testing.assert_array_equal(trace.actions, longer.actions[:40])
    assert np.all(trace.actions[1:].sum(axis=1) == 3)
    assert trace.actions[:, list(anchors)].all()
    for start in range(1, 29):
        assert trace.actions[start:start + 11].any(axis=0).all()
    age = np.zeros(13, dtype=int)
    for selected in trace.actions[1:]:
        age += 1
        age[selected] = 0
        assert age.max() <= 10


def test_refresh_requires_one_unanchored_reporting_slot() -> None:
    with pytest.raises(ValueError):
        refresh_trace(30, [np.eye(3)] * 2, anchor_count=2)


def test_refresh_exactly_reproduces_parent_and_never_selects_on_replication() -> None:
    rng = np.random.default_rng(45)
    names = ['temperature_c', 'humidity_percent']
    raw = {name: np.cumsum(rng.normal(size=(400, 5)), axis=0) for name in names}
    rep = {name: rng.normal(size=(70, 5)) for name in names}
    empirical = {'channels': {name: {
        'train_mean': raw[name][:200].mean(axis=0).tolist(),
        'train_scale': raw[name][:200].std(axis=0).tolist(),
        'models': {'empirical': {'fit': {'covariance': (np.eye(5) + 0.4).tolist()}}},
    } for name in names}}
    config = {'channels': names, 'rows_per_bin': 1, 'reports_per_step': 3,
              'temporal_shrinkage': 0.15, 'day_block_steps': 20, 'block_days': [1, 3],
              'bootstrap_samples': 30, 'bootstrap_seed': 5,
              'bytes_per_channel': 4, 'packet_overhead_bytes': 9, 'refresh_anchor_count': 2}
    outputs = []
    for replication in (rep, {n: x * 2 + 3 for n, x in rep.items()}):
        retained = {'result': run_bridge(raw, replication, empirical, config)}
        outputs.append(run_refresh(raw, replication, empirical, retained, config))
    assert outputs[0]['selected_on_sample00'] == outputs[1]['selected_on_sample00']
    assert outputs[0]['parent_reproduced_exactly']
    for phase, rows in outputs[0]['phases'].items():
        assert rows['work'] == rows['reference_work'] | {
            'selection_change_rate': rows['work']['selection_change_rate'],
            'unreported_age_mean': rows['work']['unreported_age_mean'],
            'unreported_age_p95': rows['work']['unreported_age_p95'],
        }
        assert rows['common_unreported']['cells'] > 0
        for row in rows['comparison_by_channel'].values():
            assert set(row) == {'1', '3'}
    json.dumps(outputs[0], allow_nan=False)


def test_refresh_rejects_parent_numeric_drift() -> None:
    # Parent equality is checked before new schedule evaluation, not silently tolerated.
    from unittest.mock import patch
    with patch('autorole.data.indoor_spatial_bounded_refresh.run_bridge', return_value={'changed': True}):
        with pytest.raises(ValueError, match='parent'):
            run_refresh({}, {}, {}, {'result': {'changed': False}}, {})


def test_refresh_dry_run_never_reads_campaigns_or_changes_output(monkeypatch, capsys) -> None:
    import importlib.util
    from pathlib import Path
    import sys
    from autorole.data import indoor_spatial_patterns_loader
    root = Path(__file__).resolve().parents[1]
    script = root / 'scripts/data/run_indoor_spatial_grouped_causal_bridge.py'
    spec = importlib.util.spec_from_file_location('refresh_cli', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        pytest.fail('dry run opened source')
    monkeypatch.setattr(indoor_spatial_patterns_loader, 'load_development_campaign', forbidden)
    monkeypatch.setattr(sys, 'argv', [str(script), '--refresh'])
    output = root / 'outputs/p1r_indoor/indoor_spatial_bounded_refresh_v1.json'
    before = output.read_bytes() if output.exists() else None
    assert module.main() == 0
    assert (output.read_bytes() if output.exists() else None) == before
    assert '"opens_source": false' in capsys.readouterr().out
