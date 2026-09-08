import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from autorole.data.indoor_spatial_grouped_causal_bridge import (
    grouped_schedules, instantaneous_prediction, run_bridge, vector_work,
)
from autorole.data import indoor_spatial_patterns_reporting as reporting


def test_schedules_count_physical_nodes_and_preserve_prefix() -> None:
    covariance = [np.eye(5), np.eye(5) * 2]
    first, selected = grouped_schedules(12, covariance, count=3)
    longer, selected_again = grouped_schedules(18, covariance, count=3)
    assert selected == selected_again == (0, 1, 2)
    for name, trace in first.items():
        assert trace.actions.shape == (12, 5)
        assert np.all(trace.actions[1:].sum(axis=1) == 3)
        np.testing.assert_array_equal(trace.actions, longer[name].actions[:12])
        work = vector_work(trace.actions, channels=2, bytes_per_channel=4, overhead=9)
        assert work['steady_reports'] == 33
        assert work['steady_payload_bytes'] == 33 * 8
        assert work['steady_frame_bytes'] == 33 * 17
        assert work['bootstrap_reports'] == 5


def test_instantaneous_prediction_never_uses_hidden_cells() -> None:
    rng = np.random.default_rng(9)
    x = rng.normal(size=(15, 5))
    covariance = np.eye(5) + 0.3
    traces, _ = grouped_schedules(len(x), [covariance] * 2, count=3)
    mask = traces['rotating'].actions
    y = x.copy()
    y[~mask] += 100
    a = instantaneous_prediction(x, covariance, mask)
    b = instantaneous_prediction(y, covariance, mask)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a[mask], x[mask])


def test_existing_temporal_decoder_ignores_current_unreported_values(monkeypatch) -> None:
    rng = np.random.default_rng(3)
    train = rng.normal(size=(200, 5))
    model = reporting.fit_field_model(train)
    x = rng.normal(size=(18, 5))
    traces, _ = grouped_schedules(len(x), [np.eye(5)] * 2, count=3)
    trace = traces['rotating']
    y = x.copy()
    y[~trace.actions] += 50
    original = reporting._kalman_update
    snapshots = []
    def capture(*args):
        result = original(*args)
        snapshots.append(result[0].copy())
        return result
    monkeypatch.setattr(reporting, '_kalman_update', capture)
    for decoder in ('diagonal_received', 'full_received'):
        snapshots.clear()
        first = reporting.decode_action_trace(x, model, trace, decoder, block_steps=6)
        before = np.asarray(snapshots).copy()
        snapshots.clear()
        second = reporting.decode_action_trace(y, model, trace, decoder, block_steps=6)
        np.testing.assert_allclose(before, snapshots, atol=1e-12)
        assert first.summary['reported_sse'] == second.summary['reported_sse'] == 0
        assert second.summary['full_mse'] != first.summary['full_mse']


def test_bridge_uses_same_trace_and_keeps_fitting_outside_replication() -> None:
    rng = np.random.default_rng(14)
    names = ['temperature_c', 'humidity_percent']
    native = {name: np.cumsum(rng.normal(size=(400, 5)), axis=0) for name in names}
    rep = {name: rng.normal(size=(85, 5)) for name in names}
    parent = {'channels': {name: {
        'train_mean': native[name][:200].mean(axis=0).tolist(),
        'train_scale': native[name][:200].std(axis=0).tolist(),
        'models': {'empirical': {'fit': {'covariance': np.eye(5).tolist()}}},
    } for name in names}}
    config = {'channels': names, 'rows_per_bin': 1, 'reports_per_step': 3,
              'temporal_shrinkage': 0.15, 'day_block_steps': 20, 'block_days': [1, 3],
              'bootstrap_samples': 30, 'bootstrap_seed': 5,
              'bytes_per_channel': 4, 'packet_overhead_bytes': 9}
    first = run_bridge(native, rep, parent, config)
    second = run_bridge(native, {n: v + 8 for n, v in rep.items()}, parent, config)
    assert first['fits'] == second['fits']
    assert first['static_nodes_zero_based'] == second['static_nodes_zero_based']
    for phase in first['phases'].values():
        for arm in phase.values():
            for rows in arm['channels'].values():
                assert len({r['observed_cells'] for r in rows.values()}) == 1
                assert len({r['unreported_cells'] for r in rows.values()}) == 1
                assert all(r['reported_normalized_mse'] == 0 for r in rows.values())
            assert arm['work']['channels_per_packet'] == 2
    assert first['held_opened'] is False
    json.dumps(first, allow_nan=False)


def test_execution_config_contains_only_json_serializable_values() -> None:
    import yaml
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / 'configs/tasks/indoor_spatial_grouped_causal_bridge.yaml').read_text())
    json.dumps(config, allow_nan=False)


def test_invalid_schedule_budget_is_rejected() -> None:
    with pytest.raises(ValueError):
        grouped_schedules(10, [np.eye(3)] * 2, count=3)


@pytest.mark.parametrize('mode', [[], ['--refresh'], ['--attribution'], ['--innovation'], ['--coverage'], ['--dynamics'], ['--random-walk'], ['--model-weights'], ['--local-access'], ['--local-guard'], ['--counterfactual'], ['--cross-update'], ['--ensemble-schedule'], ['--predictive-risk'], ['--shared-residual'], ['--residual-audit'], ['--centered-residual'], ['--exact-linear'], ['--train-mask-control'], ['--affine-support'], ['--channel-control'], ['--residual-regimes'], ['--residual-calibration'], ['--calibrated-information'], ['--geometry-free'], ['--portable-bank'], ['--portable-components'], ['--covariance-factorial']])
def test_dry_run_is_source_free_and_does_not_overwrite_output(monkeypatch, capsys, mode) -> None:
    from autorole.data import indoor_spatial_patterns_loader
    root = Path(__file__).resolve().parents[1]
    script = root / 'scripts/data/run_indoor_spatial_grouped_causal_bridge.py'
    spec = importlib.util.spec_from_file_location('grouped_bridge_cli', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbidden(*args, **kwargs):
        pytest.fail('dry run opened source')
    monkeypatch.setattr(indoor_spatial_patterns_loader, 'load_development_campaign', forbidden)
    monkeypatch.setattr(sys, 'argv', [str(script)] + mode)
    output = root / 'outputs/p1r_indoor/indoor_spatial_grouped_causal_bridge_v1.json'
    before = hashlib.sha256(output.read_bytes()).hexdigest() if output.exists() else None
    assert module.main() == 0
    assert (hashlib.sha256(output.read_bytes()).hexdigest() if output.exists() else None) == before
    assert '"opens_source": false' in capsys.readouterr().out
