"""Boundary tests for the frozen action-value controller."""
import importlib.util
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/data/run_epa_aqs_pm25_action_value.py'
spec = importlib.util.spec_from_file_location('action_value_runner', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_sourcefree_gate_trace_is_valid_bounded_and_immutable():
    trace = runner._synthetic_trace()
    assert trace.audit['source_free'] is True
    assert trace.values.shape == (5832, 11)
    assert trace.observed.shape == trace.qualifiers.shape == trace.values.shape
    assert not trace.values.flags.writeable
    assert not trace.observed.flags.writeable
    assert not trace.qualifiers.flags.writeable


def test_sourcefree_gate_rejects_nan_on_the_full_json_wire(monkeypatch):
    import autorole.data.epa_aqs_pm25_action_value as core
    arm = {'scores': [[1.]] * 48, 'means': [[[1.]]] * 48, 'attempted': [[]] * 48,
           'acquired': [[[float('nan')]]] * 48, 'future_attempt_counts': [96] * 48}
    payload = {'decision_hours': list(range(48)), 'arms': {
        'public_periodic': dict(arm), 'variance': dict(arm), 'threshold_brier': dict(arm)}}
    monkeypatch.setattr(runner, '_synthetic_trace', lambda: object())
    monkeypatch.setattr(core, 'sample_action_values', lambda *_args, **_kwargs: payload)
    with pytest.raises(ValueError, match='Out of range'):
        runner._gate()
    payload['arms']['variance']['scores'] = [[None]] * 48
    payload['arms']['public_periodic']['acquired'] = [[[1.]]] * 48
    payload['arms']['variance']['acquired'] = [[[1.]]] * 48
    payload['arms']['threshold_brier']['acquired'] = [[[1.]]] * 48
    with pytest.raises(ValueError, match='source-free'):
        runner._gate()


def test_default_is_dry_and_does_not_open_parent_or_source(monkeypatch, capsys):
    monkeypatch.setattr(runner, '_parent', lambda *_: pytest.fail('parent opened'))
    monkeypatch.setattr(runner.frontier, 'stage_work', lambda *_: pytest.fail('source opened'))
    assert runner.main([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['opens_source'] is False and result['opens_parent_results'] is False
    assert result['writes_output'] is False


def test_changed_config_is_rejected_before_parent(monkeypatch, tmp_path):
    changed = tmp_path / 'changed.yaml'
    changed.write_bytes(runner.CONFIG.read_bytes() + b'\n')
    monkeypatch.setattr(runner, 'CONFIG', changed)
    monkeypatch.setattr(runner, '_parent', lambda *_: pytest.fail('parent opened'))
    with pytest.raises(ValueError, match='design changed'):
        runner.main([])


def test_source_year_and_fit_budget_are_rejected_before_loading(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.frontier, 'stage_work', lambda *_: pytest.fail('extractor reached'))
    with pytest.raises(ValueError, match='held or unknown'):
        runner._stage('extract', '2024', tmp_path, '/absent')
    monkeypatch.setattr(runner, '_parent', lambda *_: {'fits': {'philadelphia_2021': {}}})
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: pytest.fail('trace opened'))
    with pytest.raises(ValueError, match='matrix'):
        runner._stage('evaluate', 'philadelphia_2021:1', tmp_path, '/absent')


def test_prefix_cut_hides_poisoned_suffix_from_core(monkeypatch, tmp_path):
    from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
    from autorole.data.epa_aqs_pm25_paid_history import _readonly
    node_ids = ('a', 'b')
    values = np.r_[np.ones((5832, 2)), np.full((2928, 2), 99999.)]
    trace = EPAAQSFieldTrace('philadelphia', 2021,
        tuple(datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(8760)),
        node_ids, _readonly(np.array([[1., 2.], [3., 4.]])), _readonly(values),
        _readonly(np.ones((8760, 2), bool)), _readonly(np.full((8760, 2), '', dtype='<U1')), {})
    plan = {'model': {'mean': [1., 1.], 'spatial_covariance': [[1., 0.], [0., 1.]], 'rho': .5},
        'node_ids': list(node_ids), 'coordinates_lat_lon': [[1., 2.], [3., 4.]], 'offset': 0,
        'fit_id': 'philadelphia_2021', 'training_hours': 5832, 'calibration_hours': 2928,
        'calibration_start_month': 9, 'control_calibrations': {'2': {
            'static_fit': {'full_weight': .5}, 'arms': {'static_mixture': {'threshold': 15.}}}}}
    (tmp_path / 'compact.json').write_text(json.dumps({
        'philadelphia_2021': {'2': runner._compact_fit(plan, 2)}}))
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: trace)
    monkeypatch.setattr(runner, 'calibration_slice', lambda got, got_plan: got)
    import autorole.data.epa_aqs_pm25_action_value as core
    seen = {}
    def sample(got, *_args, **_kwargs):
        seen['maximum'] = float(got.values.max())
        return {'ok': True}
    monkeypatch.setattr(core, 'sample_action_values', sample)
    assert runner._stage('evaluate', 'philadelphia_2021:2', tmp_path, '/absent') == {'ok': True}
    assert seen['maximum'] == 1.


def test_dirty_numerical_paths_refuse_before_output_or_resource_gate(monkeypatch):
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: True)
    monkeypatch.setattr(runner.guard, '_output_path', lambda *_: pytest.fail('output checked'))
    monkeypatch.setattr(runner, '_desktop_ready', lambda: pytest.fail('resource gate reached'))
    with pytest.raises(RuntimeError, match='commit numerical'):
        runner.main(['--actual'])


def test_existing_output_refused_before_worker(monkeypatch):
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(runner.guard, '_state', lambda: {'commit': 'x'})
    monkeypatch.setattr(runner.guard, '_output_path', lambda *_: (_ for _ in ()).throw(FileExistsError()))
    monkeypatch.setattr(runner, '_run_stage', lambda *_: pytest.fail('worker started'))
    with pytest.raises(FileExistsError):
        runner.main(['--actual'])


def test_failed_gate_preserves_failure_before_extract(monkeypatch, tmp_path):
    written, stages = [], []
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(runner.guard, '_state', lambda: {'commit': 'x'})
    monkeypatch.setattr(runner.guard, '_output_path', lambda config: tmp_path / Path(config['output_json']).name)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda _path, body: written.append(body))
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner, '_run_stage', lambda stage, key, *_: stages.append((stage, key)) or {})
    with pytest.raises(ValueError, match='source-free'):
        runner.main(['--actual'])
    assert stages == [('gate', '')]
    assert written[0]['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'
    assert written[0]['partial_cells'] == {}


def test_parent_mismatch_stops_before_extract(monkeypatch, tmp_path):
    stages = []
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(runner.guard, '_state', lambda: {'commit': 'x'})
    monkeypatch.setattr(runner.guard, '_output_path', lambda config: tmp_path / Path(config['output_json']).name)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda *_: None)
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner, '_parent', lambda *_: (_ for _ in ()).throw(ValueError('parent changed')))
    monkeypatch.setattr(runner, '_run_stage', lambda stage, key, *_: stages.append((stage, key)) or {
        'source_free': True, 'hours': 5832, 'nodes': 11, 'budget': 4, 'decisions': 48,
        'arms': 3, 'attempts_per_branch': 96, 'attempts_per_arm': 4608,
        'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'})
    with pytest.raises(ValueError, match='parent changed'):
        runner.main(['--actual'])
    assert stages == [('gate', '')]
