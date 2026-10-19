"""Source-free wiring tests for the bounded estimator-control runner."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).parents[1] / 'scripts/data/run_epa_aqs_pm25_estimator_control.py'
SPEC = importlib.util.spec_from_file_location('estimator_control_runner', SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_dry_run_never_opens_parent_or_source(monkeypatch, capsys):
    monkeypatch.setattr(runner, '_parent', lambda *_: pytest.fail('parent opened'))
    assert runner.main([]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['opens_source'] is False
    assert payload['opens_parent_results'] is False
    assert payload['writes_output'] is False


def test_peer_dry_run_never_opens_parent_or_source(monkeypatch, capsys):
    monkeypatch.setattr(runner, '_parent', lambda *_: pytest.fail('parent opened'))
    assert runner.main(['--peer-covariance']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['peer_covariance'] is True
    assert payload['opens_source'] is False
    assert payload['opens_parent_results'] is False


def test_prequential_dry_run_and_exclusive_control_modes(monkeypatch, capsys):
    monkeypatch.setattr(runner, '_parent', lambda *_: pytest.fail('parent opened'))
    assert runner.main(['--prequential']) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['prequential'] is True
    assert payload['opens_source'] is payload['writes_output'] is False
    with pytest.raises(SystemExit):
        runner.main(['--prequential', '--peer-covariance'])


def test_prequential_stage_forwards_flag_and_checks_boundary(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    def fake_run(command, *_):
        commands.append(command)
        Path(command[command.index('--worker-result') + 1]).write_text(
            json.dumps({'worker_peak_rss_bytes': 1, 'ok': True}))
        return .1, 1
    monkeypatch.setattr(runner.guard, '_run', fake_run)
    assert runner._run_stage('benchmark', '2', tmp_path, '/no-native',
                             time.monotonic(), [], False, True)['ok']
    assert '--prequential' in commands[0] and '--peer-covariance' not in commands[0]
    monkeypatch.setattr(runner, '_parent', lambda *_: {'fits': {'philadelphia_2021': {}}})
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: pytest.fail('source opened'))
    monkeypatch.setattr(runner.frontier, 'stage_work', lambda *_: pytest.fail('source opened'))
    with pytest.raises(ValueError, match='matrix'):
        runner._stage('calibrate', 'philadelphia_2021:3', tmp_path, '/no-native', False, True)
    with pytest.raises(ValueError, match='held or unknown'):
        runner._stage('extract', '2024', tmp_path, '/no-native', False, True)


def test_prequential_calibration_receives_full_fit_trace_and_endpoint_references(monkeypatch, tmp_path):
    trace, frozen = object(), {'fit_id': 'philadelphia_2021'}
    endpoint = {'2': {'arms': {'full_covariance': {'threshold': 1.}}}}
    monkeypatch.setattr(runner, '_parent', lambda *_: {'fits': {'philadelphia_2021': {
        'frozen_parent': frozen, 'control_calibrations': endpoint}}})
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: trace)
    def calibrate(got_trace, plan, budget):
        assert got_trace is trace and plan['frozen_parent'] is frozen
        assert plan['endpoint_calibration_reference'] is endpoint
        return {'budget': budget, 'full_fit_trace': True}
    monkeypatch.setattr(runner, '_active_control', lambda peer, prequential:
        SimpleNamespace(calibrate_control=calibrate) if prequential and not peer else None)
    assert runner._stage('calibrate', 'philadelphia_2021:2', tmp_path, '/no-native', False, True) == {
        'budget': 2, 'full_fit_trace': True}


def test_prequential_changed_design_fails_before_opening_parent(monkeypatch, tmp_path):
    changed = tmp_path / 'changed.yaml'
    changed.write_bytes(runner.PREQUENTIAL_CONFIG.read_bytes() + b'\n')
    monkeypatch.setattr(runner, 'PREQUENTIAL_CONFIG', changed)
    monkeypatch.setattr(runner, '_parent', lambda *_: pytest.fail('parent opened'))
    with pytest.raises(ValueError, match='design changed'):
        runner.main(['--prequential'])


def test_prequential_failed_gate_keeps_failure_without_native_access(monkeypatch, tmp_path):
    written, stages = [], []
    monkeypatch.setattr(runner, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(runner.guard, '_state', lambda: {'commit': 'abc'})
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_output_path', lambda config: tmp_path / Path(config['output_json']).name)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda path, payload: written.append(payload))
    def stage(name, key, *_):
        stages.append(name)
        return {'decision': 'bad'}
    monkeypatch.setattr(runner, '_run_stage', stage)
    with pytest.raises(ValueError, match='source-free gates'):
        runner.main(['--actual', '--prequential'])
    assert stages == ['benchmark']
    assert written[0]['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'
    assert written[0]['partial_fields'] == {}


def test_peer_worker_flag_is_forwarded_to_every_stage(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    def fake_run(command, *_):
        commands.append(command)
        result = Path(command[command.index('--worker-result') + 1])
        result.write_text(json.dumps({'worker_peak_rss_bytes': 1, 'ok': True}))
        return .1, 1
    monkeypatch.setattr(runner.guard, '_run', fake_run)
    for stage, key in (('benchmark', '2'), ('extract', '2021'),
                       ('calibrate', 'philadelphia_2021:2'), ('evaluate', 'field:2')):
        assert runner._run_stage(stage, key, tmp_path, '/no-native', time.monotonic(), [], True) == {
            'ok': True}
    assert all('--peer-covariance' in command for command in commands)


def test_numerical_dirty_refuses_before_desktop_or_output(monkeypatch):
    monkeypatch.setattr(runner, '_numerical_dirty', lambda: True)
    monkeypatch.setattr(runner, '_desktop_ready', lambda: pytest.fail('desktop gate reached'))
    monkeypatch.setattr(runner.guard, '_output_path', lambda *_: pytest.fail('output checked'))
    with pytest.raises(RuntimeError, match='commit numerical'):
        runner.main(['--actual'])


def test_bad_budget_rejected_before_trace_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, '_parent', lambda *_: {'fits': {'philadelphia_2021': {}}})
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: pytest.fail('trace opened'))
    with pytest.raises(ValueError, match='matrix'):
        runner._stage('calibrate', 'philadelphia_2021:1', tmp_path, '/no-native')


def test_peer_bad_budget_rejected_before_trace_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, '_parent', lambda *_: {'fits': {'philadelphia_2021': {}}})
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: pytest.fail('trace opened'))
    with pytest.raises(ValueError, match='matrix'):
        runner._stage('calibrate', 'philadelphia_2021:1', tmp_path, '/no-native', True)


def test_held_year_rejected_before_parent_extractor(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, '_parent', lambda *_: {})
    monkeypatch.setattr(runner.frontier, 'stage_work', lambda *a: pytest.fail('extractor reached'))
    with pytest.raises(ValueError, match='held or unknown'):
        runner._stage('extract', '2024', tmp_path, '/no-native')


def test_peer_held_year_rejected_before_parent_extractor(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, '_parent', lambda *_: {})
    monkeypatch.setattr(runner.frontier, 'stage_work', lambda *a: pytest.fail('extractor reached'))
    with pytest.raises(ValueError, match='held or unknown'):
        runner._stage('extract', '2024', tmp_path, '/no-native', True)


def test_extract_reuses_original_parent_provenance_not_the_frontier_schema(monkeypatch, tmp_path):
    from dataclasses import replace
    from test_epa_aqs_pm25_periodic_frontier import trace
    import autorole.data.epa_aqs_pm25_development as development
    source = replace(trace(year=2021, hours=96), audit={'archive_sha256': 'original-source'})
    monkeypatch.setattr(runner, '_parent', lambda *_: {'no_source_provenance_in_frontier': True})
    def original_parent(design):
        assert design['parent']['artifact'].endswith('partial_history_feasibility_v2.json')
        return {'source_provenance': {'philadelphia_2021': {'archive_sha256': 'original-source'}}}
    monkeypatch.setattr(runner.frontier, 'parent_result', original_parent)
    def sourcefree_loader(boundary, *, root, years):
        assert str(root) == '/no-native' and years == (2021,)
        return {('philadelphia', 2021): source}
    monkeypatch.setattr(development, 'load_development_fields', sourcefree_loader)
    monkeypatch.setattr(runner.frontier, '_desktop_ready', lambda: None)
    result = runner._stage('extract', '2021', tmp_path, '/no-native')
    assert result['trace_ids'] == ['philadelphia_2021']
    restored = runner.frontier.load_trace(tmp_path/'philadelphia_2021.npz')
    assert restored.audit == source.audit and restored.values.shape == source.values.shape


def test_fit_identity_corruption_stops_before_control_calibration(monkeypatch, tmp_path):
    import autorole.data.epa_aqs_pm25_estimator_control as control
    plan = {'fit_id': 'philadelphia_2021'}
    monkeypatch.setattr(runner, '_parent', lambda *_: {'fits': {'philadelphia_2021': plan}})
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: object())
    monkeypatch.setattr(control, 'calibration_slice', lambda *_: (_ for _ in ()).throw(ValueError('frozen calibration identity changed')))
    monkeypatch.setattr(control, 'calibrate_control', lambda *_: pytest.fail('control calibration reached'))
    with pytest.raises(ValueError, match='identity'):
        runner._stage('calibrate', 'philadelphia_2021:2', tmp_path, '/no-native')


def test_calibration_stage_wires_frozen_slice_and_budget(monkeypatch, tmp_path):
    import autorole.data.epa_aqs_pm25_estimator_control as control
    trace, sliced = object(), object()
    plan = {'fit_id': 'philadelphia_2021'}
    monkeypatch.setattr(runner, '_parent', lambda *_: {'fits': {'philadelphia_2021': plan}})
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: trace)
    monkeypatch.setattr(control, 'calibration_slice', lambda got_trace, got_plan: sliced)
    monkeypatch.setattr(control, 'calibrate_control', lambda got_trace, got_plan, budget:
                        {'trace_is_slice': got_trace is sliced, 'plan_is_frozen': got_plan is plan, 'budget': budget})
    assert runner._stage('calibrate', 'philadelphia_2021:4', tmp_path, '/no-native') == {
        'trace_is_slice': True, 'plan_is_frozen': True, 'budget': 4}


def test_peer_calibration_stage_uses_frozen_parent_and_peer_module(monkeypatch, tmp_path):
    trace, sliced = object(), object()
    frozen = {'fit_id': 'philadelphia_2021'}
    control_calibrations = {'2': {'arms': {'gaussian_mean': {'threshold': 1.}}}}
    peer = SimpleNamespace(
        calibration_slice=lambda got_trace, got_plan: (sliced if got_trace is trace
                                                        and got_plan['frozen_parent'] is frozen
                                                        and got_plan['fit_id'] == frozen['fit_id'] else None),
        calibrate_control=lambda got_trace, got_plan, budget: {
            'trace_is_slice': got_trace is sliced,
            'mean_reference': got_plan['mean_calibration_reference'], 'budget': budget})
    monkeypatch.setattr(runner, '_parent', lambda *_: {
        'fits': {'philadelphia_2021': {'frozen_parent': frozen,
                                       'control_calibrations': control_calibrations}}})
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: trace)
    monkeypatch.setattr(runner, '_control', lambda peer_covariance: peer if peer_covariance else pytest.fail('E0 module used'))
    assert runner._stage('calibrate', 'philadelphia_2021:4', tmp_path, '/no-native', True) == {
        'trace_is_slice': True, 'mean_reference': {'2': {'threshold': 1.}}, 'budget': 4}


def test_trace_identity_corruption_stops_before_control_evaluation(monkeypatch, tmp_path):
    import autorole.data.epa_aqs_pm25_estimator_control as control
    import autorole.data.epa_aqs_pm25_partial_history_evaluator as evaluator
    spec = {'id': 'field', 'fit_deployment': 'philadelphia', 'fit_year': 2021,
            'evaluation_deployment': 'chicago', 'evaluation_year': 2023}
    plan = {'node_ids': ('expected',), 'coordinates_lat_lon': [[0, 0]]}
    parent = {'fits': {'philadelphia_2021': plan}, 'fields': {'field': {'rows': []}}}
    monkeypatch.setattr(runner, '_parent', lambda *_: parent)
    monkeypatch.setattr(evaluator, 'field_specs', lambda: (spec,))
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: SimpleNamespace(
        values=range(8760), deployment='chicago', year=2023,
        node_ids=('corrupt',), coordinates_lat_lon=[]))
    monkeypatch.setattr(control, 'evaluate_control', lambda *_: pytest.fail('control evaluation reached'))
    with pytest.raises(ValueError, match='identity'):
        runner._stage('evaluate', 'field:2', tmp_path, '/no-native')


def test_failed_gate_preserves_failure_and_never_extracts(monkeypatch, tmp_path):
    written, stages = [], []
    state = {'commit': 'abc', 'tracked_diff': '', 'status': ' M Makefile'}
    monkeypatch.setattr(runner, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(runner.guard, '_state', lambda: state)
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_output_path', lambda config: tmp_path / Path(config['output_json']).name)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda path, payload: written.append((path, payload)))
    def run(stage, key, *_):
        stages.append((stage, key))
        return {'decision': 'bad', 'hours': 8760, 'nodes': 11, 'arms': 4,
                'attempts': int(key) * 8760, 'budget': int(key)}
    monkeypatch.setattr(runner, '_run_stage', run)
    with pytest.raises(ValueError, match='source-free gates'):
        runner.main(['--actual'])
    assert stages == [('benchmark', '2')]
    assert len(written) == 1
    assert written[0][1]['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'
    assert written[0][1]['partial_fields'] == {}


def test_peer_failed_gate_preserves_failure_and_never_extracts(monkeypatch, tmp_path):
    written, stages = [], []
    state = {'commit': 'abc', 'tracked_diff': '', 'status': ' M Makefile'}
    monkeypatch.setattr(runner, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(runner.guard, '_state', lambda: state)
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_output_path', lambda config: tmp_path / Path(config['output_json']).name)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda path, payload: written.append((path, payload)))
    def run(stage, key, *_args, **_kwargs):
        stages.append((stage, key))
        return {'decision': 'bad', 'hours': 8760, 'nodes': 11, 'arms': 2,
                'attempts': int(key) * 8760, 'budget': int(key)}
    monkeypatch.setattr(runner, '_run_stage', run)
    with pytest.raises(ValueError, match='source-free gates'):
        runner.main(['--actual', '--peer-covariance'])
    assert stages == [('benchmark', '2')]
    assert len(written) == 1
    assert written[0][1]['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'


def test_peer_assembly_normalizes_e0_mean_calibrations(monkeypatch, tmp_path):
    captured = {}
    parent = {'fits': {'philadelphia_2021': {
        'frozen_parent': {'fit_id': 'philadelphia_2021'},
        'control_calibrations': {
            '2': {'arms': {'gaussian_mean': {'threshold': 1.}},},
            '4': {'arms': {'gaussian_mean': {'threshold': 2.}},},
        }}}, 'fields': {}}
    control = SimpleNamespace(assemble_controls=lambda fields, plans: captured.update(
        fields=fields, plans=plans) or {'decision': 'done'})
    monkeypatch.setattr(runner, '_numerical_dirty', lambda: False)
    state = {'commit': 'abc', 'tracked_diff': '', 'status': ''}
    monkeypatch.setattr(runner.guard, '_state', lambda: state)
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_output_path', lambda config: tmp_path / Path(config['output_json']).name)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda *_: None)
    monkeypatch.setattr(runner, '_parent', lambda *_: parent)
    monkeypatch.setattr(runner, '_control', lambda peer: control if peer else pytest.fail('E0 module used'))
    def stage(stage, key, *_args, **_kwargs):
        if stage == 'benchmark':
            return {'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY', 'source_free': True,
                    'budget': int(key), 'hours': 8760, 'calibration_hours': 2928,
                    'nodes': 11, 'arms': 2, 'attempts': int(key) * 8760}
        if stage == 'extract':
            return {'trace_ids': []}
        if stage == 'calibrate':
            budget = int(key.rsplit(':', 1)[1])
            return {'budget': budget, 'arms': {'full_covariance': {'threshold': budget},
                                               'diagonal_covariance': {'threshold': -budget}},
                    'parent_reproduced': True}
        return {'budget': int(key.rsplit(':', 1)[1]), 'rows': [], 'parent_reproduced': True}
    monkeypatch.setattr(runner, '_run_stage', stage)
    import autorole.data.epa_aqs_pm25_partial_history_evaluator as evaluator
    monkeypatch.setattr(evaluator, 'field_specs', lambda: ())
    assert runner.main(['--actual', '--peer-covariance']) == 0
    assert captured['plans'] == {'philadelphia_2021': {
        'frozen_parent': {'fit_id': 'philadelphia_2021'},
        'control_calibrations': {
            '2': {'budget': 2, 'arms': {'full_covariance': {'threshold': 2},
                                         'diagonal_covariance': {'threshold': -2}},
                  'parent_reproduced': True},
            '4': {'budget': 4, 'arms': {'full_covariance': {'threshold': 4},
                                         'diagonal_covariance': {'threshold': -4}},
                  'parent_reproduced': True},
        },
        'mean_calibration_reference': {'2': {'threshold': 1.}, '4': {'threshold': 2.}}}}
