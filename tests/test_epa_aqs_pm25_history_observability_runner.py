"""No native sources are opened by these wiring/failure checks."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1]/'scripts/data/audit_epa_aqs_pm25_history_observability.py'
SPEC = importlib.util.spec_from_file_location('history_observability_runner', SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_dry_run_does_not_open_sources_or_parent(monkeypatch, capsys):
    monkeypatch.setattr(runner, '_parent', lambda *_: pytest.fail('parent opened'))
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: pytest.fail('trace opened'))
    assert runner.main([]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['opens_native'] is result['opens_parent'] is result['writes_output'] is False


def test_held_year_or_field_rejected_before_native_loader(monkeypatch, tmp_path):
    monkeypatch.setattr(runner.frontier, 'stage_work', lambda *_: pytest.fail('extractor opened'))
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: pytest.fail('trace opened'))
    with pytest.raises(ValueError, match='held or unneeded'):
        runner._stage('extract', '2024', tmp_path, '/no-native')
    with pytest.raises(ValueError, match='held or unneeded'):
        runner._stage('extract', '2021', tmp_path, '/no-native')
    with pytest.raises(ValueError, match='unknown certificate'):
        runner._stage('evaluate', 'detroit', tmp_path, '/no-native')


def test_changed_frozen_config_is_rejected_without_source_access(monkeypatch, tmp_path):
    path = tmp_path/'changed.yaml'
    path.write_bytes(runner.CONFIG.read_bytes()+b'\n')
    monkeypatch.setattr(runner, 'CONFIG', path)
    with pytest.raises(ValueError, match='design changed'):
        runner.main([])


def test_dirty_numerical_code_refused_before_resource_or_output(monkeypatch):
    monkeypatch.setattr(runner.runner, '_numerical_dirty', lambda: True)
    monkeypatch.setattr(runner, '_desktop_ready', lambda: pytest.fail('desktop checked'))
    with pytest.raises(RuntimeError, match='commit numerical'):
        runner.main(['--actual'])


def test_source_free_gate_failure_keeps_failure_and_never_extracts(monkeypatch, tmp_path):
    calls, writes = [], []
    monkeypatch.setattr(runner.runner, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(runner.guard, '_state', lambda: {'commit': 'abc'})
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    for key in runner.guard.THREADS:
        monkeypatch.setenv(key, '1')
    monkeypatch.setattr(runner.guard, '_output_path', lambda config: tmp_path/Path(config['output_json']).name)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda path, value: writes.append(value))
    def fake_run(command, *_):
        stage = command[command.index('--worker-stage')+1]
        calls.append(stage)
        assert stage == 'benchmark'
        Path(command[command.index('--worker-result')+1]).write_text(json.dumps(
            {'decision': 'bad', 'worker_peak_rss_bytes': 1}))
        return .1, 1
    monkeypatch.setattr(runner.guard, '_run', fake_run)
    with pytest.raises(ValueError, match='gate failed'):
        runner.main(['--actual'])
    assert calls == ['benchmark'] and len(writes) == 1
    assert writes[0]['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'
    assert writes[0]['partial_fields'] == {}


def test_original_global_task_or_origin_corruption_stops_before_certificate_replay(monkeypatch, tmp_path):
    from test_epa_aqs_pm25_periodic_frontier import trace
    from autorole.data.epa_aqs_pm25_partial_history import rolling_truth
    data = trace(year=2022, hours=8760)
    truth = rolling_truth(data)
    field = 'philadelphia_selection_2022'
    details = {'node_ids': data.node_ids, 'coordinates_lat_lon': data.coordinates_lat_lon,
               'field_event': truth.field_event.copy(), 'field_valid': truth.field_valid.copy()}
    parent = {'fields': {field: details}}
    monkeypatch.setattr(runner, '_parent', lambda *_: parent)
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda *_: data)
    monkeypatch.setattr(runner, '_rows', lambda *_args, **_kw: pytest.fail('certificate replay reached'))
    details['field_event'][50] = not details['field_event'][50]
    with pytest.raises(ValueError, match='global event'):
        runner._stage('evaluate', field, tmp_path, '/no-native')
    details['node_ids'] = ('wrong-origin',)
    with pytest.raises(ValueError, match='fixed-origin identity'):
        runner._stage('evaluate', field, tmp_path, '/no-native')
