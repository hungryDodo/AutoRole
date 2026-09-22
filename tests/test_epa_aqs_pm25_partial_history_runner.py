"""Runner scope/negative paths only; resource enforcement reuses the tested guard."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from autorole.data import epa_aqs_pm25_partial_history_evaluator as evaluator

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/data/run_epa_aqs_pm25_partial_history.py'
spec = importlib.util.spec_from_file_location('partial_history_runner', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_dryrun_never_opens_nonexistent_sources_or_writes(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), '--data-root', str(tmp_path / 'absent')],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    info = json.loads(result.stdout)
    assert info['rows'] == 24 and info['comparisons'] == 16
    assert not info['opens_source'] and not info['writes_output']
    assert info['limits'] == {'benchmark': [120, 1073741824], 'actual': [360, 1073741824], 'support': [60, 1073741824]}
    assert not list(tmp_path.iterdir())


def test_dirty_worktree_refused_before_worker(monkeypatch):
    monkeypatch.setattr(runner.guard, '_state', lambda: {'tracked_diff': 'changed'})
    monkeypatch.setattr(runner, '_bounded_worker', lambda *a: pytest.fail('worker started'))
    with pytest.raises(RuntimeError, match='tracked'):
        runner.main(['--benchmark'])


def test_existing_output_refused_before_worker(monkeypatch):
    monkeypatch.setattr(runner.guard, '_state', lambda: {'tracked_diff': ''})
    def refuse(config):
        raise FileExistsError('existing artifact')
    monkeypatch.setattr(runner.guard, '_output_path', refuse)
    monkeypatch.setattr(runner, '_bounded_worker', lambda *a: pytest.fail('worker started'))
    with pytest.raises(FileExistsError):
        runner.main(['--actual'])


def test_bad_gate_cannot_start_actual_and_preserves_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.guard, '_state', lambda: {'tracked_diff': '', 'commit': 'test', 'status': ''})
    monkeypatch.setattr(runner.guard, '_machine_ready', lambda: 8 * 1024 ** 3)
    monkeypatch.setattr(runner.guard, '_output_path', lambda config: tmp_path / Path(config['output_json']).name)
    modes = []
    def bad_gate(mode, data_root):
        modes.append(mode)
        return {'source_free': True}, {}
    monkeypatch.setattr(runner, '_bounded_worker', bad_gate)
    with pytest.raises(RuntimeError, match='gate failed'):
        runner.main(['--actual'])
    assert modes == ['benchmark']
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and '.failed.' in files[0].name
    failure = json.loads(files[0].read_text())
    assert not failure['native_worker_started']
    assert failure['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'


def test_changed_design_and_held_boundary_are_rejected(tmp_path, monkeypatch):
    config = yaml.safe_load(evaluator.CONFIG.read_text())
    config['source']['allowed_years'].append(2024)
    path = tmp_path / 'changed.yaml'
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(evaluator, 'CONFIG', path)
    with pytest.raises(ValueError, match='frozen'):
        runner._config()
    with pytest.raises(ValueError, match='held'):
        evaluator.load_config()


def test_held_root_rejection_precedes_native_value_loading(monkeypatch):
    from autorole.data import epa_aqs_pm25_development as development
    def reject(root):
        raise ValueError('held data present')
    monkeypatch.setattr(development, 'assert_held_unopened', reject)
    monkeypatch.setattr(development, 'load_development_fields', lambda *a, **k: pytest.fail('native source opened'))
    with pytest.raises(ValueError, match='held'):
        runner._actual('unused')


def test_gate_demands_full_annual_scope_and_all_causal_checks():
    good = {'source_free': True, 'nodes': 11, 'synthetic_fit_hours': 8760,
            'synthetic_evaluation_hours': 8760, 'policy_rows': 6, 'comparisons': 4,
            'oracle_rows': 96, 'experiment_executed': False, 'mechanism_checks': {
                'hidden_value_and_missingness_prefix_invariance': True,
                'future_value_action_prefix_invariance': True,
                'observation_conditioned_action_difference': True}}
    assert runner._gate_valid(good)
    assert not runner._gate_valid({**good, 'synthetic_evaluation_hours': 192})
    assert not runner._gate_valid({**good, 'mechanism_checks': {}})


def test_runner_and_config_resource_bounds_match():
    config = runner._config()['resources']
    assert runner.LIMITS['benchmark'] == (config['annual_sourcefree_gate_seconds'], config['annual_sourcefree_gate_address_space_bytes'])
    assert runner.LIMITS['actual'] == (config['actual_matrix_seconds'], config['actual_matrix_address_space_bytes'])


def test_support_audit_reads_only_fit_availability_not_values(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    import numpy as np
    from autorole.data import epa_aqs_pm25_development as development
    traces = {}
    for deployment, year, offset in [('philadelphia', 2021, 5), ('chicago', 2022, 6), ('minneapolis', 2022, 6)]:
        observed = np.ones((8760, 2), dtype=bool)
        observed[:5832, 1] = False  # Second sensor appears on September 1.
        start = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=offset)
        traces[deployment, year] = SimpleNamespace(year=year, node_ids=('early', 'late'),
            timestamps_gmt=tuple(start + timedelta(hours=h) for h in range(8760)),
            observed=observed, audit={'archive_sha256': '0' * 64})
    def load(boundary, *, root, years):
        assert years == (2021, 2022)
        return traces
    monkeypatch.setattr(development, 'load_development_fields', load)
    result = runner._training_support('unused')
    assert not result['models_fitted'] and not result['evaluation_metrics_computed']
    for field in result['fields'].values():
        assert field['nodes'][1]['Jan_Aug_observed'] == 0
        cuts = field['availability_only_calendar_cuts']
        assert not cuts[0]['fit_support_pass'] and cuts[1]['fit_support_pass']
        assert cuts[1]['minimum_node_observed'] == 720
