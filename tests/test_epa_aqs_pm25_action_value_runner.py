"""Boundary tests for the frozen action-value controller."""
import importlib.util
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/data/run_epa_aqs_pm25_action_value.py'
spec = importlib.util.spec_from_file_location('action_value_runner', SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

ceiling_spec = importlib.util.spec_from_file_location(
    'dwell_ceiling_runner', ROOT / 'scripts/data/audit_epa_aqs_pm25_dwell_ceiling.py')
ceiling = importlib.util.module_from_spec(ceiling_spec)
ceiling_spec.loader.exec_module(ceiling)


def test_ceiling_dry_scope_and_reference_transport_fail_closed(monkeypatch, tmp_path, capsys):
    parent_path = ROOT / ceiling._config()['parent']['artifact']
    read = Path.read_bytes
    def protected(path):
        assert path != parent_path, 'native parent opened during dry run'
        return read(path)
    monkeypatch.setattr(Path, 'read_bytes', protected)
    monkeypatch.setattr(ceiling.frontier, 'stage_work', lambda *_: pytest.fail('native source opened'))
    assert ceiling.main([]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert not dry['opens_source'] and not dry['opens_parent'] and not dry['writes_output']
    for stage, key in [('extract', '2024'), ('extract', '2021'), ('evaluate', 'detroit_2022:2'),
                       ('evaluate', 'chicago_2022:3'), ('gate', 'unexpected')]:
        with pytest.raises(ValueError):
            ceiling._stage(stage, key, tmp_path, '/absent')
    (tmp_path / 'reference.json').write_text('{}')
    monkeypatch.setattr(ceiling.frontier, 'load_trace', lambda *_: pytest.fail('trace opened'))
    with pytest.raises(ValueError, match='transport'):
        ceiling._stage('evaluate', 'chicago_2022:2', tmp_path, '/absent', '0' * 64)
    changed = tmp_path / 'changed.yaml'
    changed.write_bytes(ceiling.CONFIG.read_bytes() + b'\n')
    monkeypatch.setattr(ceiling, 'CONFIG', changed)
    with pytest.raises(ValueError, match='design changed'):
        ceiling.main([])


def test_ceiling_gate_serializes_complete_reference_and_result(monkeypatch):
    sample = {'acquired': [[[float('nan')]]]}
    monkeypatch.setattr(ceiling, 'sample_action_values', lambda *a, **k: sample)
    monkeypatch.setattr(ceiling, 'exact_dwell_ceiling', lambda *a, **k: {})
    with pytest.raises(ValueError, match='Out of range'):
        ceiling._gate()
    sample['acquired'] = [[[None]]]
    monkeypatch.setattr(ceiling, 'exact_dwell_ceiling', lambda *a, **k: {'hidden': float('nan')})
    with pytest.raises(ValueError, match='Out of range'):
        ceiling._gate()


def test_ceiling_stage_reuses_frozen_parameters_and_only_the_cold_probe(monkeypatch, tmp_path):
    from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
    from autorole.data.epa_aqs_pm25_paid_history import _readonly
    model = ceiling.GaussianWindowModel(np.full(2, 14.), np.eye(2), .5)
    plan = {'node_ids': ['a', 'b'], 'coordinates_lat_lon': [[1., 2.], [3., 4.]],
            'fit_id': 'chicago_2022', 'training_hours': 5832, 'calibration_hours': 2928,
            'calibration_start_month': 9, 'offset': 0}
    parameters = {'model': ceiling._json_model(model), 'full_weight': .25, 'threshold': 14.5,
                  'raw_cut_indices': [0, 2916, 4374, 5832], 'flags': {'cold_probe': True}}
    reference = {'frozen_parameters': {'chicago_2022': {'2': plan}}, 'cells': {
        'chicago_2022:K2': {'status': 'complete', 'chronological': {'parameters': parameters}}}}
    target = tmp_path / 'reference.json'
    target.write_text(json.dumps(reference))
    raw = np.r_[np.ones((5832, 2)), np.full((2928, 2), 99999.)]
    trace = EPAAQSFieldTrace('chicago', 2022,
        tuple(datetime(2022, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i) for i in range(8760)),
        ('a', 'b'), _readonly(np.array(plan['coordinates_lat_lon'])), _readonly(raw),
        _readonly(np.isfinite(raw)), _readonly(np.full(raw.shape, '', dtype='<U1')), {})
    monkeypatch.setattr(ceiling.frontier, 'load_trace', lambda _: trace)
    def inspect(probe, fitted, **kwargs):
        assert len(probe.values) == 1458 and probe.values.max() == 1.
        assert probe.timestamps_gmt[0] == trace.timestamps_gmt[4374]
        assert ceiling._json_model(fitted) == parameters['model']
        assert kwargs['full_weight'] == .25 and kwargs['threshold'] == 14.5
        assert kwargs['reference'] == reference['cells']['chicago_2022:K2']
        assert kwargs['count'] == 48 and kwargs['budget'] == 2
        return {'matched': True}
    monkeypatch.setattr(ceiling, 'exact_dwell_ceiling', inspect)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    assert ceiling._stage('evaluate', 'chicago_2022:2', tmp_path, '/absent', digest) == {'matched': True}
    reference['ceiling'] = {'cells': {'chicago_2022:2': {'identity': 'cached'}}}
    target.write_text(json.dumps(reference))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    def fixed_inspect(probe, fitted, **kwargs):
        assert kwargs.pop('ceiling') == {'identity': 'cached'}
        return inspect(probe, fitted, **kwargs)
    monkeypatch.setattr(ceiling, 'exact_fixed_control_probe', fixed_inspect)
    assert ceiling._stage('evaluate', 'chicago_2022:2', tmp_path, '/absent', digest, True) == {'matched': True}


def test_ceiling_dirty_output_collision_and_worker_resource_boundaries(monkeypatch, tmp_path):
    monkeypatch.setattr(ceiling.estimator, '_numerical_dirty', lambda: True)
    monkeypatch.setattr(ceiling, '_desktop_ready', lambda: pytest.fail('resource gate reached'))
    with pytest.raises(RuntimeError, match='commit numerical'):
        ceiling.main(['--actual'])
    monkeypatch.setattr(ceiling.estimator, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(ceiling, '_desktop_ready', lambda: None)
    monkeypatch.setattr(ceiling.guard, '_state', lambda: {'commit': 'fixture'})
    def collision(_):
        raise FileExistsError('existing output')
    monkeypatch.setattr(ceiling.guard, '_output_path', collision)
    with pytest.raises(FileExistsError):
        ceiling.main(['--actual'])
    limits = []
    monkeypatch.setattr(ceiling.estimator, '_worker_limits', lambda: limits.append(True))
    monkeypatch.setattr(ceiling, '_stage', lambda *a: pytest.fail('stage reached without single-thread setting'))
    monkeypatch.setenv(ceiling.guard.THREADS[0], '2')
    with pytest.raises(RuntimeError, match='one numerical thread'):
        ceiling.main(['--worker-stage', 'gate', '--temporary', str(tmp_path),
                      '--worker-result', str(tmp_path / 'unused.json')])
    assert limits == [True] and not (tmp_path / 'unused.json').exists()


def _mock_ceiling_campaign(monkeypatch, tmp_path, *, bad_gate=False, fail_second=False,
                           incomplete=False, wrong_parent=False, fixed=False, wrong_ceiling=False):
    parent = tmp_path / 'parent.json'
    parent.write_text(json.dumps({'frozen_parameters': {}, 'cells': {
        f'chicago_2022:K{k}': {} for k in (2, 4)}}))
    design = {'schema': 'test', 'id': 'test', 'parent': {'artifact': 'parent.json'},
              'output_json': 'result.json'}
    if fixed:
        cached = tmp_path / 'cached.json'
        cached.write_text(json.dumps({'parent': design['parent'], 'cells': {}}))
        design['ceiling'] = {'artifact': 'cached.json'}
        monkeypatch.setattr(ceiling, 'CEILING_SHA', '0' * 64 if wrong_ceiling else
                            hashlib.sha256(cached.read_bytes()).hexdigest())
    monkeypatch.setattr(ceiling, 'ROOT', tmp_path)
    monkeypatch.setattr(ceiling, '_config', lambda *_: design)
    monkeypatch.setattr(ceiling, 'PARENT_SHA', '0' * 64 if wrong_parent else
                        hashlib.sha256(parent.read_bytes()).hexdigest())
    monkeypatch.setattr(ceiling.estimator, '_numerical_dirty', lambda: False)
    monkeypatch.setattr(ceiling, '_desktop_ready', lambda: None)
    monkeypatch.setattr(ceiling.guard, '_state', lambda: {'commit': 'fixture'})
    monkeypatch.setattr(ceiling.guard, '_output_path', lambda cfg: tmp_path / cfg['output_json'])
    for name in ceiling.guard.THREADS:
        monkeypatch.setenv(name, '1')
    calls = []
    read = Path.read_bytes
    def ordered_read(path):
        if path == parent:
            assert calls and calls[0] == ('gate', ''), 'parent read before gate'
        return read(path)
    monkeypatch.setattr(Path, 'read_bytes', ordered_read)
    def run(command, seconds, memory):
        stage, key = command[command.index('--worker-stage') + 1], command[command.index('--key') + 1]
        assert 0 < seconds <= 25 and memory == 1024**3
        assert command[:4] == ['nice', '-n', '19', 'ionice']
        calls.append((stage, key))
        if fail_second and key == ceiling.KEYS[1]:
            raise TimeoutError('synthetic stage failure')
        if stage == 'gate':
            value = {'source_free': True, 'hours': 1458, 'nodes': 8, 'budget': 4,
                     'enumerated_windows': 4, 'subsets_per_window': 70, 'strict_json': not bad_gate}
            if fixed:
                value['fixed_control_path_checked'] = True
        elif stage == 'extract':
            value = {}
        elif fixed:
            size = 28 if key.endswith(':2') else 70
            value = {'subsets': [{'status': 'complete', 'windows': [{}] * (47 if incomplete else 48)}
                                 for _ in range(4)] + [{'status': 'lower_bound_pruned'} for _ in range(size - 4)],
                     'candidate_count': 4}
        else:
            value = {'windows': [{}] * (47 if incomplete else 48), 'enumerated_windows': 4,
                     'pruned_windows': 44}
        target = Path(command[command.index('--worker-result') + 1])
        target.write_text(json.dumps(value | {'worker_peak_rss_bytes': 12345}))
        return .01, 1024
    monkeypatch.setattr(ceiling.guard, '_run', run)
    return calls


@pytest.mark.parametrize('mode', ['complete', 'gate', 'projected', 'parent', 'failure', 'incomplete'])
def test_ceiling_coordinator_order_budget_complete_matrix_and_failure_preservation(
    monkeypatch, tmp_path, mode,
):
    calls = _mock_ceiling_campaign(monkeypatch, tmp_path, bad_gate=mode == 'gate',
        fail_second=mode == 'failure', incomplete=mode == 'incomplete', wrong_parent=mode == 'parent')
    if mode == 'projected':
        # Force the declared worst-case campaign over budget before the parent read.
        monkeypatch.setattr(ceiling, 'TOTAL_SECONDS', 80)
    if mode == 'complete':
        assert ceiling.main(['--actual']) == 0
        saved = json.loads((tmp_path / 'result.json').read_text())
        assert set(saved['cells']) == set(ceiling.KEYS)
        assert saved['provenance']['command'][-1] == '--actual'
        assert saved['projected_worst_case_seconds'] <= 120
        assert calls == [('gate', ''), ('extract', '2022'),
                         ('evaluate', ceiling.KEYS[0]), ('evaluate', ceiling.KEYS[1])]
    else:
        with pytest.raises((ValueError, TimeoutError)):
            ceiling.main(['--actual'])
        assert not (tmp_path / 'result.json').exists()
        failures = list(tmp_path.glob('result.failed.*.json'))
        assert len(failures) == 1
        saved = json.loads(failures[0].read_text())
        assert saved['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'
        if mode in ('gate', 'projected', 'parent'):
            assert calls == [('gate', '')]
        if mode == 'failure':
            assert set(saved['partial_cells']) == {ceiling.KEYS[0]}


@pytest.mark.parametrize('mode', ['complete', 'cache_hash', 'incomplete', 'partial_failure'])
def test_fixed_control_mode_binds_cached_parent_and_enforces_complete_survivors(
    monkeypatch, tmp_path, mode,
):
    calls = _mock_ceiling_campaign(monkeypatch, tmp_path, fixed=True,
        wrong_ceiling=mode == 'cache_hash', incomplete=mode == 'incomplete',
        fail_second=mode == 'partial_failure')
    if mode == 'complete':
        assert ceiling.main(['--fixed-control', '--actual']) == 0
        saved = json.loads((tmp_path / 'result.json').read_text())
        assert saved['decision'] == 'EXACT_CONSTANT_SUBSET_AGGREGATE_EXISTENCE_ONLY'
        assert saved['source_free_gate']['fixed_control_path_checked']
        assert saved['provenance']['config_sha256'] == ceiling.FIXED_CONFIG_SHA
        assert len(saved['cells']['chicago_2022:4']['subsets']) == 70
    else:
        with pytest.raises((ValueError, TimeoutError)):
            ceiling.main(['--fixed-control', '--actual'])
        assert not (tmp_path / 'result.json').exists()
        failure = json.loads(next(tmp_path.glob('result.failed.*.json')).read_text())
        assert failure['status'] == 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE'
        if mode == 'cache_hash':
            assert calls == [('gate', '')]
        if mode == 'partial_failure':
            assert set(failure['partial_cells']) == {ceiling.KEYS[0]}


def test_fixed_config_dry_and_real_sourcefree_survivor_path(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ceiling.frontier, 'stage_work', lambda *a: pytest.fail('native source opened'))
    assert ceiling.main(['--fixed-control']) == 0
    assert json.loads(capsys.readouterr().out)['opens_parent'] is False
    ceiling._fixed_gate()  # Real numerical/cached/extra-rollout/full-JSON path; source-free only.
    changed = tmp_path / 'changed.yaml'
    changed.write_bytes(ceiling.FIXED_CONFIG.read_bytes() + b'\n')
    monkeypatch.setattr(ceiling, 'FIXED_CONFIG', changed)
    with pytest.raises(ValueError, match='design changed'):
        ceiling.main(['--fixed-control'])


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


@pytest.mark.parametrize('chronological,dwell,year', [(False, False, '2021'),
                                                   (True, False, '2022'), (True, True, '2022')])
def test_config_integer_source_years_accept_the_declared_cli_string_only(monkeypatch, tmp_path,
                                                                        chronological, dwell, year):
    seen = []
    monkeypatch.setattr(runner.frontier, 'stage_work', lambda *args: seen.append(args) or {'ok': True})
    assert runner._stage('extract', year, tmp_path, '/absent', chronological, dwell) == {'ok': True}
    assert seen == [('extract', year, tmp_path, '/absent')]
    if dwell:
        with pytest.raises(ValueError, match='held or unknown'):
            runner._stage('extract', '2021', tmp_path, '/absent', True, True)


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


def test_chronological_dry_mode_uses_its_frozen_schema_without_sources(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(runner, '_parent', lambda *_: pytest.fail('parent opened'))
    monkeypatch.setattr(runner.frontier, 'stage_work', lambda *_: pytest.fail('source opened'))
    assert runner.main(['--chronological']) == 0
    assert json.loads(capsys.readouterr().out)['opens_source'] is False
    changed = tmp_path / 'changed.yaml'
    changed.write_bytes(runner.CHRONOLOGICAL_CONFIG.read_bytes() + b'\n')
    monkeypatch.setattr(runner, 'CHRONOLOGICAL_CONFIG', changed)
    with pytest.raises(ValueError, match='design changed'):
        runner.main(['--chronological'])
    assert runner._config()['schema'] == 'autorole.epa_action_value.v1'


def test_chronological_child_command_propagates_mode(monkeypatch, tmp_path):
    captured = {}
    def run(command, *_args):
        captured['command'] = command
        Path(command[command.index('--worker-result') + 1]).write_text(json.dumps({
            'worker_peak_rss_bytes': 1}))
        return .1, 1
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_run', run)
    runner._run_stage('gate', '', tmp_path, '/absent', runner.time.monotonic(), [], chronological=True)
    assert '--chronological' in captured['command']


def test_chronological_gate_runs_fit_then_cold_probe_and_strict_json(monkeypatch):
    import autorole.data.epa_aqs_pm25_action_value as core
    seen = {}
    original_dumps, strict = runner.json.dumps, []
    def dumps(value, **kwargs):
        strict.append((value, kwargs.get('allow_nan')))
        return original_dumps(value, **kwargs)
    def fit(trace, *, budget):
        seen['fit_hours'], seen['budget'] = len(trace.values), budget
        probe = replace(trace, timestamps_gmt=trace.timestamps_gmt[6012:], values=trace.values[6012:],
                        observed=trace.observed[6012:], qualifiers=trace.qualifiers[6012:])
        return {'model': {'mean': [1.] * 11, 'spatial_covariance': np.eye(11).tolist(), 'rho': .5},
                'full_weight': .4, 'threshold': 2., 'fit_hours': 4008, 'calibration_hours': 2004,
                'probe_hours': 2004, 'raw_cut_indices': [0, 4008, 6012, 8016],
                'valid_class_support': {'fit_node_cells_after_warmup': 1,
                                        'calibration_positive_hours': 2,
                                        'calibration_negative_hours': 100},
                'flags': {'cold_probe': True}}, probe
    def sample(probe, *_args, **kwargs):
        seen['probe_hours'], seen['sample'] = len(probe.values), kwargs
        arm = {'scores': [[1.]] * 48, 'means': [[[1.]]] * 48, 'attempted': [[]] * 48,
               'future_attempt_counts': [96] * 48}
        return {'decision_hours': list(range(48)), 'arms': {name: dict(arm) for name in (
            'public_periodic', 'variance', 'threshold_brier')}}
    monkeypatch.setattr(core, 'fit_chronological_control', fit)
    monkeypatch.setattr(core, 'sample_action_values', sample)
    monkeypatch.setattr(runner.json, 'dumps', dumps)
    gate = runner._gate(True)
    assert seen == {'fit_hours': 8016, 'budget': 4, 'probe_hours': 2004,
                    'sample': {'budget': 4, 'full_weight': .4, 'threshold': 2., 'count': 48}}
    assert runner._gate_valid(gate, True)
    assert any(value is gate and allow_nan is False for value, allow_nan in strict)


def test_chronological_worker_serializes_only_typed_support_failure(monkeypatch, tmp_path):
    from autorole.data.epa_aqs_pm25_action_value import InsufficientChronologicalSupport
    monkeypatch.setattr(runner.frontier, 'worker_limits', lambda: None)
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, '1')
    result = tmp_path / 'result.json'
    monkeypatch.setattr(runner, '_stage', lambda *_args: (_ for _ in ()).throw(
        InsufficientChronologicalSupport('no support', support={'cuts': [0, 1, 2, 3]})))
    assert runner.main(['--chronological', '--worker-stage', 'evaluate', '--temporary', str(tmp_path),
                        '--worker-result', str(result)]) == 0
    assert json.loads(result.read_text())['status'] == 'unsupported'
    monkeypatch.setattr(runner, '_stage', lambda *_args: (_ for _ in ()).throw(ValueError('coding error')))
    with pytest.raises(ValueError, match='coding error'):
        runner.main(['--chronological', '--worker-stage', 'evaluate', '--temporary', str(tmp_path),
                     '--worker-result', str(tmp_path / 'error.json')])


def test_chronological_cells_require_cold_fixed_cuts_and_fitted_model():
    arm = {'pareto_win': [False] * 48, 'future_attempt_counts': [48] * 48}
    complete = {'status': 'complete', 'decision_hours': list(range(48)), 'event': [False] * 48,
                'valid': [True] * 48, 'arms': {name: dict(arm) for name in (
                    'public_periodic', 'variance', 'threshold_brier')},
                'chronological': {'raw_cut_indices': [0, 2916, 4374, 5832],
                                  'parameters': {'model': {'mean': [1.]}, 'fit_hours': 2916,
                                                 'calibration_hours': 1458, 'probe_hours': 1458,
                                                 'flags': {'cold_probe': True}}}}
    keys = [f'{fit}:K{budget}' for fit in runner._config(True)['scope']['fit_ids']
            for budget in runner.BUDGETS]
    cells = {}
    for key in keys:
        budget = int(key.rsplit('K', 1)[1])
        length = runner.PREFIX_HOURS[key.rsplit(':K', 1)[0]]
        cuts = [0, length // 2, 3 * length // 4, length]
        cells[key] = {**complete, 'arms': {name: {**arm, 'future_attempt_counts': [24 * budget] * 48}
                                            for name in ('public_periodic', 'variance', 'threshold_brier')},
                      'chronological': {'raw_cut_indices': cuts, 'parameters': {
                          **complete['chronological']['parameters'], 'fit_hours': cuts[1],
                          'calibration_hours': cuts[2] - cuts[1], 'probe_hours': cuts[3] - cuts[2]}}}
    assert runner._cells_valid(cells, True)
    original = cells[keys[0]]
    cells[keys[0]] = {**original, 'chronological': {**original['chronological'],
        'parameters': {**original['chronological']['parameters'], 'fit_hours': 1}}}
    assert not runner._cells_valid(cells, True)
    cells[keys[0]] = {**complete, 'chronological': {**complete['chronological'],
        'raw_cut_indices': [0, 2800, 4400, 5832]}}
    assert not runner._cells_valid(cells, True)
    cells[keys[0]] = {**complete, 'chronological': {**complete['chronological'],
        'parameters': {**complete['chronological']['parameters'], 'model': None}}}
    assert not runner._cells_valid(cells, True)


def test_dwell_requires_chronological_and_propagates_to_child(monkeypatch, capsys, tmp_path):
    with pytest.raises(SystemExit):
        runner.main(['--dwell'])
    captured = {}
    def run(command, *_args):
        captured['command'] = command
        Path(command[command.index('--worker-result') + 1]).write_text(json.dumps({
            'worker_peak_rss_bytes': 1}))
        return .1, 1
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_run', run)
    runner._run_stage('gate', '', tmp_path, '/absent', runner.time.monotonic(), [],
                      chronological=True, dwell=True)
    assert {'--chronological', '--dwell'} <= set(captured['command'])
    assert json.loads(capsys.readouterr().out)['stage'] == 'gate'
    assert runner.main(['--chronological', '--dwell']) == 0
    assert json.loads(capsys.readouterr().out)['hold_hours'] == 24


def test_dwell_cells_require_four_arms_both_control_rewards_and_frozen_scope():
    arm = {'pareto_win': [False] * 48, 'pareto_win_vs_compiled': [False] * 48,
           'pareto_win_both_controls': [False] * 48, 'future_attempt_counts': [48] * 48,
           'summary': {'pareto_wins_vs_compiled': 0, 'pareto_wins_both_controls': 0}}
    cells = {}
    for budget in (2, 4):
        cuts = [0, 2916, 4374, 5832]
        cells[f'chicago_2022:K{budget}'] = {
            'status': 'complete', 'hold_hours': 24, 'dwell': {'hold_hours': 24},
            'decision_hours': list(range(48)), 'event': [False] * 48, 'valid': [True] * 48,
            'arms': {name: {**arm, 'future_attempt_counts': [24 * budget] * 48} for name in (
                'public_periodic', 'variance', 'threshold_brier', 'compiled_periodic_hold')},
            'chronological': {'raw_cut_indices': cuts, 'parameters': {
                'model': {'mean': [1.]}, 'fit_hours': 2916, 'calibration_hours': 1458,
                'probe_hours': 1458, 'flags': {'cold_probe': True}}}}
    assert runner._cells_valid(cells, True, True)
    cells['chicago_2022:K2']['arms'].pop('compiled_periodic_hold')
    assert not runner._cells_valid(cells, True, True)
