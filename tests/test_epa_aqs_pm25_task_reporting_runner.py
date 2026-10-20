import hashlib
import importlib.util
import json
import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def runner():
    path = Path(__file__).resolve().parents[1] / 'scripts/data/run_epa_aqs_pm25_task_reporting.py'
    spec = importlib.util.spec_from_file_location('task_reporting_runner_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dry_run_does_not_access_parent_or_native(runner, monkeypatch, capsys):
    monkeypatch.setattr(runner, '_config', lambda: {})
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected source access')
    monkeypatch.setattr(runner, '_reference', forbidden)
    monkeypatch.setattr(runner, '_run_stage', forbidden)
    monkeypatch.setattr(runner.guard, '_exclusive', forbidden)
    assert runner.main([]) == 0
    assert json.loads(capsys.readouterr().out)['opens_parent'] is False


def test_frozen_config_mutation_rejected(runner, tmp_path, monkeypatch):
    config = tmp_path / 'design.yaml'
    config.write_text('changed')
    monkeypatch.setattr(runner, 'CONFIG', config)
    with pytest.raises(ValueError, match='design changed'):
        runner._config()


def _parent_fixture(tmp_path):
    identity = {'node_ids': list(range(8)), 'coordinates_lat_lon': [[i, i] for i in range(8)],
                'fit_id': 'chicago_2022', 'offset': -6, 'training_hours': 5832,
                'calibration_hours': 1458, 'calibration_start_month': 7, 'model': 'secret'}
    parent = {'cells': {'chicago_2022:K4': {'chronological': {'parameters': {
        'raw_cut_indices': [0, 2916, 4374, 5832], 'threshold': 'secret', 'probe': 'secret'}}}},
        'frozen_parameters': {'chicago_2022': {'4': identity}}}
    path = tmp_path / 'parent.json'
    path.write_text(json.dumps(parent))
    return path, parent


def test_reference_identity_only_and_hash_cuts(runner, tmp_path, monkeypatch):
    path, parent = _parent_fixture(tmp_path)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    design = {'parent': {'artifact': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}}
    reference = runner._reference(design)
    assert set(reference) == {'node_ids', 'coordinates_lat_lon', 'fit_id', 'offset', 'training_hours',
                              'calibration_hours', 'calibration_start_month'}
    assert 'secret' not in json.dumps(reference)
    path.write_text('changed')
    with pytest.raises(ValueError, match='parent changed'):
        runner._reference(design)
    parent['cells']['chicago_2022:K4']['chronological']['parameters']['raw_cut_indices'][1] = 0
    path.write_text(json.dumps(parent))
    design['parent']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='cuts changed'):
        runner._reference(design)


@dataclass
class Trace:
    values: object
    observed: object
    qualifiers: object
    timestamps_gmt: object
    deployment: str = 'chicago'
    year: int = 2022
    node_ids: tuple = tuple(range(8))
    coordinates_lat_lon: object = None


def test_native_identity_fixed_prefix_and_transport(runner, tmp_path, monkeypatch):
    path, parent = _parent_fixture(tmp_path)
    plan = parent['frozen_parameters']['chicago_2022']['4']
    plan.pop('model')
    identity = tmp_path / 'reference.json'
    identity.write_text(json.dumps(plan))
    digest = hashlib.sha256(identity.read_bytes()).hexdigest()
    trace = Trace(np.zeros((8760, 8)), np.zeros((8760, 8), bool), np.zeros((8760, 8)),
                  tuple(range(8760)), coordinates_lat_lon=np.array(plan['coordinates_lat_lon']))
    monkeypatch.setattr(runner.frontier, 'load_trace', lambda _: trace)
    seen = []
    monkeypatch.setattr(runner, 'calibration_slice', lambda t, p: seen.append(('validate', len(t.values))))
    monkeypatch.setattr(runner, 'chronological_blocks', lambda t: (seen.append(('prefix', len(t.values))) or
        (None, 'calibration', 'probe', (0, 2916, 4374, 5832))))
    assert runner._native_blocks(tmp_path, digest)[:2] == ('calibration', 'probe')
    assert seen == [('validate', 8760), ('prefix', 5832)]
    with pytest.raises(ValueError, match='transport'):
        runner._native_blocks(tmp_path, 'bad')
    trace.year = 2024
    with pytest.raises(ValueError, match='identity'):
        runner._native_blocks(tmp_path, digest)


def test_controller_preflight_refusals(runner, monkeypatch):
    monkeypatch.setattr(runner, '_config', lambda: {})
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: True)
    with pytest.raises(RuntimeError, match='commit numerical'):
        runner.main(['--actual'])
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: False)
    for name in runner.guard.THREADS:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match='one numerical thread'):
        runner.main(['--actual'])
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, '1')
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_state', lambda: ('head', ''))
    monkeypatch.setattr(runner.guard, '_output_path', lambda _: (_ for _ in ()).throw(FileExistsError()))
    with pytest.raises(FileExistsError):
        runner.main(['--actual'])


def test_worker_limits_and_stage_arguments(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, '_config', lambda: {})
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, '1')
    seen = []
    monkeypatch.setattr(runner.frontier, 'worker_limits', lambda: seen.append('limits'))
    monkeypatch.setattr(runner, '_desktop_ready', lambda: seen.append('desktop'))
    monkeypatch.setattr(runner, '_stage', lambda *args: (seen.append(args) or {}))
    monkeypatch.setattr(runner.guard, '_exclusive', lambda path, value: seen.append(('write', path, value)))
    output = tmp_path / 'worker.json'
    assert runner.main(['--worker-stage', 'evaluate', '--temporary', str(tmp_path), '--worker-result',
                        str(output), '--data-root', 'absent', '--reference-sha', 'hash']) == 0
    assert seen[:3] == ['limits', 'desktop', ('evaluate', tmp_path, 'absent', 'hash')]
    assert seen[3][0:2] == ('write', output)


@pytest.mark.parametrize('refresh', [False, True])
def test_compact_checks_complete_36_rows_and_wire_accounting(runner, refresh):
    hours, nodes = 1458, 8
    policies = runner.REFRESH_POLICIES if refresh else runner.POLICIES
    def phase():
        rows = []
        for seed in runner.SEEDS:
            for probability in runner.PROBABILITIES:
                for policy in policies:
                    rows.append({'seed': seed, 'erasure_probability': probability, 'policy': policy,
                        'send_masks': [[False] * nodes for _ in range(hours)],
                        'delivered_masks': [[False] * nodes for _ in range(hours)],
                        'ack_masks': [[False] * nodes for _ in range(hours)],
                        'sequence_numbers': [[-1] * nodes for _ in range(hours)],
                        'cache_states': [[0] * nodes for _ in range(hours)],
                        'receiver_ages': [[-1] * nodes for _ in range(hours)], 'alarm': [False] * hours,
                        'wire': {'synthetic_header_bytes': 8, 'data_payload_bytes': 8,
                                 'data_frame_bytes': 16, 'ack_payload_bytes': 3, 'ack_frame_bytes': 11},
                        'cost': {'local_sensing_attempts': hours * nodes, 'sink_data_listen_slots': 4 * hours,
                                 'data_tx_attempts': 0, 'data_rx_successes': 0, 'ack_tx_attempts': 0, 'ack_rx_successes': 0,
                                 **{prefix + suffix: 0 for prefix in ('data_tx', 'data_rx', 'ack_tx', 'ack_rx')
                                    for suffix in ('_bytes', '_payload_bytes', '_header_bytes')},
                                 'relay_transmissions': 0}})
        return {'hours': hours, 'node_ids': list(range(nodes)), 'rows': rows, 'truth_valid': [False] * hours}
    result = {'phases': {'calibration': phase(), 'probe': phase()}}
    compact = runner._compact(result, policies=policies)
    assert sum(len(p['rows']) for p in compact['phases'].values()) == 36
    assert compact['phases']['probe']['rows'][0]['send_node_bitmasks'] == [0] * hours
    incomplete = {'phases': {'calibration': phase(), 'probe': phase()}}
    incomplete['phases']['probe']['rows'].pop()
    with pytest.raises(ValueError, match='incomplete'):
        runner._compact(incomplete, policies=policies)


@pytest.mark.parametrize('failure', [None, 'gate', 'projection', 'extract', 'evaluate'])
def test_campaign_gate_order_and_partial_failure(runner, tmp_path, monkeypatch, failure):
    design = {'parent': {}, 'design': {}}
    monkeypatch.setattr(runner, '_config', lambda: design)
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: False)
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, '1')
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_state', lambda: ('head', ''))
    output = tmp_path / 'output.json'
    monkeypatch.setattr(runner.guard, '_output_path', lambda _: output)
    seen, records = [], []
    def exclusive(path, value):
        if path == output:
            records.append(value)
        else:
            path.write_text(json.dumps(value))
    monkeypatch.setattr(runner.guard, '_exclusive', exclusive)
    monkeypatch.setattr(runner, '_reference', lambda _: (seen.append('parent') or {'identity': 1}))
    def stage(args, directory, started, costs, name, reference_sha=''):
        seen.append(name)
        costs.append({'stage': name, 'wall_time_seconds': 100 if failure == 'projection' else 1, 'peak_rss_bytes': 1})
        if failure == name and name != 'gate':
            raise RuntimeError('synthetic failure')
        if name == 'gate':
            return {'decision': 'bad' if failure == 'gate' else 'SOURCE_FREE_RESOURCE_GATE_ONLY', 'rows': 36}
        if name == 'evaluate':
            assert reference_sha == hashlib.sha256((directory / 'reference.json').read_bytes()).hexdigest()
        return {'stage': name}
    monkeypatch.setattr(runner, '_run_stage', stage)
    status = runner.main(['--actual'])
    record = records[0]
    if failure:
        assert status == 1 and record['decision'] == 'TASK_REPORTING_INCOMPLETE_NOT_SCIENTIFIC_NEGATIVE'
        assert record['error']['stage'] == ('gate' if failure in ('gate', 'projection') else failure)
        assert record['cost']['stages']
        if failure in ('gate', 'projection'):
            assert seen == ['gate']
    else:
        assert status == 0 and seen == ['gate', 'parent', 'extract', 'evaluate']
        assert record['source_free_gate']['rows'] == 36
        assert record['result']['source_extraction'] == {'stage': 'extract'}


def test_refresh_dry_run_and_config_mutation(runner, tmp_path, monkeypatch, capsys):
    config = tmp_path / 'refresh.yaml'
    config.write_text('changed')
    monkeypatch.setattr(runner, 'REFRESH_CONFIG', config)
    with pytest.raises(ValueError, match='design changed'):
        runner._config(True)
    seen = []
    monkeypatch.setattr(runner, '_config', lambda refresh=False: (seen.append(refresh) or {}))
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected source access')
    monkeypatch.setattr(runner, '_reference', forbidden)
    monkeypatch.setattr(runner, '_run_stage', forbidden)
    monkeypatch.setattr(runner.guard, '_exclusive', forbidden)
    assert runner.main([]) == 0
    old = json.loads(capsys.readouterr().out)
    assert runner.main(['--refresh-control']) == 0
    refresh = json.loads(capsys.readouterr().out)
    assert old == refresh and seen == [False, True]
    assert not refresh['opens_parent'] and not refresh['opens_source'] and not refresh['writes_output']


def _refresh_rows(runner):
    phases = {}
    for phase in ('calibration', 'probe'):
        rows = [{'seed': seed, 'erasure_probability': probability, 'policy': policy, 'payload': [1, 2, 3]}
                for seed in runner.SEEDS for probability in runner.PROBABILITIES for policy in runner.REFRESH_POLICIES]
        phases[phase] = {'rows': rows}
    return {'phases': phases}


def test_refresh_exact_paired_parity_and_tampering(runner):
    result = _refresh_rows(runner)
    reference = copy.deepcopy(result)
    assert runner._refresh_parity(result, reference) == {
        'zero_loss_age_public_exact_pairs': 6, 'retained_heartbeat_exact_rows': 12}
    broken = copy.deepcopy(result)
    broken['phases']['probe']['rows'][0]['payload'] = [9]
    with pytest.raises(ValueError, match='zero-loss'):
        runner._refresh_parity(broken, reference)
    broken = copy.deepcopy(reference)
    next(row for row in broken['phases']['probe']['rows'] if row['policy'] == 'transition_heartbeat')['payload'] = [9]
    with pytest.raises(ValueError, match='heartbeat'):
        runner._refresh_parity(result, broken)


@pytest.mark.parametrize('corrupted', [False, True])
def test_refresh_campaign_reads_paired_reference_after_evaluation(runner, tmp_path, monkeypatch, corrupted):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    paired = tmp_path / 'paired.json'
    payload = json.dumps({'result': _refresh_rows(runner)})
    expected = hashlib.sha256(payload.encode()).hexdigest()
    design = {'parent': {}, 'design': {}, 'paired_reference': {'artifact': paired.name, 'sha256': expected}}
    monkeypatch.setattr(runner, '_config', lambda refresh=False: design)
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: False)
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, '1')
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_state', lambda: ('head', ''))
    output = tmp_path / 'output.json'
    monkeypatch.setattr(runner.guard, '_output_path', lambda _: output)
    records, seen = [], []
    def exclusive(path, value):
        if path == output:
            records.append(value)
        else:
            path.write_text(json.dumps(value))
    monkeypatch.setattr(runner.guard, '_exclusive', exclusive)
    monkeypatch.setattr(runner, '_reference', lambda _: (seen.append('identity') or {'identity': 1}))
    def stage(args, directory, started, costs, name, reference_sha=''):
        seen.append(name)
        assert args.refresh_control and not paired.exists()
        costs.append({'stage': name, 'wall_time_seconds': 1, 'peak_rss_bytes': 1})
        if name == 'gate':
            return {'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY', 'rows': 36}
        if name == 'evaluate':
            assert reference_sha == hashlib.sha256((directory / 'reference.json').read_bytes()).hexdigest()
            paired.write_text('corrupted' if corrupted else payload)
            return _refresh_rows(runner)
        return {'stage': name}
    monkeypatch.setattr(runner, '_run_stage', stage)
    status = runner.main(['--actual', '--refresh-control'])
    assert seen == ['gate', 'identity', 'extract', 'evaluate']
    record = records[0]
    if corrupted:
        assert status == 1 and record['error']['stage'] == 'paired-parity'
        assert record['decision'] == 'TASK_REPORTING_INCOMPLETE_NOT_SCIENTIFIC_NEGATIVE'
    else:
        assert status == 0
        assert record['result']['parity'] == {'zero_loss_age_public_exact_pairs': 6, 'retained_heartbeat_exact_rows': 12}


def _positive_rows(runner):
    phases = {}
    for name in ('calibration', 'probe'):
        rows = []
        for seed in runner.SEEDS:
            for probability in runner.PROBABILITIES:
                for policy in runner.POSITIVE_POLICIES:
                    rows.append({'seed': seed, 'erasure_probability': probability, 'policy': policy,
                        'cache_state_codes': [0], 'alarm': [False], 'send_node_bitmasks': [0],
                        'delivered_node_bitmasks': [0], 'ack_node_bitmasks': [0],
                        'fn': 0, 'fp': 0, 'episodes': {}, 'evaluable_detected_within6h': 0,
                        'cost': {'data_tx_bytes': 0, 'ack_tx_bytes': 0, 'ack_timeouts': 0,
                                 'source_ack_listen_slots': 0, 'sink_data_listen_slots': 4,
                                 'local_sensing_attempts': 8, 'local_state_updates': 8,
                                 'local_sensing_successes': 0}})
        phases[name] = {'hours': 1, 'node_ids': list(range(8)), 'timestamps_gmt': ['2022-01-01T00:00:00'],
                        'truth_valid': [False], 'truth_event': [False], 'local_flags': [[0] * 8],
                        'rows': rows, 'model': 'must-not-reach-actor'}
    return {'phases': phases}


@pytest.mark.parametrize('tamper', [None, 'positive', 'mask', 'metric', 'cost', 'retained'])
def test_positive_task_path_subset_and_retained_parity(runner, tamper):
    result = _positive_rows(runner)
    reference = copy.deepcopy(result)
    candidate = result['phases']['probe']['rows'][2]
    if tamper == 'positive': candidate['cache_state_codes'][0] = 2
    if tamper == 'mask': candidate['send_node_bitmasks'][0] = 1
    if tamper == 'metric': candidate['fn'] = 1
    if tamper == 'cost': candidate['cost']['ack_timeouts'] = 1
    if tamper == 'retained': reference['phases']['probe']['rows'][0]['fn'] = 1
    if tamper:
        with pytest.raises(ValueError):
            runner._positive_parity(result, reference)
    else:
        assert runner._positive_parity(result, reference) == {
            'positive_path_exact_pairs': 12, 'retained_control_exact_rows': 24, 'strict_tx_savings_pairs': 0}


def test_positive_mode_dry_run_frozen_config_and_no_parent_access(runner, monkeypatch, tmp_path, capsys):
    assert runner._config(positive_control=True)['design']['control_policy'] == 'transition_heartbeat'
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected source/parent/output access')
    monkeypatch.setattr(runner, '_saved_flags', forbidden)
    monkeypatch.setattr(runner, '_run_stage', forbidden)
    monkeypatch.setattr(runner.guard, '_exclusive', forbidden)
    assert runner.main(['--positive-control']) == 0
    assert json.loads(capsys.readouterr().out)['opens_parent'] is False
    with pytest.raises(SystemExit):
        runner.main(['--positive-control', '--refresh-control'])
    config = tmp_path / 'changed.yaml'
    config.write_text('changed')
    monkeypatch.setattr(runner, 'POSITIVE_CONFIG', config)
    with pytest.raises(ValueError, match='design changed'):
        runner._config(positive_control=True)


def test_saved_flags_hash_and_input_only_transport(runner, tmp_path, monkeypatch):
    result = _positive_rows(runner)
    parent = tmp_path / 'parent.json'
    record = {'schema': 'autorole.epa_task_reporting_result.v1', 'config_sha256': 'a' * 64,
              'error': None, 'result': result}
    parent.write_text(json.dumps(record))
    design = {'parent': {'artifact': parent.name, 'sha256': hashlib.sha256(parent.read_bytes()).hexdigest(),
                         'config_sha256': 'a' * 64}}
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    phases, retained = runner._saved_flags(design)
    assert retained == result
    assert all(set(phase) == {'hours', 'node_ids', 'timestamps_gmt', 'local_flags',
                             'truth_valid', 'truth_event', 'local_sensing_successes'} for phase in phases.values())
    assert 'must-not-reach-actor' not in json.dumps(phases)
    parent.write_text('changed')
    with pytest.raises(ValueError, match='identity changed'):
        runner._saved_flags(design)


@pytest.mark.parametrize('failure', [None, 'gate', 'evaluate', 'parity'])
def test_positive_campaign_gate_precedes_saved_flags_and_skips_native(runner, tmp_path, monkeypatch, failure):
    design = {'parent': {'artifact': 'parent.json', 'sha256': 'a' * 64}, 'design': {}}
    monkeypatch.setattr(runner, '_config', lambda **kwargs: design)
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: False)
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, '1')
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_state', lambda: ('head', ''))
    monkeypatch.setattr(runner.guard, '_output_path', lambda _: tmp_path / 'never-created.json')
    seen, records = [], []
    def forbidden(*args, **kwargs):
        raise AssertionError('native extraction or identity access')
    monkeypatch.setattr(runner, '_reference', forbidden)
    monkeypatch.setattr(runner.frontier, 'stage_work', forbidden)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda p, v: records.append(v))
    def saved(_):
        seen.append('saved-reference')
        reference = _positive_rows(runner)
        if failure == 'parity': reference['phases']['probe']['rows'][0]['fn'] = 1
        return {}, reference
    monkeypatch.setattr(runner, '_saved_flags', saved)
    def stage(args, directory, started, costs, name, reference_sha=''):
        seen.append(name)
        assert args.positive_control and not args.refresh_control and not reference_sha
        costs.append({'stage': name, 'wall_time_seconds': 1, 'peak_rss_bytes': 1})
        if failure == name: raise ValueError('synthetic failure')
        if name == 'gate': return {'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY', 'rows': 36}
        return _positive_rows(runner)
    monkeypatch.setattr(runner, '_run_stage', stage)
    status = runner.main(['--positive-control', '--actual'])
    assert seen == (['gate'] if failure == 'gate' else ['gate', 'evaluate'] if failure == 'evaluate'
                    else ['gate', 'evaluate', 'saved-reference'])
    if failure:
        assert status == 1 and records[0]['decision'] == 'TASK_REPORTING_INCOMPLETE_NOT_SCIENTIFIC_NEGATIVE'
        assert records[0]['error']['stage'] == ('paired-parity' if failure == 'parity' else failure)
    else:
        assert status == 0 and records[0]['decision'] == 'POSITIVE_REFRESH_TASK_SUFFICIENCY_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
        assert records[0]['result']['source_reuse']['native_source_reread'] is False


def test_rendezvous_dry_run_and_frozen_design(runner, monkeypatch, tmp_path, capsys):
    assert runner._config(rendezvous_control=True)['design']['policies'] == list(runner.RENDEZVOUS_POLICIES)
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected saved/native/output access')
    monkeypatch.setattr(runner, '_saved_flags', forbidden)
    monkeypatch.setattr(runner, '_run_stage', forbidden)
    monkeypatch.setattr(runner.guard, '_exclusive', forbidden)
    assert runner.main(['--rendezvous-control']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['policy_seed_erasure_rows'] == 48 and not result['opens_parent']
    with pytest.raises(SystemExit):
        runner.main(['--rendezvous-control', '--positive-control'])
    changed = tmp_path / 'design.yaml'
    changed.write_text('changed')
    monkeypatch.setattr(runner, 'RENDEZVOUS_CONFIG', changed)
    with pytest.raises(ValueError, match='design changed'):
        runner._config(rendezvous_control=True)


@pytest.mark.parametrize('mode', ['rendezvous', 'lease', 'promise'])
@pytest.mark.parametrize('failure', [None, 'gate', 'evaluate'])
def test_rendezvous_campaign_uses_48row_gate_without_native_extraction(
    runner, tmp_path, monkeypatch, failure, mode,
):
    lease, promise = mode == 'lease', mode == 'promise'
    design = {'parent': {'artifact': 'parent.json', 'sha256': 'a' * 64}, 'design': {}}
    monkeypatch.setattr(runner, '_config', lambda **kwargs: design)
    monkeypatch.setattr(runner.estimator, '_numerical_dirty', lambda: False)
    for name in runner.guard.THREADS:
        monkeypatch.setenv(name, '1')
    monkeypatch.setattr(runner, '_desktop_ready', lambda: None)
    monkeypatch.setattr(runner.guard, '_state', lambda: ('head', ''))
    monkeypatch.setattr(runner.guard, '_output_path', lambda _: tmp_path / 'never-created.json')
    seen, records = [], []
    def forbidden(*args, **kwargs):
        raise AssertionError('native source or old-policy outcome access')
    monkeypatch.setattr(runner, '_reference', forbidden)
    monkeypatch.setattr(runner, '_saved_flags', forbidden)
    monkeypatch.setattr(runner.frontier, 'stage_work', forbidden)
    monkeypatch.setattr(runner.guard, '_exclusive', lambda p, v: records.append(v))
    if lease or promise:
        monkeypatch.setattr(runner, '_lease_parity', lambda *args: {'retained_rendezvous_exact_rows': 60 if promise else 48})
    def stage(args, directory, started, costs, name, reference_sha=''):
        seen.append(name)
        assert getattr(args, mode + '_control') and not reference_sha
        costs.append({'stage': name, 'wall_time_seconds': 1, 'peak_rss_bytes': 1})
        if name == failure: raise ValueError('synthetic failure')
        return {'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY', 'rows': 72 if promise else 60 if lease else 48} if name == 'gate' else {}
    monkeypatch.setattr(runner, '_run_stage', stage)
    status = runner.main(['--' + mode + '-control', '--actual'])
    assert seen == (['gate'] if failure == 'gate' else ['gate', 'evaluate'])
    assert records[0]['schema'] == ('autorole.epa_ack_shared_promise_result.v1' if promise else
        'autorole.epa_ack_leased_clearing_result.v1' if lease else 'autorole.epa_rendezvous_result.v1')
    if failure:
        assert status == 1 and records[0]['error']['stage'] == failure
    else:
        assert status == 0 and records[0]['decision'] == ('ACK_SHARED_AWAKE_PROMISE_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
            if promise else 'ACK_LEASED_CLEARING_CONTROL_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
            if lease else 'PAID_RENDEZVOUS_FRONTIER_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE')
        assert not records[0]['result']['source_reuse']['native_source_reread']


@pytest.mark.parametrize('mode', ['rendezvous', 'lease', 'promise'])
def test_rendezvous_source_free_full_gate_cannot_open_saved_flags(runner, tmp_path, monkeypatch, mode):
    def forbidden(*args, **kwargs):
        raise AssertionError('source-free gate opened native/saved parent')
    monkeypatch.setattr(runner, '_saved_flags', forbidden)
    monkeypatch.setattr(runner, '_reference', forbidden)
    monkeypatch.setattr(runner.frontier, 'stage_work', forbidden)
    kwargs = {mode + '_control': True}
    result = runner._stage('gate', tmp_path, 'absent', **kwargs)
    assert result['source_free'] and result['rows'] == {'rendezvous': 48, 'lease': 60, 'promise': 72}[mode] and result['phase_hours'] == 1458
    with pytest.raises(ValueError, match='extraction'):
        runner._stage('extract', tmp_path, 'absent', **kwargs)


@pytest.mark.parametrize('promise', [False, True])
def test_lease_dry_run_frozen_design_without_parent(runner, monkeypatch, tmp_path, capsys, promise):
    mode = 'promise' if promise else 'lease'
    assert runner._config(**{mode + '_control': True})['design']['policies'] == list(runner.PROMISE_POLICIES if promise else runner.LEASE_POLICIES)
    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected parent or output access')
    monkeypatch.setattr(runner, '_saved_flags', forbidden)
    monkeypatch.setattr(runner, '_run_stage', forbidden)
    monkeypatch.setattr(runner.guard, '_exclusive', forbidden)
    assert runner.main(['--' + mode + '-control']) == 0
    assert json.loads(capsys.readouterr().out)['policy_seed_erasure_rows'] == (72 if promise else 60)
    with pytest.raises(SystemExit):
        runner.main(['--' + mode + '-control', '--rendezvous-control'])
    changed = tmp_path / 'changed.yaml'
    changed.write_text('changed')
    monkeypatch.setattr(runner, 'PROMISE_CONFIG' if promise else 'LEASE_CONFIG', changed)
    with pytest.raises(ValueError, match='design changed'):
        runner._config(**{mode + '_control': True})


@pytest.mark.parametrize('promise', [False, True])
@pytest.mark.parametrize('tamper', [None, 'row', 'hash', 'missing'])
def test_lease_old48_fullrow_parity_checked_postcomputation(runner, tmp_path, monkeypatch, tamper, promise):
    policies = runner.LEASE_POLICIES if promise else runner.RENDEZVOUS_POLICIES
    old = {'phases': {phase: {'rows': [dict(seed=s, erasure_probability=p, policy=pol, proof=[1, 2])
        for s in runner.SEEDS for p in runner.PROBABILITIES for pol in policies]}
        for phase in ('calibration', 'probe')}}
    result = copy.deepcopy(old)
    result['phases']['probe']['rows'].append({'policy': 'ack_promise2' if promise else 'ack_clear2'})
    reference = tmp_path / 'reference.json'
    reference.write_text(json.dumps({'result': old}))
    design = {'paired_reference': {'artifact': reference.name, 'sha256': hashlib.sha256(reference.read_bytes()).hexdigest()}}
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    if tamper == 'row': result['phases']['probe']['rows'][0]['proof'][1] = 3
    if tamper == 'hash': reference.write_text('changed')
    if tamper == 'missing': result['phases']['probe']['rows'].pop(0)
    if tamper:
        with pytest.raises(ValueError): runner._lease_parity(result, design, policies)
    else:
        assert runner._lease_parity(result, design, policies) == {'retained_rendezvous_exact_rows': 60 if promise else 48}


@pytest.mark.parametrize('tamper', [None, 'wire', 'tx', 'rx', 'payload'])
def test_promise_ACK_payload_not_free_in_packet_recount(runner, tamper):
    from autorole.data.epa_aqs_pm25_task_reporting import reporting_replay
    flags = np.ones((6, 8), dtype=np.uint8)
    erased = np.zeros_like(flags, dtype=bool)
    row = reporting_replay(flags, budget=4, policy='positive_heartbeat',
        data_erased=erased, ack_erased=erased, rendezvous='ack_promise2', beacon_erased=erased)
    row['policy'] = 'ack_promise2'
    if tamper == 'wire': row['wire']['ack_frame_bytes'] = 11
    if tamper == 'tx': row['cost']['ack_tx_bytes'] -= 4
    if tamper == 'rx': row['cost']['ack_rx_bytes'] -= 4
    if tamper == 'payload': row['cost']['ack_tx_payload_bytes'] -= 4
    if tamper:
        with pytest.raises(ValueError, match='packet accounting'): runner._packet_accounting(row)
    else:
        runner._packet_accounting(row)


@pytest.mark.parametrize('tamper', [None, 'revoked', 'tail', 'absent_ACK'])
def test_promise_recount_checks_binding_and_tail(runner, tamper):
    from autorole.data.epa_aqs_pm25_task_reporting import reporting_replay
    flags = np.full((2, 8), 2, dtype=np.uint8)
    erased = np.zeros_like(flags, dtype=bool)
    row = reporting_replay(flags, budget=4, policy='positive_heartbeat',
        data_erased=erased, ack_erased=erased, rendezvous='ack_promise2', beacon_erased=erased)
    row['policy'] = 'ack_promise2'
    if tamper == 'revoked': row['rendezvous']['binding_sink_until'][1] = 0
    if tamper == 'tail': row['rendezvous']['boundary']['unpaid_tail_hours'] = 0
    if tamper == 'absent_ACK': row['rendezvous']['offered_deadlines'][0][7] = 6
    args = row, np.asarray(row['send_masks']), np.asarray(row['delivered_masks'])
    if tamper:
        with pytest.raises(ValueError, match='rendezvous'): runner._rendezvous_accounting(*args)
    else:
        runner._rendezvous_accounting(*args)


@pytest.mark.parametrize('tamper', [None, 'radio', 'bytes', 'rx', 'wake', 'control', 'known'])
def test_rendezvous_compaction_recounts_physical_traces(runner, tamper):
    from autorole.data.epa_aqs_pm25_task_reporting import reporting_replay
    flags = np.ones((6, 8), dtype=np.uint8)
    erased = np.zeros_like(flags, dtype=bool)
    row = reporting_replay(flags, budget=4, policy='positive_heartbeat',
        data_erased=erased, ack_erased=erased, rendezvous='paid_watch', beacon_erased=erased)
    row['policy'] = 'paid_watch'
    detail = row['rendezvous']
    if tamper == 'radio': detail['radio_tx_masks'][0][0] |= 1
    if tamper == 'bytes': detail['cost']['beacon_tx_bytes'] += 1
    if tamper == 'rx': detail['cost']['radio_rx_subslots'] += 1
    if tamper == 'wake': detail['cost']['radio_wake_events'] += 1
    if tamper == 'control': detail['control_hours'][0] = False
    if tamper == 'known': detail['known_plan_masks'][0][0] = 63
    args = row, np.asarray(row['send_masks']), np.asarray(row['delivered_masks'])
    if tamper:
        with pytest.raises(ValueError, match='rendezvous'):
            runner._rendezvous_accounting(*args)
    else:
        runner._rendezvous_accounting(*args)
