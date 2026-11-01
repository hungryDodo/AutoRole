"""Actual caller release, production transfer and independent value replay."""
from copy import deepcopy
import hashlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from autorole.models.gas_caller_ownership import CallerOwnership
from autorole.models.gas_costs import cost_report_from_rollout, validate_cost_report
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_execution_buffers import validate_execution_buffers, kernel_action_schedule
from autorole.models.gas_gate import export_gate
from autorole.models.gas_host_payloads import host_frame_schedule
from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.gas_ownership_validation import validate_ownership
from autorole.models.gas_policy import rollout_policy
from autorole.models.gas_prestimulus import rollout_prestimulus_full
from autorole.models.gas_training import initialize, export


@pytest.fixture(scope='module')
def library(tmp_path_factory):
    if shutil.which('cc') is None: pytest.skip('C compiler unavailable')
    root = Path(__file__).resolve().parents[1]
    target = tmp_path_factory.mktemp('ownership')/'combined.so'
    subprocess.run(['cc', '-std=c11', '-shared', '-fPIC', str(root/'src/autorole/models/gas_incremental.c'),
                    str(root/'src/autorole/models/gas_gate.c'), '-o', str(target)], check=True, timeout=10)
    return load_gas_incremental(target)


def models():
    cheap = export('cheap', initialize('cheap', 0)['params'])
    full = export('full', initialize('full', 0)['params'])
    gate = export_gate(dict(weights=np.zeros(30), bias=0.), fit_logit_max_abs_accumulator=100000)
    return cheap, full, gate


def execution(trace):
    value = dict(kernel=trace['kernel_execution_record'], receiver=trace['receiver_buffer_execution_record'],
                 kernel_action_schedule=kernel_action_schedule(trace), wire=trace['wire_buffer_execution_record'],
                 host_frame_schedule=host_frame_schedule(trace), caller_returns=trace['caller_return_execution_record'],
                 kernel_setup=trace['kernel_setup_execution_record'])
    if 'gate_execution_record' in trace: value['gate'] = trace['gate_execution_record']
    raw = cost_report_from_rollout(trace, binding=dict(arm=trace['mode'], seed=0, trial_id='generated_caller'))['raw_rollout_counters']
    local = ([dict(tick=row['tick'], full_nodes=[n for n,a in enumerate(row['actions']) if a['full']])
              for row in trace['ticks']] if trace['mode'] in {'LOCAL_CACHE', 'LOCAL_EXIT'} else None)
    validated, _ = validate_execution_buffers(value, raw, local)
    return raw, validated


@pytest.fixture(scope='module')
def context_trace(library):
    cheap, full, gate = models()
    q = np.zeros((60, 9, 32), dtype=np.int8)
    return rollout_policy(q, cheap, full, mode='DIRECT_CONTEXT_H1', gate_model=gate, threshold=0,
                          kernel_library=library, observe_ownership=True)


@pytest.mark.parametrize('mode', ['FULL', 'CHEAP', 'BEST_STATIC', 'CONTEXT_ONLY', 'CONTEXT_ONLY_FULL',
                                  'PRESTIMULUS_FULL', 'LOCAL_CACHE', 'LOCAL_EXIT', 'HELD_CONTEXT_H8'])
def test_all_mode_copies_transfers_and_phase_overlap_replay(mode, library):
    cheap, full, gate = models(); q = np.zeros((60, 9, 32), dtype=np.int8)
    options = dict(kernel_library=library)
    if mode == 'BEST_STATIC': options['static_node'] = 2
    if mode == 'LOCAL_CACHE': options['cache_threshold'] = 64
    if mode == 'LOCAL_EXIT': options.update(local_gate_model=gate, local_threshold=0)
    if mode == 'HELD_CONTEXT_H8': options.update(gate_model=gate, threshold=0)
    run = (lambda **kw: rollout_prestimulus_full(q[0], full, **kw)) if mode == 'PRESTIMULUS_FULL' else (
        lambda **kw: rollout_policy(q, cheap, full, mode=mode, **kw))
    trace = run(**options, observe_ownership=True)
    baseline = run(**options)
    # Arrays/packets in audit evidence remain retained. Only named copies have
    # weak deallocation evidence; every other common field is byte/value exact.
    def canonical(value):
        if isinstance(value, np.ndarray): return (value.dtype.str, value.shape, value.tobytes())
        if isinstance(value, dict): return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, list): return [canonical(v) for v in value]
        return value
    assert canonical({k:v for k,v in trace.items() if k != 'ownership_execution_record'}) == canonical(baseline)
    raw, records = execution(trace)
    normalized, summary = validate_ownership(trace['ownership_execution_record'], raw, records)
    assert normalized == trace['ownership_execution_record']
    assert summary['additional_payload_traffic_bytes'] >= 446
    if mode == 'LOCAL_CACHE': assert summary['additional_caller_copy_write_bytes'] == 531*40
    if mode == 'LOCAL_EXIT': assert summary['additional_caller_copy_write_bytes'] == 540*10
    if mode == 'HELD_CONTEXT_H8':
        assert summary['caller_copy_count'] == 540
        assert summary['known_coexisting_caller_payload_peak_bytes'] >= 1512+90


def test_h1_terminal_delivery_and_each_tampered_lifetime_are_rejected(context_trace):
    trace = context_trace; raw, records = execution(trace)
    record = trace['ownership_execution_record']; _, summary = validate_ownership(record, raw, records)
    assert summary['caller_copy_count'] == 540
    assert record['caller']['events'][-1]['kind'] == 'feedback'
    assert record['caller']['events'][-1]['tick'] == 80
    mutations = [
        lambda e: e.pop(),
        lambda e: next(x for x in e if x['event']=='array').__setitem__('sha256','0'*64),
        lambda e: next(x for x in e if x['event']=='phase').__setitem__('caller_array_bytes',0),
        lambda e: next(x for x in e if x['event']=='phase').__setitem__('transient_bytes',0),
        lambda e: e.remove(next(x for x in e if x['event']=='weak_release')),
        lambda e: next(x for x in e if x['event']=='packet').__setitem__('operation','audit_transfer'),
        lambda e: next(x for x in e if x['event']=='prediction')['payloads']['mean_logits'].__setitem__('sha256','0'*64),
    ]
    for mutate in mutations:
        bad = deepcopy(record); mutate(bad['caller']['events'])
        with pytest.raises(ValueError, match='ownership'): validate_ownership(bad, raw, records)


def test_constructor_omission_capacity_forgery_and_rehashed_values_are_rejected(context_trace):
    record = context_trace['ownership_execution_record']; raw, records = execution(context_trace)
    def events(value, owner): return value[owner]['resets'][0]['events']
    def rehash_nonzero(value):
        row = events(value, 'receiver')[3]
        body = b'\x01'+bytes(row['bytes']-1)
        row.update(snapshot_hex=body.hex(), sha256=hashlib.sha256(body).hexdigest())
    def invent_clock_write(value):
        row = events(value, 'receiver')[-1]
        row.update(operation='write', dtype='<u4', shape=[], bytes=4,
                   snapshot_hex='00000000', sha256=hashlib.sha256(bytes(4)).hexdigest())
    mutations = [
        lambda v: events(v, 'receiver').pop(3),
        rehash_nonzero, invent_clock_write,
        lambda v: v['beliefs'].pop(),
        lambda v: v['beliefs'][1].__setitem__('node', True),
        lambda v: events(v, 'receiver')[4].__setitem__('bytes', True),
        lambda v: v['receiver']['resets'][0].__setitem__('reset_index', False),
        lambda v: events(v, 'receiver')[0].__setitem__('source', 'invented.py'),
        lambda v: events(v, 'gate').__setitem__(11, deepcopy(events(v, 'gate')[0])),
        lambda v: events(v, 'gate')[-1].__setitem__('bytes', 42),
    ]
    for mutate in mutations:
        bad = deepcopy(record); mutate(bad)
        with pytest.raises(ValueError): validate_ownership(bad, raw, records)


@pytest.mark.parametrize('threshold', [-1000000, 0, 1000000])
def test_nonzero_context_gate_actions_replay_and_match_flat_actor(library, threshold):
    from autorole.models.gas_policy_compiled import rollout_compiled_h8
    cheap, full, _ = models()
    gate = export_gate(dict(weights=np.linspace(-.01,.02,30),bias=.001), fit_logit_max_abs_accumulator=100000)
    q = np.random.default_rng(739).integers(-127,128,(60,9,32),dtype=np.int16).astype(np.int8)
    trace = rollout_policy(q, cheap, full, mode='HELD_CONTEXT_H8', gate_model=gate,
                          threshold=threshold, kernel_library=library, observe_ownership=True)
    raw, records = execution(trace)
    validate_ownership(trace['ownership_execution_record'], raw, records)
    flat = rollout_compiled_h8(q, cheap, full, gate_model=gate, threshold=threshold, kernel_library=library)
    for a,b in zip(trace['ticks'],flat['ticks']):
        assert a['actions']==b['actions'] and a['contexts']==b['contexts']
        assert a['score_messages']==b['score_messages'] and a['feedback_message']==b['feedback_message']
        for name in a['receiver_prediction']: np.testing.assert_array_equal(a['receiver_prediction'][name],b['receiver_prediction'][name])
    assert 'ownership_execution_record' not in flat


def test_weak_array_record_rejects_a_still_retained_copy():
    observer = CallerOwnership(); value = np.full(10, 128, dtype=np.uint8)
    observer.array(value, 'local_exit_context', tick=21, node=0)
    with pytest.raises(RuntimeError, match='remain live'): observer.record(mode='LOCAL_EXIT', digest='0'*64)
    del value
    assert observer.record(mode='LOCAL_EXIT', digest='0'*64)['end_live_arrays'] == 0


def test_invalid_prestimulus_observation_rejects_before_advancing_source():
    cheap, full, _ = models(); consumed = []
    def source():
        consumed.append(True)
        yield 0, {}
    with pytest.raises(ValueError, match='concrete kernels'):
        rollout_streamed_policy(source(), cheap, full, mode='PRESTIMULUS_FULL', observe_ownership=True)
    assert consumed == []


@pytest.mark.parametrize('capability', ['supports_payload_traffic', 'supports_setup_traffic'])
def test_missing_observation_capability_does_not_advance_source(library, monkeypatch, capability):
    cheap, full, _ = models(); consumed = []
    def source():
        consumed.append(True)
        yield 0, {}
    monkeypatch.setattr(library, capability, False)
    with pytest.raises(ValueError, match='capabilities'):
        rollout_streamed_policy(source(), cheap, full, mode='PRESTIMULUS_FULL', kernel_library=library, observe_ownership=True)
    assert consumed == []


def test_v5_pays_only_new_initialization_and_destination_copies(library):
    cheap, full, _ = models()
    bins = ((s, {n:[['100']*8 for _ in range(90)] for n in range(9)}) for s in range(21))
    trace = rollout_streamed_policy(bins, cheap, full, mode='CONTEXT_ONLY', kernel_library=library, observe_ownership=True)
    options = dict(binding=dict(arm='CONTEXT_ONLY',seed=0,trial_id='generated_ownership'), version=5)
    report = cost_report_from_rollout(trace, **options)
    old = deepcopy(trace); old.pop('ownership_execution_record')
    baseline = cost_report_from_rollout(old, **options)
    assert validate_cost_report(report) == report
    assert report['axes']['buffer_reads_writes_bytes']['value']-baseline['axes']['buffer_reads_writes_bytes']['value'] == report['ownership_summary']['additional_payload_traffic_bytes']
    for axis in report['axes']:
        if axis not in {'buffer_reads_writes_bytes','peak_live_buffers'}: assert report['axes'][axis] == baseline['axes'][axis]
    assert report['coverage']['complete'] is False
    forged = deepcopy(report); forged['ownership_execution']['frontends'].pop()
    with pytest.raises(ValueError): validate_cost_report(forged)
