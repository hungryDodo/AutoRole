"""Wire-schedule binding and reconciliation for finite deployment payloads."""
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from autorole.data.gas_wire import CausalBeliefState,ReceiverCache,encode_score,encode_feedback
from autorole.models.gas_costs import cost_report_from_rollout,validate_cost_report
from autorole.models.gas_deployment import rollout_streamed_policy
from autorole.models.gas_execution_buffers import kernel_action_schedule,validate_execution_buffers
from autorole.models.gas_finite_payloads import validate_finite_payloads
from autorole.models.gas_gate import export_gate
from autorole.models.gas_host_payloads import host_frame_schedule
from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.gas_policy import rollout_policy
from autorole.models.gas_training import initialize,export


@pytest.fixture(scope='module')
def library(tmp_path_factory):
    if shutil.which('cc')is None:pytest.skip('C compiler unavailable')
    root=Path(__file__).resolve().parents[1];target=tmp_path_factory.mktemp('finite')/'combined.so'
    subprocess.run(['cc','-std=c11','-shared','-fPIC',str(root/'src/autorole/models/gas_incremental.c'),
                    str(root/'src/autorole/models/gas_gate.c'),'-o',str(target)],check=True,timeout=10)
    return load_gas_incremental(target)


def models():
    return export('cheap',initialize('cheap',0)['params']),export('full',initialize('full',0)['params'])


def execution(trace):
    raw=cost_report_from_rollout(trace,binding=dict(arm=trace['mode'],seed=0,trial_id='generated_finite'))['raw_rollout_counters']
    records=dict(kernel=trace['kernel_execution_record'],receiver=trace['receiver_buffer_execution_record'],
                 kernel_action_schedule=kernel_action_schedule(trace),wire=trace['wire_buffer_execution_record'],
                 host_frame_schedule=host_frame_schedule(trace),caller_returns=trace['caller_return_execution_record'],
                 kernel_setup=trace['kernel_setup_execution_record'])
    if'gate_execution_record'in trace:records['gate']=trace['gate_execution_record']
    local=([dict(tick=r['tick'],full_nodes=[n for n,a in enumerate(r['actions'])if a['full']])for r in trace['ticks']]
           if trace['mode']in{'LOCAL_CACHE','LOCAL_EXIT'}else None)
    records,_=validate_execution_buffers(records,raw,local)
    return raw,records


@pytest.mark.parametrize('mode',['FULL','LOCAL_CACHE','DIRECT_CONTEXT_H1','HELD_CONTEXT_H8'])
def test_typed_clock_and_cache_schedule_replay(mode,library):
    cheap,full=models();q=np.zeros((60,9,32),dtype=np.int8)
    kwargs=dict(cache_threshold=64)if mode=='LOCAL_CACHE'else{}
    if mode in{'DIRECT_CONTEXT_H1','HELD_CONTEXT_H8'}:
        kwargs.update(gate_model=export_gate(dict(weights=np.zeros(30),bias=0.),fit_logit_max_abs_accumulator=100000),threshold=0)
    trace=rollout_policy(q,cheap,full,mode=mode,kernel_library=library,observe_ownership=True,observe_finite_payloads=True,**kwargs)
    raw,records=execution(trace)
    _,summary=validate_finite_payloads(trace['finite_payload_execution_record'],raw,records,
                                      trace['ownership_execution_record'],trace.get('supplementary_policy_work'))
    assert summary['clock_instances']==(10 if mode in{'DIRECT_CONTEXT_H1','HELD_CONTEXT_H8'}else 1)
    assert summary['actual_clock_capacity_bytes']==5*summary['clock_instances']
    assert summary['additional_persistent_capacity_bytes']==summary['clock_instances']
    assert summary['actual_clock_RW_bytes']-summary['previous_abstract_clock_RW_bytes']==summary['clock_RW_adjustment_bytes']
    if mode=='LOCAL_CACHE':assert summary['L1_calls']==531 and summary['L1_additional_RW_bytes']==531*(328+264-32)
    bad=deepcopy(trace['finite_payload_execution_record']);bad['receiver_clock']['operations'].pop()
    with pytest.raises(ValueError):validate_finite_payloads(bad,raw,records,trace['ownership_execution_record'],trace.get('supplementary_policy_work'))


def test_wire_zero_maximum_reset_and_rewind_match_legacy():
    for state in [CausalBeliefState(),CausalBeliefState(typed_clock=True)]:
        assert state.before_decision(0)['generation_tick']is None
        state.receive(encode_feedback(0,np.full(10,26,dtype=np.uint8)),1)
        assert state.before_decision(0xffffffff)['age']==8
        before=state.logical_counts()
        with pytest.raises(ValueError,match='rewinds'):state.before_decision(0)
        assert state.logical_counts()==before
        state.reset();assert state.before_decision(0)['generation_tick']is None
    for cache in [ReceiverCache([1.,2.]),ReceiverCache([1.,2.],typed_clock=True)]:
        packet=encode_score(0,0,0,np.zeros(10,dtype=np.int32));cache.ingest(packet,0)
        assert cache.fuse(decision_tick=0,required_current_nodes=(0,))['probability_codes'].tolist()==[26]*10
        cache.reset();cache.ingest(encode_score(0xffffffff,0,0,np.zeros(10,dtype=np.int32)),0xffffffff)
        before=cache.logical_counts()
        with pytest.raises(ValueError,match='rewinds'):cache.fuse(decision_tick=0,required_current_nodes=(0,))
        assert cache.logical_counts()==before


def test_typed_and_legacy_reject_current_future_and_duplicate_packets_atomically():
    for typed in [False,True]:
        state=CausalBeliefState(typed_clock=typed);state.before_decision(0)
        first=encode_feedback(0,np.full(10,26,dtype=np.uint8));state.receive(first,1)
        before=state.logical_counts()
        for packet,tick in [(first,2),(encode_feedback(2,np.full(10,26,dtype=np.uint8)),2),
                            (encode_feedback(3,np.full(10,26,dtype=np.uint8)),2)]:
            with pytest.raises(ValueError):state.receive(packet,tick)
            assert state.logical_counts()==before
        cache=ReceiverCache([1.,2.],typed_clock=typed)
        packet=encode_score(0,0,0,np.zeros(10,dtype=np.int32));cache.ingest(packet,0)
        before=cache.logical_counts()
        for bad,tick in [(packet,0),(encode_score(2,1,0,np.zeros(10,dtype=np.int32)),1)]:
            with pytest.raises(ValueError):cache.ingest(bad,tick)
            assert cache.logical_counts()==before


def test_new_v5_reconciles_capacity_and_traffic_without_upgrading_old_report(library):
    cheap,full=models()
    bins=((s,{n:[['100']*8 for _ in range(90)]for n in range(9)})for s in range(21))
    trace=rollout_streamed_policy(bins,cheap,full,mode='CONTEXT_ONLY',kernel_library=library,
                                observe_ownership=True,observe_finite_payloads=True)
    kwargs=dict(binding=dict(arm='CONTEXT_ONLY',seed=0,trial_id='generated_finite'),version=5)
    report=cost_report_from_rollout(trace,**kwargs);old=deepcopy(trace);old.pop('finite_payload_execution_record')
    baseline=cost_report_from_rollout(old,**kwargs);summary=report['finite_payload_summary']
    assert validate_cost_report(report)==report
    assert report['axes']['buffer_reads_writes_bytes']['value']-baseline['axes']['buffer_reads_writes_bytes']['value']==summary['additional_payload_RW_bytes']
    assert report['axes']['persistent_state_bytes']['value']-baseline['axes']['persistent_state_bytes']['value']==1
    for name in report['axes']:
        if name not in{'buffer_reads_writes_bytes','persistent_state_bytes','peak_live_buffers'}:assert report['axes'][name]==baseline['axes'][name]
    assert report['coverage']['complete']is False and baseline['coverage']['complete']is False
    forged=deepcopy(report);forged['finite_payload_execution']['receiver_clock']['capacity_bytes']=4
    with pytest.raises(ValueError):validate_cost_report(forged)


def test_finite_observation_guard_precedes_source_iteration():
    cheap,full=models();seen=[]
    def source():seen.append(True);yield 0,{}
    with pytest.raises(ValueError):rollout_streamed_policy(source(),cheap,full,mode='PRESTIMULUS_FULL',observe_finite_payloads=True)
    assert seen==[]
