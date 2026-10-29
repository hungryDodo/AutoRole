"""Source-free temporal and information checks for the paid output task."""
from autorole.data import frontend_grants as grants
from autorole.data import delivered_inference as task
import numpy as np
import pytest


def replay_module():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/data/replay_delivered_inference.py'
    spec=importlib.util.spec_from_file_location('delivered_replay',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def declared_case(index):
    from pathlib import Path
    import yaml
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/tasks/delivered_inference_task_spec_v1.yaml').read_text())
    return cfg['implementation_metadata']['fixed_sourcefree_cases'][index]


def primary_module():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/data/audit_delivered_inference.py'
    spec=importlib.util.spec_from_file_location('delivered_primary',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def verifier_module():
    import importlib.util
    from pathlib import Path
    import sys
    path=Path(__file__).resolve().parents[1]/'scripts/data/verify_delivered_inference.py'
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('delivered_verify',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def golden():
    case=dict(nodes=3,tokens=1,ticks=4,delay=0,copies=1,transfers=[])
    cheap=np.tile(np.asarray([51,102,204],np.uint8),(4,1))
    full=np.tile(np.asarray([153,230,26],np.uint8),(4,1))
    return case,cheap,full


def test_three_unit_ring_supports_the_declared_delivered_task():
    case=dict(nodes=3,tokens=1,ticks=8,delay=1,copies=1,transfers=[(4,0,0,1)])
    report=grants.simulate(case)
    assert grants.neighbors(0,3)==(1,2)
    assert report['trace'][4]['owners']==[None]
    assert report['trace'][5]['owners']==[1]
    assert report['costs']['permitted_frontend_node_windows']==7
    assert report['costs']['request_TX_bytes']==336
    assert report['costs']['reserved_RX_bytes']==346


def test_full_fixture_access_is_gated_by_actual_permission():
    case,cheap,full=golden()
    class Guard:
        shape=full.shape
        dtype=full.dtype
        accesses=[]
        def __array__(self,*a,**k):
            raise AssertionError('unacquired full table must not be materialized')
        def __getitem__(self,key):
            c,node=key
            assert node==0,'unpermitted full output read'
            self.accesses.append(key)
            return full[c,node]
    guarded=Guard()
    task.simulate(case,cheap,guarded)
    assert guarded.accesses==[(c,0) for c in range(4)]


def test_hand_computed_delivery_readout_and_terminal_costs():
    case,cheap,full=golden();r=task.simulate(case,cheap,full)
    assert r['readouts']==[dict(boundary=b,probability_numerator=(816 if b==1 else 918),probability_denominator=1530) for b in range(1,5)]
    assert r['boundaries'][0]['cache']==[None,None,None]
    assert r['boundaries'][1]['cache']==[[0,4,1,153],None,None]
    costs=r['costs']
    for k,v in dict(cheap_node_windows=12,full_node_windows=4,control_reserved_TX_bytes=144,control_reserved_RX_bytes=144,
                    output_reserved_TX_bytes=64,output_reserved_RX_bytes=64,output_TX_by_deadline_bytes=64,
                    output_RX_by_deadline_bytes=48,output_pending_TX_bytes=0,output_pending_RX_bytes=16,
                    reserved_TX_bytes=208,reserved_RX_bytes=208,output_local_frames=8,output_wire_frames=8,output_reserved_hops=8).items():
        assert costs[k]==v,k
    assert len(r['readouts'])==4 and len(r['pending_frames'])==len(r['drain_arrivals'])==2
    assert r['final_drain_cache'][1:]==[[3,3,4,102],[3,3,4,204]]


@pytest.mark.parametrize('blob,boundary',[
    (bytes([5,1,0,0,0,1,0,100]),2),
    (bytes([3,1,2,0,0,1,0,100]),2),
    (bytes([3,3,0,0,0,1,0,100]),2),
    (task.output(1,3,4,100),3),
])
def test_malformed_or_unavailable_output_rejected(blob,boundary):
    with pytest.raises(ValueError):task.accept_output([None]*3,blob,boundary,3)


def test_same_version_conflict_rejected_stale_and_duplicate_ignored():
    cache=[None]*3
    assert task.accept_output(cache,task.output(1,1,2,160,full=True),3,3)
    assert not task.accept_output(cache,task.output(1,1,2,160,full=True),3,3)
    assert not task.accept_output(cache,task.output(1,1,2,100),3,3)
    assert not task.accept_output(cache,task.output(1,0,1,200,full=True),3,3)
    with pytest.raises(ValueError):task.accept_output(cache,task.output(1,1,2,159,full=True),3,3)
    assert cache[1]==[1,4,2,160]


def test_independent_replay_includes_complete_contract_fields():
    case,cheap,full=golden();r=replay_module().expected(case,cheap,full)
    assert 'costs' in r['controls'],'control costs missing from replay'
    assert r['boundaries'][1]['probability_numerator']==816
    assert r['boundaries'][1]['probability_denominator']==1530
    assert all(set(a)=={'frame_id','arrival_tick','accepted'} for a in r['arrivals'])
    expected_cost_fields={'control_reserved_TX_bytes','control_reserved_RX_bytes','output_reserved_TX_bytes','output_reserved_RX_bytes',
        'output_TX_by_deadline_bytes','output_RX_by_deadline_bytes','output_pending_TX_bytes','output_pending_RX_bytes',
        'reserved_TX_bytes','reserved_RX_bytes','cheap_node_windows','full_node_windows','output_local_frames','output_wire_frames','output_reserved_hops','scope'}
    assert set(r['costs'])==expected_cost_fields


def test_remote_output_cannot_arrive_before_its_paid_hops():
    blob=task.output(2,3,4,100)
    with pytest.raises(ValueError):task.accept_output([None]*4,blob,5,4)
    cache=[None]*4
    assert task.accept_output(cache,blob,6,4)  # two hops, emission at4.


def test_logical_drain_time_is_not_a_uint16_wire_field():
    cache=[None]*3
    assert task.accept_output(cache,task.output(1,65531,65532,100),131065,3)


@pytest.mark.parametrize('index',range(5))
def test_all_frozen_fixture_streams_caches_and_costs_match_independent_replay(index):
    case=declared_case(index);cheap,full,_=primary_module().fixture(case)
    assert task.simulate(case,cheap,full)==replay_module().expected(case,cheap,full)


def test_suffix_and_unpermitted_full_poison_do_not_change_paid_prefix():
    case=declared_case(4);cheap,full,_=primary_module().fixture(case)
    baseline=task.simulate(case,cheap,full);original_cheap=cheap.copy();original_full=full.copy()
    future_cheap=cheap.copy();future_full=full.copy();future_cheap[6:]^=np.uint8(255);future_full[6:]^=np.uint8(255)
    changed=task.simulate(case,future_cheap,future_full)
    assert baseline['boundaries'][:7]==changed['boundaries'][:7]
    assert [f for f in baseline['frames'] if f['source_window']<6]==[f for f in changed['frames'] if f['source_window']<6]
    hidden=full.copy()
    for row in baseline['controls']['trace']:
        for node in range(case['nodes']):
            if node not in row['permitted_nodes']:hidden[row['tick'],node]^=np.uint8(255)
    assert task.simulate(case,cheap,hidden)==baseline
    assert np.array_equal(cheap,original_cheap) and np.array_equal(full,original_full)


@pytest.mark.parametrize('index,b,tid,dst,full_counts,extra_TX',[(1,4,0,1,(8,8),42),(2,4,0,1,(8,7),34),(4,8,1,1,(22,18),None)])
def test_paired_future_task_consequences_include_handover_and_colocation(index,b,tid,dst,full_counts,extra_TX):
    case=declared_case(index);module=primary_module();cheap,full,labels=module.fixture(case)
    pair=module.counterfactual(case,cheap,full,labels,b,tid,dst)
    assert pair['score_boundaries']==list(range(b+1,b+5))
    assert pair['keep']['boundaries'][:b+1]==pair['transfer']['boundaries'][:b+1]
    assert (pair['keep']['costs']['full_node_windows'],pair['transfer']['costs']['full_node_windows'])==full_counts
    assert pair['keep_evaluation']['readout_count']==pair['transfer_evaluation']['readout_count']==4
    if extra_TX is not None:
        assert pair['transfer']['costs']['reserved_TX_bytes']-pair['keep']['costs']['reserved_TX_bytes']==extra_TX
    for action in ('keep','transfer'):
        expected=replay_module().expected(pair[action+'_case'],cheap[:b+4],full[:b+4])
        assert pair[action]==expected


def test_readout_labels_are_separate_and_fractional_labels_rejected():
    case,cheap,full=golden();result=task.simulate(case,cheap,full);module=primary_module()
    zero=module.evaluate(result['readouts'],np.zeros(4,np.uint8));one=module.evaluate(result['readouts'],np.ones(4,np.uint8))
    assert zero['NLL_total_nats']!=one['NLL_total_nats']
    with pytest.raises(ValueError):module.evaluate(result['readouts'],np.full(4,.5))


def test_replay_refuses_omitted_or_changed_evidence_before_decoding(tmp_path):
    from autorole.utils.provenance import file_evidence
    module=verifier_module();path=tmp_path/'canonical.bin';path.write_bytes(b'expected bytes')
    record=file_evidence(path)
    module.require_bindings([record],[path],'test')
    with pytest.raises(ValueError,match='mandatory paths'):module.require_bindings([],[path],'test')
    path.write_bytes(b'changed bytes!')
    with pytest.raises(ValueError,match='changed'):module.require_bindings([record],[path],'test')


def test_independent_comparison_rejects_forged_cost_readout_and_numeric_type():
    import copy
    case,cheap,full=golden();expected=replay_module().expected(case,cheap,full);module=verifier_module()
    actual=module.encode(task.simulate(case,cheap,full));module.exact_simulation(actual,expected)
    cost=copy.deepcopy(actual);cost['costs']['reserved_TX_bytes']-=8
    with pytest.raises(ValueError,match='complete simulation'):module.exact_simulation(cost,expected)
    readout=copy.deepcopy(actual);readout['readouts'][0]['probability_numerator']+=1
    with pytest.raises(ValueError,match='complete simulation'):module.exact_simulation(readout,expected)
    integer_type=copy.deepcopy(actual);integer_type['frames'][0]['source_window']=False
    with pytest.raises(ValueError,match='complete simulation'):module.exact_simulation(integer_type,expected)
