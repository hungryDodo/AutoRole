import importlib.util
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/data'))
spec=importlib.util.spec_from_file_location('paid_runner',ROOT/'scripts/data/evaluate_dipco_paid_timeline.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


def row(identity,quota,delay,profile,policy,f1,cost=100,channel='posterior_f32'):
    return dict(id=identity,quota=quota,delay=list(delay),profile=profile,channel=channel,policy=policy,
                quality={'macroF1':f1},cost={key:cost for key in runner.DIMS})


def population():
    rows=[]
    for quota,delay in product((1,2),product((0,1),repeat=3)):
        prefix=f'{quota}{delay}'
        rows.extend([row(prefix+'candidate',quota,delay,'band_int8','history_confidence',.6),
                     row(prefix+'cut',quota,delay,'band_int8','value_cut',.5),
                     row(prefix+'static',quota,delay,'band_float','static',.5)])
    return rows


def test_frozen_roster_has_all_static_formats_and_only_legal_dynamic_channels():
    assert len(list(runner.policy_specs(1)))==53
    assert len(list(runner.policy_specs(2)))==53
    assert len(list(runner.policy_specs(3)))==15
    for quota in (1,2):
        dynamic=[r for r in runner.policy_specs(quota) if r[2]!='static']
        assert len(dynamic)==8 and all(r[1]!='hard_class' for r in dynamic)
        assert any(r[0]=='cheap_old_float' and r[1]=='rawfeature_f32' for r in dynamic)


def test_every_delay_required_and_hindsight_cheap_envelope_is_strong():
    rows=population();assert runner.summarize(rows)['opportunity_gate']
    rows.append(row('strongcheap',1,(0,0,0),'cheap_old_float','history_confidence',.59,cost=200,channel='rawfeature_f32'))
    result=runner.summarize(rows)
    assert result['all_eight_delay_vectors_pass_by_quota']=={'1':False,'2':False}
    assert not result['opportunity_gate']
    first=next(r for r in result['checks'] if r['quota']==1 and r['delay']==[0,0,0])
    assert first['hindsight_envelope_id']=='strongcheap' and first['gain_over_hindsight_envelope']<.03


def test_all_node_cheap_dominance_is_checked_beyond_query_quota():
    rows=population();control=row('allcheap',3,(0,0,0),'cheap_old_float','static',.7,cost=1)
    control['cost']['logical_waveform_samples_processed']=300
    rows.append(control)
    result=runner.summarize(rows)
    first=next(r for r in result['checks'] if r['quota']==1 and r['delay']==[0,0,0])
    assert first['envelope_macroF1']==.5 and not first['dominator_ids_including_all_node_references']
    assert 'allcheap' in first['nonquota_dominator_ids_including_all_node_references']
    assert not result['opportunity_gate']
    assert result['all_node_cheap_rows'][0]['id']=='allcheap'


def test_costs_charge_frontend_pending_jobs_and_dynamic_control():
    trace={'cost':{'selected_windows':360,'unique_reports_delivered_by_lastdeadline':358,'pending_reports_at_end':2,
                   'membership_state_changes':14,'membership_mask_change_epochs':7},'cache_source_tick':np.zeros((180,3),dtype=np.int16)}
    meta=dict(raw_dimensions=32,head_dimensions=32,int8_head=True,RBF=False,payload_bytes_per_report=15)
    paid=runner.cost_accounting(trace,meta,'posterior_f32','history_confidence',180)
    cut=runner.cost_accounting(trace,meta,'posterior_f32','value_cut',180)
    assert paid['logical_waveform_samples_processed']==5760000
    assert paid['approximate_FFT_scalar_operations']==403200000
    assert paid['integer_head_MACs']==34560 and paid['float_head_MACs']==0
    assert paid['uplink_TX_RX_bytes']==10800 and paid['control_TX_RX_bytes']==84
    assert cut['control_TX_RX_bytes']==0 and cut['online_selector_evaluations']==0
    raw=runner.cost_accounting(trace,dict(meta,payload_bytes_per_report=131),'rawfeature_f32','static',180)
    assert raw['central_classifier_jobs_reserved']==360 and raw['on_node_classifier_jobs']==0
    assert raw['control_TX_RX_bytes']==0 and raw['uplink_TX_RX_bytes']==94320
    hard=runner.cost_accounting(trace,dict(meta,payload_bytes_per_report=4),'hard_class','static',180)
    assert hard['special_function_calls']==cut['special_function_calls']
    assert hard['abstract_scalar_work_proxy']==cut['abstract_scalar_work_proxy']+2*360


def test_source_authentication_failure_precedes_every_array_read(monkeypatch):
    monkeypatch.setattr(runner,'repository_state',lambda root:('fake',''))
    monkeypatch.setattr(runner,'committed_bytes',lambda *args:runner.CONFIG.read_bytes())
    def reject(*args):raise ValueError('corrupt source graph')
    monkeypatch.setattr(runner.sources,'authenticate_reports',reject)
    monkeypatch.setattr(np,'load',lambda *args,**kwargs:pytest.fail('array before authentication'))
    with pytest.raises(ValueError,match='corrupt source graph'):runner.load()


def test_same_argmax_with_wrong_INT8_confidence_is_rejected():
    raw=np.zeros((1,3,2));acc=np.tile([5,0,0],(3,1)).astype(np.int32)
    def wrong_temperature(features):return np.tile([.6,.2,.2],(len(features),1)).astype(np.float32)
    wrong_temperature.integer_accumulators=lambda features:acc.copy()
    reference=dict(accumulators=acc,predictions=np.zeros((1,3),dtype=np.int64),input_scale=.1,weight_scale=.1)
    assert np.all(wrong_temperature(raw.reshape(3,2)).argmax(1)==0)
    with pytest.raises(ValueError,match='posterior confidences exact'):runner.verify_native(wrong_temperature,raw,reference)


def test_nominal_target_disagreement_stops_before_features_or_inference(monkeypatch,tmp_path):
    class Labels:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def __getitem__(self,key):
            value=np.zeros((360 if key=='S02_targets' else 180,3),dtype=np.int16)
            if key=='S04_targets':value[0,2]=1
            return value
    monkeypatch.setattr(np,'load',lambda *args,**kwargs:Labels())
    monkeypatch.setattr(runner.old,'_features',lambda *args:pytest.fail('feature read before nominal target agreement'))
    with pytest.raises(ValueError,match='nominal common target'):runner.prepare({},tmp_path,{})
