import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'data'))
import evaluate_sensorscope_processing as e

def cfg():
 ids=list(range(21));return {'quality':{'bins_per_calendar_day':144,'minimum_joint_bins_per_day':116},'source':{'station_ids':ids,'fit_dates':['f']*7,'development_dates':['d']*7},'gate':{'mean_improvement_fraction_atleast':.1,'numeric_tolerance_celsius':1e-12}}
def test_matrix_all_controls_costs_and_compiled_parity():
 c=cfg(); ids=c['source']['station_ids'];x=np.tile(np.arange(21,dtype=float),(2016,1));x[1008:,0]=0; raw=np.ones_like(x,int)
 out,tr=e.evaluate_matrix({'means':x,'raw_counts':raw,'station_ids':np.array(ids),'dates':np.array(c['source']['fit_dates']+c['source']['development_dates']),'fit_bins':np.array(1008)},c)
 assert len(out['static_pairs'])==210 and len(out['static_singletons'])==21 and out['compiled_trace_and_cost_parity']
 assert all(v['costs']['query_events']==2016 for v in out['profiles'].values()) and out['executed_development_bins']==1008
def test_qc_rejects_before_replay(monkeypatch):
 c=cfg();x=np.zeros((2016,21));x[:30,0]=np.nan
 monkeypatch.setattr(e, 'fit_history', lambda *_: pytest.fail('QC failure reached fit'))
 monkeypatch.setattr(e, 'replay_policy', lambda *_args, **_kwargs: pytest.fail('QC failure reached replay'))
 with np.testing.assert_raises_regex(ValueError,'quality gate'):e.evaluate_matrix({'means':x,'raw_counts':np.ones_like(x,int),'station_ids':np.arange(21),'dates':np.array(c['source']['fit_dates']+c['source']['development_dates']),'fit_bins':np.array(1008)},c)

def test_current_readout_causal_selection_and_unscored_costs():
 c=cfg(); c['quality'].update(bins_per_calendar_day=4, minimum_joint_bins_per_day=3)
 c['source'].update(fit_dates=['fit'], development_dates=['dev'])
 x=np.tile(np.arange(21,dtype=float)+10,(8,1)); raw=np.ones_like(x,int)
 # Current hidden cold node cannot change the first choice; its low value is
 # nevertheless evaluator truth. Missing node 20 makes row 6 unscored only.
 x[4,2]=-5; x[5,0]=12; x[5,1]=-2; x[6,20]=np.nan
 raw[6,:]=7
 data={'means':x,'raw_counts':raw,'station_ids':np.arange(21),
       'dates':np.array(['fit','dev']),'fit_bins':np.array(4)}
 out,tr=e.evaluate_matrix(data,c)
 np.testing.assert_array_equal(tr['greedy_cache_min2___actions'][0],[0,1])
 assert tr['greedy_cache_min2___predictions'][0]==10
 assert tr['greedy_cache_min2___predictions'][1]==-2
 assert out['profiles']['greedy_cache_min2']['metrics']['mean_missed_minimum_celsius']==5
 assert out['profiles']['greedy_cache_min2']['costs']['raw_record_processing_events']==20
 assert out['profiles']['greedy_cache_min2']['combined_fit_and_online_record_events']==104
 assert out['scored_development_bins']==3 and out['executed_development_bins']==4
 # Neither scoring mask nor contemporaneous unselected data reaches selection.
 other=dict(data); other['means']=x.copy(); other['means'][4,2]=-9
 _,changed=e.evaluate_matrix(other,c)
 np.testing.assert_array_equal(changed['greedy_cache_min2___actions'],tr['greedy_cache_min2___actions'])
 np.testing.assert_allclose(changed['greedy_cache_min2___predictions'],tr['greedy_cache_min2___predictions'])

def test_stage_failed_quality_does_not_load_matrix_or_fit(tmp_path,monkeypatch):
 prep=e.preparation; prepared=tmp_path/'prepared'; prepared.mkdir()
 (prepared/'result.json').write_text('{}')
 out=tmp_path/'evaluation'; provenance={'commit':'synthetic'}
 monkeypatch.setattr(prep,'stage_output',lambda *_args,**_kwargs:out)
 monkeypatch.setattr(prep,'resources',lambda:{'synthetic':True})
 monkeypatch.setattr(prep,'fixed_success',lambda _stage:({'provenance':provenance,'task_eligible':False},prepared))
 monkeypatch.setattr(np,'load',lambda *_args,**_kwargs:pytest.fail('failed QC loaded matrix'))
 monkeypatch.setattr(e,'evaluate_matrix',lambda *_:pytest.fail('failed QC evaluated policies'))
 result=e.evaluate_stage({},provenance,out)
 assert result['complete'] and not result['policy_scores_computed']
 assert result['status']=='QUALITY_GATE_FAILED_NO_POLICY_RUN'
 assert not (out/'trajectories.npz').exists()

def test_stage_npz_tamper_rejected_before_policy(tmp_path,monkeypatch):
 prep=e.preparation; prepared=tmp_path/'prepared'; prepared.mkdir()
 (prepared/'result.json').write_text('{}'); (prepared/'prepared.npz').write_bytes(b'corrupt')
 out=tmp_path/'evaluation'; provenance={'commit':'synthetic'}
 monkeypatch.setattr(prep,'stage_output',lambda *_args,**_kwargs:out)
 monkeypatch.setattr(prep,'resources',lambda:{'synthetic':True})
 monkeypatch.setattr(prep,'fixed_success',lambda _stage:({'provenance':provenance,'task_eligible':True,'artifacts':[
  {'path':'prepared.npz','size_bytes':7,'sha256':'wrong'}]},prepared))
 monkeypatch.setattr(e,'evaluate_matrix',lambda *_:pytest.fail('unverified matrix evaluated'))
 result=e.evaluate_stage({},provenance,out)
 assert not result['complete'] and 'matrix SHA/size' in result['terminal_error']
