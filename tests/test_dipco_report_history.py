from __future__ import annotations
import json
import hashlib
import numpy as np
import pytest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import check_dipco_report_history as runner
from check_dipco_report_history import baseline_gate,train_prefix_inputs

def test_prefix_builder_never_reads_tail_values():
 y=np.tile(np.arange(3),120).astype(np.int64);h=np.zeros((360,3),np.int64)
 x,q=train_prefix_inputs(h,y,'history');poison=h.copy();poison[180:]=2
 yp=y.copy();yp[180:]=2;xp,qp=train_prefix_inputs(poison,yp,'history')
 assert x.shape==(5760,30) and np.array_equal(x,xp) and np.array_equal(q,qp)

def test_value_cut_retains_case_roster_but_removes_previous_values():
 y=np.tile(np.arange(3),120).astype(np.int64);h=np.zeros((360,3),np.int64);h[:180]=np.arange(540).reshape(180,3)%3
 full,_=train_prefix_inputs(h,y,'history');cut,_=train_prefix_inputs(h,y,'previous_value_cut')
 cols=[3,4,5,13,14,15,23,24,25]
 assert full.shape==cut.shape==(5760,30) and not cut[:,cols].any() and np.array_equal(full[:,[i for i in range(30) if i not in cols]],cut[:,[i for i in range(30) if i not in cols]])

def test_gate_requires_both_families_gain_and_nll():
 good={'band_linear':{'mean_history_macroF1':.5,'mean_previous_value_cut_macroF1':.48,'mean_history_NLL_nats':1.,'mean_previous_value_cut_NLL_nats':1.},'cheap_rbf':{'mean_history_macroF1':.4,'mean_previous_value_cut_macroF1':.38,'mean_history_NLL_nats':1.,'mean_previous_value_cut_NLL_nats':1.}}
 assert baseline_gate(good)
 bad={**good,'cheap_rbf':{**good['cheap_rbf'],'mean_history_NLL_nats':1.1}}
 assert not baseline_gate(bad) and not baseline_gate({'band_linear':good['band_linear']})

def test_failed_fit_is_retained_and_blocks_tail_stage(monkeypatch,tmp_path):
 y=np.tile(np.arange(3),120).astype(np.int64); hard=np.zeros((360,3),np.int64)
 monkeypatch.setattr(runner,'labels',lambda _:y)
 monkeypatch.setattr(runner,'hard',lambda _,__:hard)
 def failed(*args,**kwargs):
  return {'theta':np.zeros((31,3)),'mean':np.zeros(30),'std':np.ones(30),'class_weights':np.ones(3),'success':False,'gap_upper_bound':2e-6,'gradient_norm':1.,'final_objective':1.,'trace':[{'loss':1.,'gradient_norm':1.}],'cost':{},'initial_objective':1.,'nit':1,'nfev':1,'njev':1,'total_calls_including_final':2,'message':'fixed synthetic failure','status':1}
 monkeypatch.setattr(runner,'fit_convex',failed)
 _,rows=runner.fit({},tmp_path)
 assert len(list(tmp_path.glob('*.npz')))==4
 assert not any(x['optimization_certified'] for x in rows)
 assert json.loads((tmp_path/'fit_diagnostics.json').read_text())['models'][0]['success'] is False
 assert len(list(tmp_path.glob('*_diagnostic.json')))==4

@pytest.mark.parametrize('problem',['flag_only','large_gap','missing_model'])
def test_certificate_or_roster_failure_precedes_any_numeric_read(monkeypatch,tmp_path,problem):
 v={'commit':'a'*40,'config_sha256':'b'*64,'module_sha256':{}}
 rows=[{'family':f,'arm':a,'success':True,'optimization_certified':True,'gap_upper_bound':1e-8,'training_rows':5760,'unique_target_ticks':180} for f in runner.F for a in runner.A]
 if problem=='flag_only':rows[0]['success']=False
 if problem=='large_gap':rows[0]['gap_upper_bound']=2e-6
 if problem=='missing_model':rows.pop()
 report={'stage':'fit','complete':True,'provenance':v,'models':rows}
 def forbidden(*args,**kwargs):raise AssertionError('numeric inputs read before fit checks')
 monkeypatch.setattr(runner,'labels',forbidden);monkeypatch.setattr(runner,'hard',forbidden);monkeypatch.setattr(runner,'report_history_features',forbidden)
 with pytest.raises(ValueError,match='fit (certificate|roster)'):runner.evaluate({}, {},report,tmp_path,v)

def test_fit_result_and_artifact_identity_before_model_loading(monkeypatch,tmp_path):
 monkeypatch.setattr(runner,'ROOT',tmp_path);monkeypatch.setattr(runner,'BASE',tmp_path)
 folder=tmp_path/'fit';folder.mkdir();artifact=folder/'model.npz';artifact.write_bytes(b'frozen model payload')
 identity={'path':str(artifact),'size_bytes':artifact.stat().st_size,'sha256':hashlib.sha256(artifact.read_bytes()).hexdigest()}
 v={'commit':'a'*40,'config_sha256':'b'*64,'module_sha256':{}}
 rows=[{'family':f,'arm':a,'success':True,'optimization_certified':True,'gap_upper_bound':1e-8,'training_rows':5760,'unique_target_ticks':180,'artifact':identity} for f in runner.F for a in runner.A]
 result={'stage':'fit','complete':True,'provenance':v,'models':rows,'artifacts':[identity]}
 path=folder/'result.json';path.write_text(json.dumps(result));expected=hashlib.sha256(path.read_bytes()).hexdigest()
 assert runner.authenticate_fit(expected,v)[0]['complete']
 with pytest.raises(ValueError,match='fit SHA'):runner.authenticate_fit('0'*64,v)
 artifact.write_bytes(b'corrupted model data')
 with pytest.raises(ValueError,match='fit artifact'):runner.authenticate_fit(expected,v)
