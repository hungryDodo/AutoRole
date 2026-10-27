from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import audit_casas_compact_wire as runner
from audit_casas_compact_wire import cyclic,packet_stream,reconstruct
from autorole.data.casas_wire import build_history

def test_tiny_stream_roundtrip_and_central_history_reconstruction():
 on=np.zeros((3,31),np.uint16);off=on.copy();on[0,0]=2;off[1,2]=3;h=build_history(on,off);coords=np.argwhere((on>0)|(off>0));stream,offset,length=packet_stream(on,off,h,coords)
 a,b=reconstruct(on,off,stream,offset,coords)
 assert length.tolist()==[6,6] and np.array_equal(build_history(a,b)['rolling_on'],h['rolling_on']) and np.array_equal(build_history(a,b)['age_off'],h['age_off'])

def test_cyclic_k2_is_future_independent_and_population_not_actor():
 assert cyclic(0)==(0,1) and cyclic(1)==(2,3)
 on=np.zeros((2,31),np.uint16);off=on.copy();on[0,2]=1;paid=np.zeros_like(on,bool);paid[0,list(cyclic(0))]=True;paid[1,list(cyclic(1))]=True
 assert not paid[0,2] and paid[1,2]
 full=build_history(on,off);empty=build_history(np.zeros_like(on),off)
 assert full['rolling_on'][1,2]!=empty['rolling_on'][1,2]

def test_signed_fit_counts_and_vocabulary_size_without_target_access(monkeypatch):
 on=np.zeros((2,31),np.int32);off=on.copy();on[0,0]=2
 contents={'on_counts':on,'off_counts':off,'raw_counts':on+off,'scored_mask':np.array([True,False]),'vocabulary':np.array([str(i) for i in range(11)])}
 accessed=[]
 class Loaded:
  files=[*contents,'target_ids']
  def __enter__(self):return self
  def __exit__(self,*args):pass
  def __getitem__(self,key):
   accessed.append(key);assert key!='target_ids';return contents[key]
 monkeypatch.setattr(runner.np,'load',lambda *args,**kwargs:Loaded())
 result=runner.read_counters('unused',shape=(2,31))
 assert result[0].dtype==np.int32 and result[-1]==11 and 'target_ids' not in accessed

def test_fit_tamper_is_rejected_before_array_open(monkeypatch,tmp_path):
 monkeypatch.setattr(runner,'ROOT',tmp_path)
 path=tmp_path/'fit.npz';path.write_bytes(b'bound FIT bytes')
 cfg={'source':{'fit_arrays':{'path':'fit.npz','sha256':hashlib.sha256(path.read_bytes()).hexdigest()}}}
 assert runner._verify_npz(cfg)==path
 path.write_bytes(b'changed FIT bytes')
 def forbidden(*args,**kwargs):raise AssertionError('tamper reached numeric decoder')
 monkeypatch.setattr(runner.np,'load',forbidden)
 with pytest.raises(ValueError,match='FIT NPZ binding'):runner.read_counters(runner._verify_npz(cfg))

def test_population_mask_changes_statistics_only_and_current_raw_opportunity_sign():
 on=np.zeros((3,31),np.int32);off=on.copy();on[0,2]=1;off[2,0]=1
 first,arrays=runner.audit_arrays(on,off,on+off,np.array([True,True,False]),11)
 second,other=runner.audit_arrays(on,off,on+off,np.array([False,True,True]),11)
 assert not first['current_count_payload_opportunity'] and first['full_push_six_history_arrays_exact']
 assert first['stream_summaries']==second['stream_summaries'] and all(np.array_equal(arrays[k],other[k]) for k in arrays)
 on[0,2]=32;large,_=runner.audit_arrays(on,off,on+off,np.array([True,True,False]),11)
 assert large['current_count_payload_opportunity']

def test_codec_verification_checks_decoded_values(monkeypatch):
 on=np.zeros((1,31),np.uint16);off=on.copy();on[0,0]=1;h=build_history(on,off)
 monkeypatch.setattr(runner,'decode_raw',lambda blob:(0,0,99,0))
 with pytest.raises(ValueError,match='raw packet decode'):packet_stream(on,off,h,np.array([[0,0]]))

def test_conditional_witness_and_exact_nearest_rank():
 result=runner.synthetic_witness()
 assert result['paid_K2_raw_equal'] and result['full_raw_push_different'] and result['local_rolling_on']==[1,0]
 q=runner.metric([0,1,2,3],(1,2,4),'reports_per_tick')
 assert q['median']==1 and q['p95']==3 and q['caps']['2']['overflow_ticks']==1

def test_legacy_nested_and_sha_only_edges_are_authenticated(monkeypatch,tmp_path):
 monkeypatch.setattr(runner,'ROOT',tmp_path)
 artifact=tmp_path/'raw.bin';artifact.write_bytes(b'opaque legacy bytes')
 edge={'path':str(artifact),'sha256':hashlib.sha256(artifact.read_bytes()).hexdigest()}
 report=tmp_path/'source.json';report.write_text(json.dumps({'complete':True,'input_bindings':[{'report':edge,'artifacts':[dict(edge,size_bytes=artifact.stat().st_size)]}]}))
 item={'path':str(report),'sha256':hashlib.sha256(report.read_bytes()).hexdigest()}
 found,bindings=runner.authenticate_legacy_reports({'source':item})
 assert found['source']['complete'] and len(bindings)==2
 artifact.write_bytes(b'changed legacy bytes')
 with pytest.raises(ValueError,match='cached evidence SHA'):runner.authenticate_legacy_reports({'source':item})

def test_legacy_stated_size_mismatch_is_not_inferred_away(monkeypatch,tmp_path):
 monkeypatch.setattr(runner,'ROOT',tmp_path)
 report=tmp_path/'source.json';report.write_text(json.dumps({'complete':True}))
 item={'path':str(report),'sha256':hashlib.sha256(report.read_bytes()).hexdigest(),'size_bytes':report.stat().st_size+1}
 with pytest.raises(ValueError,match='stated size'):runner.authenticate_legacy_reports({'source':item})
