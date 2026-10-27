import importlib.util
import json
from pathlib import Path
import sys
import pytest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts/data')); SPEC=importlib.util.spec_from_file_location('common',ROOT/'scripts/data/run_casas_common_receiver.py'); common=importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(common)

def test_summary_rejects_before_labels_when_parent_is_incomplete(monkeypatch,tmp_path):
 p=tmp_path/'outputs/p1r_activity/casas_queue_ring_v1/summary/result.json'; p.parent.mkdir(parents=True); p.write_text(json.dumps({'schema':'autorole.casas.queue-ring-summary.v1','complete':False,'qualified':False}))
 monkeypatch.setattr(common,'ROOT',tmp_path)
 with pytest.raises(ValueError,match='unqualified'): common.summary()

def test_evaluate_rejects_incomplete_fit_before_labels(monkeypatch,tmp_path):
 base=tmp_path/'out'; (base/'fit').mkdir(parents=True); (base/'fit/result.json').write_text(json.dumps({'complete':False}))
 monkeypatch.setattr(common,'BASE',base); monkeypatch.setattr(common,'model_path',lambda:base/'fit/model.json')
 with pytest.raises(ValueError,match='missing|uncertified'): common.evaluate({},tmp_path,[],'fifo')

def test_changed_fit_module_manifest_rejects_before_label_read(monkeypatch,tmp_path):
 base=tmp_path/'out'; (base/'fit').mkdir(parents=True); model=base/'fit/model.json'; model.write_text('{}')
 (base/'fit/result.json').write_text(json.dumps({'complete':True,'success':True,'gap_upper_bound':0.,'model_sha256':common.sha(model),'provenance':{'config_sha256':common.sha(common.CONFIG),'module_sha256':{'changed':'hash'}}}))
 monkeypatch.setattr(common,'BASE',base); monkeypatch.setattr(common,'model_path',lambda:model); monkeypatch.setattr(common,'module_now',lambda:{'current':'hash'}); monkeypatch.setattr(common,'labels',lambda *a:pytest.fail('labels opened'))
 with pytest.raises(ValueError,match='uncertified'): common.evaluate({},tmp_path,[],'fifo')

def test_summary_keeps_paired_day_direction(monkeypatch,tmp_path):
 base=tmp_path/'out'; (base/'fit').mkdir(parents=True); (base/'fit/model.json').write_text('{}')
 for policy,score in (('fifo',.4),('lifo',.43)):
  folder=base/('evaluate_'+policy); folder.mkdir(); days=[{'macroF1':score} for _ in range(4)]
  (folder/'result.json').write_text(json.dumps({'complete':True,'model_sha256':common.sha(base/'fit/model.json'),'metrics':{'macroF1':score,'NLL_nats_per_onset':1.0},'days':days}))
 monkeypatch.setattr(common,'BASE',base)
 for policy in ('fifo','lifo'):
  p=tmp_path/'old'/('assess_'+policy);p.mkdir(parents=True);(p/'result.json').write_text(json.dumps({'metrics':{'macroF1':.3}}))
 monkeypatch.setattr(common.pilot,'BASE',tmp_path/'old')
 result=common.summarize({},tmp_path,[])
 assert result['LIFO_minus_FIFO']['positive_days']==4 and result['LIFO_minus_FIFO']['macroF1']>.02

def test_private_npz_interval_only_materializes_requested_numeric_rows(tmp_path,monkeypatch):
 path=tmp_path/'labels.npz';y=np.arange(120960,dtype=np.int32);mask=np.arange(120960)%3==0
 np.savez_compressed(path,target_ids=y,scored_mask=mask)
 monkeypatch.setattr(common.np,'load',lambda *a,**k:pytest.fail('whole NPZ array materialized'))
 assert np.array_equal(common.private_interval(path,'target_ids',0,86400),y[:86400])
 assert np.array_equal(common.private_interval(path,'scored_mask',86400,120960),mask[86400:])
