"""Source-free regression checks for the independent DSADS replay guards."""
from __future__ import annotations
import argparse
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'/'data'))
import replay_dsads_perception as replay
import run_dsads_perception as producer
from autorole.data.dsads_window import features
from autorole.utils.provenance import file_evidence

def test_quant_uses_true_small_weight_scale() -> None:
 theta=np.zeros((3,19)); theta[0,0]=.5
 _,_,_,_,scale,_=replay.quant(theta,np.zeros((2,2)))
 assert scale==.5/127

def test_spoofed_cacc_cannot_pass(tmp_path: Path) -> None:
 expected=np.array([[1,2]],dtype=np.int32)
 path=tmp_path/'cacc.bin'; path.write_bytes(np.array([[1,3]],dtype='<i4').tobytes())
 with pytest.raises(ValueError,match='every accumulator'):
  replay.cacc(path,expected)

def test_score_rejects_invalid_probability_simplex() -> None:
 with pytest.raises(ValueError,match='probability simplex'):
  replay.score(np.array([0]),np.zeros((1,19)),np.array(['trial']))

def test_standardize_rejects_invalid_scaler() -> None:
 with pytest.raises(ValueError,match='valid scaler'):
  replay.standardize(np.zeros((1,2)),np.zeros(2),np.array([1.,0.]))

def test_quant_rejects_nonfinite_bias() -> None:
 theta=np.zeros((3,19)); theta[-1,0]=np.inf
 with pytest.raises(ValueError,match='finite theta'):
  replay.quant(theta,np.zeros((1,2)))

def test_reserved_path_spoof_fails_before_member_read(tmp_path,monkeypatch):
 called=[]
 monkeypatch.setattr(zipfile.ZipFile,'read',lambda *a,**k:called.append(a))
 archive=tmp_path/'empty.zip'
 with zipfile.ZipFile(archive,'w'): pass
 bad=dict(path='data/a01/p6/s01.txt',subject=1,activity=1,slice=1)
 with pytest.raises(ValueError,match='whitelist before open'): replay.raw_decode(archive,[bad])
 assert called==[]

def test_frontend_independent_reductions_are_tolerance_qualified():
 rng=np.random.default_rng(647)
 raw=rng.normal(size=(114,125,3,9)).astype(np.float64)
 raw[0,:,0,:]=125.3
 for profile in ('cheap','full'):
  independent=replay.feature(raw,profile)
  actual=np.asarray([features(v[:,u],profile=profile)[profile] for v in raw for u in range(3)])
  replay.compare_arrays({'X':independent},{'X':actual},['X'],'frontend',float_keys=['X'])
  damaged=actual.copy(); damaged[1,0]+=.001
  with pytest.raises(ValueError,match='frontend X'):
   replay.compare_arrays({'X':independent},{'X':damaged},['X'],'frontend',float_keys=['X'])

def test_fivefold_decision_uses_int8_and_correct_f1_loss():
 reports={}
 for s in range(1,6):
  for profile in ('cheap','full'):
   # Float scores deliberately imply the opposite decision.
   metrics={'int8':dict(trial_NLL_nats=1.1 if profile=='cheap' else 1.,macroF1=.49 if profile=='cheap' else .5),
            'float':dict(trial_NLL_nats=3.,macroF1=0.)}
   reports[profile,s]=dict(metrics={'ASSESS':metrics},int8_guard={'passed':True})
 _,summary,flags=replay.aggregate(reports)
 assert all(flags.values()) and summary['macroF1_loss_mean']==pytest.approx(-.01)
 reports['cheap',5]['metrics']['ASSESS']['int8']['macroF1']=1.
 assert replay.aggregate(reports)[2]['macroF1_mean_loss'] is False
 del reports['full',5]
 with pytest.raises(ValueError,match='exact ten folds'): replay.aggregate(reports)

def test_missing_binding_and_cli_failure_are_rejected(tmp_path,monkeypatch):
 config=tmp_path/'config';config.write_text('synthetic')
 monkeypatch.setattr(replay,'CONFIG',config);monkeypatch.setattr(replay,'instrument_paths',lambda:[config])
 report=tmp_path/'result.json'
 report.write_text(json.dumps(dict(complete=True,stage='prepare',config={'sha256':replay.digest(config)},artifacts=[])))
 with pytest.raises(ValueError,match='binding list'): replay.authenticated_result(report,'prepare')
 monkeypatch.setattr(replay,'prepare',lambda a:dict(stage='prepare',complete=False,all_required_proofs_complete=False))
 assert replay.main(['--base',str(tmp_path),'prepare','1'])==1

def retain_producer(stage,out,payload):
 """Use the real stage functions and retained artifact schema on fake source bytes."""
 report=dict(complete=True,stage=stage,config=file_evidence(producer.CONFIG),**payload)
 report['artifacts']=[file_evidence(p) for p in sorted(out.iterdir()) if p.is_file()]
 (out/'result.json').write_text(json.dumps(producer.plain(report),sort_keys=True))
 return report

def test_complete_sourcefree_pipeline_authenticates_costs_and_artifacts(tmp_path,monkeypatch):
 """All 5 prepares, 10 zero-data heads/C runs and independent stages; no native data.

 Protocol admission is replaced with a declared synthetic source identity; all
 retained-file, split, math, C, cost and downstream authentication logic is real.
 """
 import yaml
 base=tmp_path/'run'; archive=tmp_path/'synthetic.zip'; roster=[]
 line=','.join(['0']*45)+'\n'; member=(line*125).encode()
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
  for s in range(1,6):
   for a in range(1,20):
    for sl in (1,11,21,31,41,51):
     path=f'data/a{a:02d}/p{s}/s{sl:02d}.txt';z.writestr(path,member)
     roster.append(dict(path=path,subject=s,activity=a,slice=sl))
 cfg=yaml.safe_load(producer.CONFIG.read_text()); cfg['source'].update(archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=replay.digest(archive))
 config=tmp_path/'config.yaml';config.write_text(yaml.safe_dump(cfg));cfg['_sha256']=replay.digest(config)
 parent=tmp_path/'parent.json';parent.write_text(json.dumps(dict(complete=True,reserved_subjects_6to8_closed=True)))
 monkeypatch.setattr(producer,'BASE',base);monkeypatch.setattr(producer,'CONFIG',config);monkeypatch.setattr(producer,'PARENT',parent)
 monkeypatch.setattr(producer,'CODE',());monkeypatch.setattr(producer,'load_config',lambda:cfg)
 monkeypatch.setattr(producer,'source_roster',lambda c:dict(archive=archive,members=roster))
 monkeypatch.setattr(replay,'CONFIG',config);monkeypatch.setattr(replay,'SOURCE_SHA',replay.digest(archive))
 monkeypatch.setattr(replay,'auth',lambda:(cfg,archive,roster))
 for s in range(1,6):
  out=base/'prepare'/f'p{s}';out.mkdir(parents=True)
  retain_producer('prepare',out,producer.prepare(cfg,s,out))
  r=replay.prepare(argparse.Namespace(base=base,subject=s))
  assert r['complete'],r.get('terminal_error')
 for s in range(1,6):
  for profile in ('cheap','full'):
   out=base/'fits'/f'p{s}_{profile}';out.mkdir(parents=True)
   retain_producer('fit',out,producer.fit(cfg,s,profile,out))
   r=replay.fit(argparse.Namespace(base=base,held=s,profile=profile))
   assert r['complete'],r.get('terminal_error')
   assert r['new_optimizer_fits']==0 and r['C_accumulators_checked']==32490
 out=base/'review';out.mkdir()
 retain_producer('review',out,producer.review(cfg))
 r=replay.review(argparse.Namespace(base=base))
 assert r['complete'],r.get('terminal_error')
 assert r['qualified'] is False and r['flags']['full_macroF1_mean'] is False
 # A changed producer cost cannot be accepted even when all math still agrees.
 path=base/'fits'/'p1_cheap'/'result.json'; saved=path.read_bytes(); report=json.loads(saved)
 report['costs']['classifier_MACs_per_readout']+=1;path.write_text(json.dumps(report))
 original_proof=base/'replay'/'fit_p1_cheap'; retained_proof=base/'original_fit_proof'
 original_proof.rename(retained_proof)
 failed=replay.fit(argparse.Namespace(base=base,held=1,profile='cheap'))
 assert not failed['complete'] and 'producer costs.classifier_MACs' in failed['terminal_error']
 original_proof.rename(base/'failed_cost_proof');retained_proof.rename(original_proof)
 path.write_bytes(saved)
 # Tampering a previously authenticated proof or its arrays breaks consumers.
 rp=base/'replay'/'prepare_p1'/'result.json'; old=rp.read_bytes(); changed=json.loads(old);changed['costs']['node_jobs']=1;rp.write_text(json.dumps(changed))
 with pytest.raises(ValueError,match='changed'): replay.checked_replay(base,'fit',1,'cheap')
 rp.write_bytes(old)
 ap=base/'replay'/'prepare_p1'/'arrays.npz'; original=ap.read_bytes();ap.write_bytes(original+b'x')
 with pytest.raises(ValueError,match='changed'): replay.load_inputs(base,'cheap')
 review_proof=base/'replay'/'review'; review_proof.rename(base/'original_review_proof')
 failed_review=replay.review(argparse.Namespace(base=base))
 assert not failed_review['complete'] and 'changed' in failed_review['terminal_error']
 ap.write_bytes(original)
 report=json.loads(saved);del report['input_bindings'];path.write_text(json.dumps(report))
 with pytest.raises(ValueError,match='binding list'): replay.authenticated_result(path,'fit')
