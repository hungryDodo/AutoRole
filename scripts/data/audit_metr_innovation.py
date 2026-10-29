#!/usr/bin/env python3
"""FIT-only structural innovation audit; no development members are decoded."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import yaml
import audit_sensorscope_metadata as caps
from autorole.data.metr_innovation import load_fit,diagnose,block_statistics,edge_rows,offset_statistics
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

CFG='configs/tasks/metr_innovation_structure_v1.yaml'; CASES=('full','half_1729','half_2718','half_3141')
OWN=('scripts/data/audit_metr_innovation.py','src/autorole/data/metr_innovation.py','src/autorole/data/metr_budget.py','src/autorole/data/metr_peer.py','src/autorole/utils/provenance.py','scripts/data/audit_sensorscope_metadata.py',CFG)
def sha(x):return hashlib.sha256(x).hexdigest()
def hist(c,p):
 import subprocess
 return subprocess.check_output(['git','show',f'{c}:{p}'],cwd=ROOT)
def checked_result(path):
 r=json.loads(path.read_text())
 if not r.get('complete'):raise ValueError('incomplete input')
 for x in r.get('input_bindings',[])+r.get('output_artifacts',[]):verify_file_evidence(x)
 return r
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',choices=CASES,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();caps.establish_resources();a.output_dir.mkdir(parents=True,exist_ok=False)
 try:
  began=time.monotonic();gate=caps.resource_gate();head,dirty=repository_state(ROOT);raw=committed_bytes(ROOT/CFG,ROOT,head);cfg=yaml.safe_load(raw);own={x:sha(committed_bytes(ROOT/x,ROOT,head))for x in OWN}
  if cfg.get('schema')!='autorole.metr-innovation-structure.v1' or cfg['access']['decoded_npz_members']!=['fit_q','fit_valid']:raise ValueError('frozen access contract differs')
  parent=ROOT/cfg['parent']['prepared'];review=ROOT/cfg['parent']['result']
  if sha(review.read_bytes())!=cfg['parent']['sha256'] or sha((parent/'result.json').read_bytes())!=cfg['parent']['prepared_sha256'] or sha((parent/'data.npz').read_bytes())!=cfg['parent']['prepared_data_sha256']:raise ValueError('parent pin differs')
  prepared=checked_result(parent/'result.json');prov=prepared.get('provenance',{})
  if sha(hist(prov.get('commit',''),prov.get('config','')))!=prov.get('config_sha256'):raise ValueError('prepared historical config differs')
  for path,digest in prov.get('module_sha256',{}).items():
   if sha(hist(prov['commit'],path))!=digest:raise ValueError('prepared historical module differs')
  graph_path=parent/'graph.json';graph=json.loads(graph_path.read_text());ids=graph.get('station_ids');peers=np.asarray(graph.get('incoming_peer_column'),dtype=np.intp)
  if not isinstance(ids,list) or len(ids)!=207 or peers.shape!=(207,):raise ValueError('graph metadata differs')
  write_exclusive_json(a.output_dir/'exposure.json',{'decoded_npz_members':['fit_q','fit_valid'],'decoded_value_rows':[0,8064],'other_members_unopened':True,'opaque_wholefile_hash':cfg['parent']['prepared_data_sha256'],'commit':head,'command':sys.argv})
  # load_fit is the only operation permitted to materialize NPZ value members.
  q,valid=load_fit(parent/'data.npz')
  moments=diagnose(q,valid,ids,peers,a.case)
  fields=('counts','sums','cross','edge_counts','edge_sums','edge_cross','sender_counts','sender_sums','sender_squares','attrition')
  if set(moments)!=set(fields):raise ValueError('innovation core returned an unexpected schema')
  with (a.output_dir/'moments.npz').open('xb') as stream:np.savez_compressed(stream,**{x:moments[x] for x in fields})
  blocks=[]
  for block in range(2):
   stats=block_statistics(int(moments['counts'][block]),moments['sums'][block],moments['cross'][block]);stats['attrition']=[int(x) for x in moments['attrition'][block]];stats['offset']=offset_statistics(moments['sender_counts'][block],moments['sender_sums'][block],moments['sender_squares'][block]);blocks.append(stats)
  rows=edge_rows(moments,ids,peers,a.case)
  with (a.output_dir/'edges.csv').open('x',newline='',encoding='utf-8') as stream:
   if not rows: raise ValueError('edge table is empty')
   writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  block_gates=all(bool(x.get('gate')) for x in blocks)
  result={'schema':'autorole.metr-innovation-audit.v1','complete':True,'case':a.case,'block_association_gates_pass':block_gates,'global_scientific_gate':'requires_all_six_halfblocks_and_common_sign_in_finalizer','resources':gate,'provenance':{'commit':head,'git_status':dirty.splitlines(),'config':CFG,'config_sha256':sha(raw),'module_sha256':own},'input_bindings':[file_evidence(review,purpose='budget_parent_review'),file_evidence(parent/'result.json',purpose='paid_peer_prepared'),file_evidence(parent/'data.npz',purpose='FIT_only_npz'),file_evidence(graph_path,purpose='graph_metadata')],'FIT_access':{'decoded_npz_members':['fit_q','fit_valid'],'blocks':[[0,4032],[4032,8064]],'DEV_unopened':True,'RESERVED_unopened':True},'blocks':blocks,'eligibilitycounts':[x['attrition'] for x in blocks],'elapsed_seconds':time.monotonic()-began,'output_artifacts':[file_evidence(a.output_dir/'moments.npz',purpose='innovation_moments'),file_evidence(a.output_dir/'edges.csv',purpose='all_edges_descriptive'),file_evidence(a.output_dir/'exposure.json',purpose='FIT_access')]}
  if sum(x.stat().st_size for x in a.output_dir.iterdir())+len(json.dumps(result,allow_nan=False))>8<<20:raise ValueError('output budget exceeded')
  write_exclusive_json(a.output_dir/'result.json',result);print(json.dumps({'complete':True,'case':a.case,'block_association_gates_pass':block_gates}))
 except Exception as e:
  write_exclusive_json(a.output_dir/'failure.json',{'complete':False,'error':type(e).__name__+': '+str(e),'partial_artifacts_preserved':True,'command':sys.argv});raise
if __name__=='__main__':main()
