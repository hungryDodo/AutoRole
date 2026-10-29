#!/usr/bin/env python3
"""Source-free finite codec-state validity; no native/physical efficacy claims."""
from __future__ import annotations
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
import yaml
import audit_sensorscope_metadata as resources
from autorole.data import codec_state_semantics as engine
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/codec_state_semantics_v1';CONFIG=ROOT/'configs/tasks/codec_state_semantics_v1.yaml'
MODULES=('scripts/data/run_codec_state_semantics.py','src/autorole/data/codec_state_semantics.py','src/autorole/utils/provenance.py')
STAGES=('semantics','books0','books1','books2','books3','codebooks','summarize')
def req(ok,msg):
 if not ok:raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def cfgload():
 head,dirty=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head));req(cfg['schema']=='autorole.codec-state-semantics.v1' and cfg['model']['epochs']==6 and cfg['model']['raw_ring']==2 and cfg['codebooks']['total_rows']==1104,'frozen finite model')
 return cfg,{'commit':head,'git_status':dirty.splitlines(),'argv':sys.argv,'python':sys.version,'config_sha256':sha(CONFIG),'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}
def prior(name,bindings):
 path=BASE/name/'result.json';r=json.loads(path.read_text());req(r.get('complete') is True and r['stage']==name and r['schema']=='autorole.codec-state-semantics-result.v1','prior identity')
 req(r['provenance']['config_sha256']==sha(CONFIG) and r['provenance']['module_sha256']=={p:sha(ROOT/p) for p in MODULES},'prior source identity')
 for item in (*r['artifacts'],*r['input_bindings']):verify_file_evidence(item)
 bindings.append(file_evidence(path,purpose='completed finite semantics stage'));return r
def read_json(path,bindings):
 bindings.append(file_evidence(path,purpose='finite probe exact input'));return json.loads(path.read_text())
def execute(cfg,out,b,stage):
 if stage=='semantics':
  payload=engine.semantic_sweep();write_exclusive_json(out/'semantic_payload.json',payload);write_exclusive_json(out/'layout.json',engine.layout_descriptor())
  return {'all_literal_state_semantics_exact':all(r['sender_receiver_cache_parity'] and r['compiled_generic_trace_equal'] for r in payload['codec_rows']),
          'raw_history_collision_witness':payload['lossy_collision_witness'],'mask_only_insufficiency_witness':payload['raw_knownmask_insufficiency_witness'],'layout':engine.layout_descriptor()}
 if stage.startswith('books'):
  block=int(stage[-1]);rows=engine.codebook_sweep(276*block,276*(block+1))
  for row in rows:row['logical_container_bytes']=row['control_bytes']+row['data_bytes']
  req(len(rows)==276,'complete codebook block');write_exclusive_json(out/'rows.json',rows);return {'block':block,'rows':len(rows),'all_literal_codebooks_evaluated':True}
 if stage=='codebooks':
  rows=[]
  for block in range(4):
   prior('books'+str(block),b);rows.extend(read_json(BASE/('books'+str(block))/'rows.json',b))
  req(len(rows)==1104 and len({(r['family'],r['book']) for r in rows})==1104,'all codebook families')
  write_exclusive_json(out/'rows.json',rows)
  optima={family:{'best_correct_numerator':max(r['correct_numerator'] for r in rows if r['family']==family),'minimum_NLL_nats_per_window':min(r['NLL_nats_per_window'] for r in rows if r['family']==family)} for family in ('base','ordinary','delta','generic')}
  return {'codebook_rows':1104,'optima':optima,'scored_windows_per_book':1536}
 sem=prior('semantics',b);books=prior('codebooks',b)
 return {'all_literal_state_semantics_exact':sem['all_literal_state_semantics_exact'],'codebook_rows':books['codebook_rows'],'optima':books['optima'],
         'raw_history_collision_witness':sem['raw_history_collision_witness'],'mask_only_insufficiency_witness':sem['mask_only_insufficiency_witness'],'layout':sem['layout'],
         'decision_gate':None,'all_required_proofs_complete':False,'claim_boundary':'finite source-free semantic/codebook probe; no radio, performance, novelty, admission, or full-model-state claim'}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=STAGES);a=ap.parse_args();resources.establish_resources();gate=resources.resource_gate();cfg,prov=cfgload();out=BASE/a.stage;req(not out.exists(),'append-only finite stage');out.mkdir(parents=True);b=[]
 parent=ROOT/cfg['parent']['result'];req(sha(parent)==cfg['parent']['sha256'],'motivating620 identity');p=json.loads(parent.read_text());req(p['complete'] and p['primary_quality_wire_gate'] is False,'motivating negative required');b.append(file_evidence(parent,purpose='verified negative motivating semantics'))
 r={'schema':'autorole.codec-state-semantics-result.v1','stage':a.stage,'complete':False,'resources':gate,'provenance':prov,'input_bindings':b};started=time.monotonic()
 try:r.update(execute(cfg,out,b,a.stage),complete=True)
 except Exception as e:r['terminal_error']=type(e).__name__+': '+str(e)
 r.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[file_evidence(p,purpose='finite codec semantic evidence') for p in sorted(out.iterdir()) if p.is_file()])
 if r['elapsed_seconds']>25:r.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(r))+sum(p.stat().st_size for p in out.iterdir())<=8<<20,'output cap');write_exclusive_json(out/'result.json',r);print(json.dumps({k:r.get(k) for k in ('stage','complete','terminal_error')}));return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
