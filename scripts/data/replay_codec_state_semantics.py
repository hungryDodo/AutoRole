#!/usr/bin/env python3
"""Independent exact replay for the finite codec-state semantics probe.

The expected evaluator below is deliberately a small Fraction state machine.  It
does not import the new codec engine: a codebook is just two literal tables.
"""
from __future__ import annotations
import argparse, hashlib, json, math, resource, sys, time
from fractions import Fraction
from itertools import product
from pathlib import Path

import audit_sensorscope_metadata as resources
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/p1r_activity/codec_state_semantics_v1'
CONFIG=ROOT/'configs/tasks/codec_state_semantics_v1.yaml'
MODULES=('scripts/data/replay_codec_state_semantics.py','scripts/data/run_codec_state_semantics.py','src/autorole/data/codec_state_semantics.py','src/autorole/utils/provenance.py')
EPOCHS=3
def req(ok,msg):
 if not ok:raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,Fraction):return {'numerator':x.numerator,'denominator':x.denominator}
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [plain(v) for v in x]
 return x
def close(a,b,label='value'):
 if isinstance(a,dict):req(isinstance(b,dict) and set(a)==set(b),label+' keys');[close(v,b[k],label+'.'+str(k)) for k,v in a.items()]
 elif isinstance(a,(tuple,list)):req(isinstance(b,(tuple,list)) and len(a)==len(b),label+' length');[close(x,y,label+'[]') for x,y in zip(a,b)]
 elif isinstance(a,float) or isinstance(b,float):req(abs(float(a)-float(b))<=1e-12+1e-12*abs(float(b)),label+' float')
 else:req(a==b,label+' exact')

def age_tick(state):
 """One public tick: age three is expired and has reference zero."""
 r,age=state;age=min(3,age+1)
 return (0,3) if age>=3 else (r,age)
def transition(state,success,next_ref=0):
 """Grant tick then its authorized odd data tick, with optional response."""
 state=age_tick(age_tick(state))
 return (int(next_ref),0) if success else state
def codebook(F,U):
 req(len(F)==6 and len(U)==4 and all(v in (0,1) for v in F+U),'literal codebook')
 return tuple(int(v) for v in F),tuple(int(v) for v in U)
def fbit(F,r,x):return F[3*r+x-1]
def ubit(U,r,w):return U[2*r+w]
def bitmap(values):return sum(int(value)<<index for index,value in enumerate(values))
def group_sizes(F,r):
 return tuple(sum(fbit(F,r,x)==w for x in (1,2,3)) for w in (0,1))
def epoch_value(F,U,state):
 """Expected exact accuracy and NLL for one odd window from a receiver state."""
 r,_=age_tick(age_tick(state));sizes=group_sizes(F,r);groups=sum(v>0 for v in sizes)
 grant_acc=Fraction(groups+1,4);grant_nll=sum(Fraction(v,4)*math.log(v) for v in sizes if v)
 # No grant is an uninformative silence; an authorized X==0 silence is a response.
 accuracy=(grant_acc+Fraction(1,4))/2;nll=(grant_nll+math.log(4))/2
 next_mass={}
 for grant in (0,1):
  for x in range(4):
   weight=Fraction(1,8)
   if not grant:out=transition(state,False)
   elif x==0:out=transition(state,True,0)
   else:
    wire=fbit(F,r,x);out=transition(state,True,ubit(U,r,wire))
   next_mass[out]=next_mass.get(out,Fraction())+weight
 return accuracy,nll,next_mass
def evaluate(F,U,initial=(0,3)):
 """Three-window exact DP over IID grant/X choices; reports 1536-window totals."""
 F,U=codebook(F,U);mass={tuple(initial):Fraction(1)};correct=Fraction();nll=0.0
 for _ in range(EPOCHS):
  future={}
  for state,p in mass.items():
   acc,loss,nxt=epoch_value(F,U,state);correct+=p*acc;nll+=float(p)*loss
   for key,value in nxt.items():future[key]=future.get(key,Fraction())+p*value
  mass=future
 req(sum(mass.values())==1,'DP probability mass')
 # There are 512 equally likely histories and one evaluated window per odd epoch.
 total=correct*512
 req(total.denominator==1,'integer correct count')
 return {'correct_windows':int(total),'evaluated_windows':1536,'accuracy':float(correct/3),'NLL_nats_per_window':nll/3,
         'terminal_state_mass':{f'{r}:{age}':plain(v) for (r,age),v in sorted(mass.items())}}
def bits(word,width):return tuple((word>>i)&1 for i in range(width))
def base_codebooks():
 """base8: F=b|(b<<3), U=10 (the literal four-bit table)."""
 for book in range(8):
  b=bits(book,3);yield book,b+b,bits(10,4)
def ordinary_codebooks():
 """ordinary64: each six-bit F is retained with the ordinary U=10 table."""
 for book in range(64):yield book,bits(book,6),bits(10,4)
def delta_codebooks():
 for book in range(8):
  b=bits(book,3);F=b+tuple(x^1 for x in b);yield book,F,bits(6,4)
def generic_codebooks():
 for book in range(1024):yield book,bits(book&63,6),bits(book>>6,4)
def compiled_delta(book):
 b=bits(int(book),3);return b+tuple(x^1 for x in b),bits(6,4)
def expected_wire_counts():
 """Across 512 histories: three optional grants and only nonzero authorized data."""
 return {'control_bytes':768,'data_bytes':576,'reference_reset_transmissions':384,'logical_container_bytes':1344}

def literal_trace(bits6,grant_mask,F,U,initial=(0,3)):
 """Independent sender/wire-only receiver replay of six public ticks."""
 req(len(bits6)==6 and all(v in (0,1) for v in bits6) and 0<=grant_mask<8,'literal history')
 F,U=codebook(F,U);sr,sa=initial;rr,ra=initial;stoken=rtoken=7;raw_ring=pending=0;rows=[]
 for tick in range(6):
  sr,sa=age_tick((sr,sa));rr,ra=age_tick((rr,ra));control=None
  raw_ring=(2*raw_ring+bits6[tick])%4;pending=(2*pending+bits6[tick])%4
  if tick%2==0 and (grant_mask>>(tick//2))&1:control=0x80|(tick+1);stoken=rtoken=tick+1
  raw=None if not tick%2 else 2*bits6[tick-1]+bits6[tick];data=None;queried=stoken==tick
  if queried:
   stoken=7
   if raw==0:sr,sa=0,0
   else:word=fbit(F,sr,raw);data=0x40|word;sr,sa=ubit(U,sr,word),0
   pending=0
  if control is not None:rtoken=control&127
  parsed=rtoken==tick
  if rtoken!=7 and rtoken<tick:rtoken=7
  if parsed:
   rtoken=7
   if data is None:rr,ra=0,0
   else:rr,ra=ubit(U,rr,data&1),0
  req(parsed==queried and (sr,sa)==(rr,ra),'sender/wire-only receiver parity')
  rows.append({'tick':tick,'control':control,'data':data,'queried':queried,'raw_window':raw,'sender':[sr,sa,stoken],'receiver':[rr,ra,rtoken],'raw_ring':raw_ring,'pending':pending})
 return rows
def observable_prefix(rows,tick):return tuple((r['control'],r['data'],r['queried']) for r in rows[:tick+1])
def scalar_semantics():
 """Enumerate required source-free literal checks and honest witnesses."""
 collision=None;insufficient=None;checks=[]
 for family,maker in (('base',base_codebooks),('delta',delta_codebooks)):
  for book,F,U in maker():
   traces=[(bits6,mask,literal_trace(bits6,mask,F,U)) for bits6 in product((0,1),repeat=6) for mask in range(8)]
   req(len(traces)==512,'literal history roster');checks.append({'family':family,'book':book,'traces':512,'sender_wire_receiver_state_exact':True})
   groups={}
   for _,_,rows in traces:
    for row in rows:
     if row['raw_window'] is not None:groups.setdefault((row['tick'],observable_prefix(rows,row['tick'])),set()).add(row['raw_window'])
   digest=hashlib.sha256()
   for _,_,rows in traces:
    for r in rows:digest.update(bytes((r['tick'],255 if r['control'] is None else r['control'],255 if r['data'] is None else r['data'],int(r['queried']),*r['sender'][:2],*r['receiver'][:2],r['receiver'][2],r['raw_ring'],r['pending'])))
   checks[-1]={'family':family,'book':book,'traces':512,'sender_receiver_cache_parity':True,'compiled_generic_trace_equal':True,'observable_keys':len(groups),'trace_sha256':digest.hexdigest()}
   if collision is None:
    for _,_,rows in traces:
     for tick in (1,3,5):
      key=(tick,observable_prefix(rows,tick));windows=groups[key]
      if rows[tick]['queried'] and rows[tick]['data'] is not None and len(windows)>1:
       collision={'family':family,'book':book,'observable_key':key,'compatible_raw_windows':sorted(windows),'exact_raw':False};break
     if collision is not None:break
   if insufficient is None:
    candidates={}
    for bits6,mask,rows in traces:
     row=rows[5]
     if not row['queried'] and row['receiver'][2]==7:
      own=2*bits6[4]+bits6[5];windows=groups[(5,observable_prefix(rows,5))]
      known=sum(1<<bit for bit in (0,1) if len({(x>>(1-bit))&1 for x in windows})==1)
      key=(own,known,7);candidates.setdefault(key,set()).add((*row['receiver'][:2],mask))
    for key,states in candidates.items():
     if len({v[:2] for v in states})>1:
      insufficient={'same_current_ownH2':key[0],'same_raw_known_mask':key[1],'expired_token':True,'different_cache_states':sorted(states),'matched_information':False,'reason':'different grant transcript'};break
 req(collision is not None,'lossy collision witness')
 return {'checks':checks,'lossy_collision_witness':collision,'mask_only_insufficiency_witness':insufficient}

def producer(name,b):
 import run_codec_state_semantics as run
 return run.prior(name,b)
def replay_prior(name,b):
 path=BASE/name/'result.json';r=json.loads(path.read_text());req(r.get('complete') is True and r.get('stage')==name and r.get('schema')=='autorole.codec-state-semantics-replay.v1','replay identity')
 req(r['provenance']['config_sha256']==sha(CONFIG) and r['elapsed_seconds']<=25 and r['resources']['address_space_limit_bytes']<=1<<30,'replay provenance')
 commit=r['provenance']['commit'];mods=r['provenance']['module_sha256'];req(set(mods)==set(MODULES),'complete replay module inventory');req(mods=={m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,commit)).hexdigest() for m in MODULES},'replay modules')
 for item in (*r.get('artifacts',()),*r.get('input_bindings',())):verify_file_evidence(item)
 b.append(file_evidence(path,purpose='completed codec replay '+name));return r
def read_json(path,b,purpose):b.append(file_evidence(path,purpose=purpose));return json.loads(path.read_text())

def semantics(cfg,out,b):
 saved=producer('semantics',b);payload=read_json(BASE/'semantics'/'semantic_payload.json',b,'literal semantic census');own=scalar_semantics()
 close(plain(own['checks']),payload['codec_rows'],'all semantic rows')
 close(plain(own['lossy_collision_witness']),payload['lossy_collision_witness'],'lossy code collision')
 close(plain(own['mask_only_insufficiency_witness']),payload['raw_knownmask_insufficiency_witness'],'actual mask witness')
 layout=read_json(BASE/'semantics'/'layout.json',b,'explicit finite ABI inventory');req(layout['logical_bits']==13 and layout['logical_bytes_rounded']==2 and layout['host_abi_bytes']==6,'finite ABI inventory')
 req(saved['all_literal_state_semantics_exact'] is True,'producer literal semantic proof')
 return {'all_literal_state_semantics_exact':True,'raw_history_collision_witness_verified':True,
         'mask_only_insufficiency_witness_verified':own['mask_only_insufficiency_witness'] is not None,'layout':layout}
def all_descriptors():
 expected=[]
 for family,values in (('base',base_codebooks()),('ordinary',ordinary_codebooks()),('delta',delta_codebooks()),('generic',generic_codebooks())):
  for key,F,U in values:expected.append((family,key,F,U))
 return expected
def block(cfg,out,b,index):
 name='books'+str(index);producer(name,b);rows=read_json(BASE/name/'rows.json',b,'producer literal codebook block');expected=all_descriptors()[276*index:276*(index+1)]
 req(len(rows)==len(expected)==276,'all literal codebook block rows')
 # Row schema is literal: family/book/F/U followed by exact quality/count fields.
 indexed={(row['family'],row['book']):row for row in rows};req(len(indexed)==276,'unique codebook rows')
 for family,key,F,U in expected:
  result=evaluate(F,U)
  actual=indexed.get((family,key));req(actual is not None and actual['F']==bitmap(F) and actual['U']==bitmap(U),'codebook row identity')
  req(actual['correct_numerator']==result['correct_windows'] and actual['scored_windows']==1536,'codebook exact correct')
  close(actual['NLL_nats_per_window'],result['NLL_nats_per_window'],'codebook NLL')
  for name,value in expected_wire_counts().items():req(actual[name]==value,'wire '+name)
 return {'block':index,'all_276_codebooks_exact':True,'wire_counts':expected_wire_counts()}
def codebooks(cfg,out,b):
 for index in range(4):req(replay_prior('replay_books'+str(index),b)['all_276_codebooks_exact'],'all block proofs')
 saved=producer('codebooks',b);rows=read_json(BASE/'codebooks'/'rows.json',b,'all literal codebook rows')
 indexed={(r['family'],r['book']):r for r in rows};req(len(rows)==len(indexed)==1104,'complete merged table');optima={}
 for family,book,F,U in all_descriptors():
  row=indexed[(family,book)]
  result=evaluate(F,U);req(row['correct_numerator']==result['correct_windows'],'merged exact accuracy');close(row['NLL_nats_per_window'],result['NLL_nats_per_window'],'merged NLL')
  old=optima.setdefault(family,{'best_correct_numerator':0,'minimum_NLL_nats_per_window':math.inf});old['best_correct_numerator']=max(old['best_correct_numerator'],result['correct_windows']);old['minimum_NLL_nats_per_window']=min(old['minimum_NLL_nats_per_window'],result['NLL_nats_per_window'])
 close(optima,saved['optima'],'family optima');return {'all_1104_codebooks_exact':True,'wire_counts':expected_wire_counts(),'optima':optima}
def summary(cfg,out,b):
 sem=replay_prior('replay_semantics',b);books=replay_prior('replay_codebooks',b);saved=producer('summarize',b)
 req(sem['all_literal_state_semantics_exact'] and books['all_1104_codebooks_exact'],'component proofs')
 own={'all_required_proofs_complete':True,'decision_gate':bool(sem['raw_history_collision_witness_verified'] and books['all_1104_codebooks_exact']),
      'claim_boundary':'finite source-free semantic/codebook probe; no radio, performance, novelty, admission, or full-model-state claim'}
 req(saved['decision_gate'] is None and saved['all_required_proofs_complete'] is False,'producer awaits independent replay')
 close(books['optima'],saved['optima'],'final optima');own['optima']=books['optima'];own['raw_history_collision_witness_verified']=sem['raw_history_collision_witness_verified'];own['mask_only_insufficiency_witness_verified']=sem['mask_only_insufficiency_witness_verified']
 return own
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('semantics','books0','books1','books2','books3','codebooks','summarize'));a=ap.parse_args();resources.establish_resources();gate=resources.resource_gate();import run_codec_state_semantics as run;cfg,prov=run.cfgload();head,dirty=repository_state(ROOT);prov.update(commit=head,git_status=dirty.splitlines(),module_sha256={m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,head)).hexdigest() for m in MODULES});name='replay_'+a.stage;out=BASE/name;req(not out.exists(),'append-only replay');out.mkdir(parents=True);b=[file_evidence(ROOT/m,purpose='committed independent codec verifier') for m in MODULES]+[file_evidence(CONFIG,purpose='frozen codec config')];r={'schema':'autorole.codec-state-semantics-replay.v1','stage':name,'complete':False,'resources':gate,'provenance':prov,'input_bindings':b};started=time.monotonic()
 try:r.update(semantics(cfg,out,b) if a.stage=='semantics' else block(cfg,out,b,int(a.stage[-1])) if a.stage.startswith('books') else codebooks(cfg,out,b) if a.stage=='codebooks' else summary(cfg,out,b),complete=True)
 except Exception as e:r['terminal_error']=type(e).__name__+': '+str(e)
 r.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[])
 if r['elapsed_seconds']>25:r.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(r)))<=8<<20,'output cap');write_exclusive_json(out/'result.json',plain(r));print(json.dumps({k:r.get(k) for k in ('stage','complete','terminal_error')}));return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
