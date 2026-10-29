#!/usr/bin/env python3
"""Authenticate and independently replay every constructed paid-output field."""
from __future__ import annotations
import argparse,copy,hashlib,json,math,sys
from fractions import Fraction
from pathlib import Path
import numpy as np
import yaml
import replay_delivered_inference as independent
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/delivered_inference_task_spec_v1'
CONFIG=ROOT/'configs/tasks/delivered_inference_task_spec_v1.yaml';PARENT=ROOT/'outputs/p1r_activity/daphnet_fast_contract_v1/result.json'
CODE=('src/autorole/data/frontend_grants.py','src/autorole/data/delivered_inference.py',
      'scripts/data/audit_delivered_inference.py','scripts/data/replay_delivered_inference.py',
      'scripts/data/verify_delivered_inference.py','src/autorole/utils/provenance.py')


def need(ok,message):
    if not ok:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    if isinstance(value,bytes):return value.hex()
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [encode(v) for v in value]
    return value


def require_bindings(records,paths,label):
    need(isinstance(records,list),label+' evidence list')
    expected={Path(p).resolve() for p in paths}
    need(all(isinstance(r,dict) and isinstance(r.get('path'),str) for r in records),label+' evidence objects')
    actual=[Path(r['path']).resolve() for r in records]
    need(len(actual)==len(set(actual)) and set(actual)==expected,label+' exact mandatory paths')
    for record in records:verify_file_evidence(record)


def expected_fixture(case):
    T,n=case['ticks'],case['nodes']
    if case['name']=='local_remote_golden':
        cheap=np.broadcast_to(np.asarray([51,102,204],np.uint8),(T,n)).copy()
        full=np.broadcast_to(np.asarray([153,230,26],np.uint8),(T,n)).copy()
    else:
        c,v=np.indices((T,n),dtype=np.int64)
        cheap=((17+29*c+31*v)%256).astype(np.uint8);full=((235-11*c-37*v)%256).astype(np.uint8)
    labels=((np.arange(T)%3)==1).astype(np.uint8)
    return cheap,full,labels


def exact_simulation(actual,expected):
    need(json.dumps(actual,sort_keys=True,separators=(',',':'),allow_nan=False)==
         json.dumps(encode(expected),sort_keys=True,separators=(',',':'),allow_nan=False),
         'complete simulation streams/routes/arrival/cache/readout/cost/pending/drain mismatch')


def score_proof(saved,readouts,labels):
    required={'readout_count','NLL_nats','NLL_total_nats','NLL_mean_nats','Brier_sum_numerator','Brier_sum_denominator','Brier_mean_numerator','Brier_mean_denominator'}
    need(set(saved)==required and saved['readout_count']==len(readouts)==len(labels)>0,'score schema/count')
    nll=[];brier=Fraction(0)
    for row,y in zip(readouts,labels,strict=True):
        p=Fraction(row['probability_numerator'],row['probability_denominator']);likelihood=p if y else 1-p
        nll.append(-math.log(max(float(likelihood),1e-12)));brier+=(p-int(y))**2
    need(len(saved['NLL_nats'])==len(nll) and all(abs(a-b)<=1e-12 for a,b in zip(saved['NLL_nats'],nll,strict=True)),'every NLL')
    total=math.fsum(nll)
    need(abs(saved['NLL_total_nats']-total)<=1e-12 and abs(saved['NLL_mean_nats']-total/len(nll))<=1e-12,'NLL totals')
    need(Fraction(saved['Brier_sum_numerator'],saved['Brier_sum_denominator'])==brier,'exact Brier sum')
    need(Fraction(saved['Brier_mean_numerator'],saved['Brier_mean_denominator'])==brier/len(nll),'exact Brier mean')
    return dict(readouts=len(readouts),NLL_total_nats=total,Brier_sum_numerator=brier.numerator,Brier_sum_denominator=brier.denominator)


def full_access_proof(saved,expected):
    want=[[r['tick'],node] for r in expected['controls']['trace'] for node in r['permitted_nodes']]
    need(saved==want,'only one full access for each permitted node-window')


def verify(output):
    output.mkdir(parents=True,exist_ok=False);head,dirty=repository_state(ROOT)
    report=dict(schema='autorole.delivered-inference-task-independent.v1',complete=False,all_required_proofs_complete=False,
                provenance=dict(commit=head,git_status=dirty.splitlines()),publication_goal_ACTIVE=True)
    try:
        cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
        for path in CODE:committed_bytes(ROOT/path,ROOT,head)
        need(sha(PARENT)=='c2aa70e6c46f6bfe61c0331fdb482410f959b8b85bb4d33b6fb14b842259ad53','parent649 source SHA')
        for line in (ROOT/'EXPERIMENT_INDEX.jsonl').read_bytes().splitlines(keepends=True):
            if json.loads(line)['id']=='autorole-p1r-daphnet-fast-contract-v1-20261029':
                need(hashlib.sha256(line).hexdigest()=='d4b9cc4fe62c71bc5475328c947118fb7e855494bfe489c769d9083c257fa84d','indexed parent649');break
        else:raise ValueError('parent649 row missing')
        primary=BASE/'primary';pr=json.loads((primary/'result.json').read_text())
        need(pr.get('complete') is True and pr.get('schema')=='autorole.delivered-inference-task-primary.v1','complete primary schema')
        need(pr['case_count']==5 and pr['counterfactual_pairs']==3 and pr['native_or_policy_fits']==pr['source_numeric_values']==pr['source_members_opened']==pr['old_parameters_opened']==0,'primary scope')
        inputs=[CONFIG,PARENT]+[ROOT/p for p in CODE]
        required_outputs=[primary/'cases.json']+[primary/c['name']/filename for c in cfg['implementation_metadata']['fixed_sourcefree_cases'] for filename in ('requests.bin','tokens.bin','outputs.bin','output_hops.bin')]
        require_bindings(pr.get('input_bindings'),inputs,'primary input')
        require_bindings(pr.get('artifacts'),required_outputs,'primary artifact')
        verify_file_evidence(pr['config']);need(pr['config']['sha256']==sha(CONFIG),'same frozen config')
        for path in [CONFIG]+[ROOT/p for p in CODE]:committed_bytes(path,ROOT,pr['provenance']['commit'])
        need(pr.get('publication_goal_ACTIVE') is True,'publication goal boundary')
        saved=json.loads((primary/'cases.json').read_text())
        cases=cfg['implementation_metadata']['fixed_sourcefree_cases'];need(len(saved['cases'])==len(cases)==5,'all fixed cases')
        proofs={}
        for case,row in zip(cases,saved['cases'],strict=True):
            need(row['case']==case,'fixed case contract')
            cheap,full,labels=expected_fixture(case)
            need(json.dumps([row['cheap_q'],row['full_q'],row['labels']])==json.dumps([cheap.tolist(),full.tolist(),labels.tolist()]),'fixed fixture and evaluator labels')
            expected=independent.expected(case,cheap,full);exact_simulation(row['simulation'],expected);full_access_proof(row['full_accesses'],expected)
            streams={'requests.bin':expected['controls']['request_stream'],'tokens.bin':expected['controls']['token_stream'],
                     'outputs.bin':b''.join(bytes.fromhex(f['wire_hex']) for f in expected['frames']),
                     'output_hops.bin':b''.join(bytes.fromhex(h['wire_hex']) for h in expected['hops'])}
            for filename,wire in streams.items():need((primary/case['name']/filename).read_bytes()==wire,'every canonical byte '+filename)
            evaluation=score_proof(row['evaluation'],expected['readouts'],labels)
            proofs[case['name']]=dict(all_fields_exact=True,all_bytes_exact=True,full_permission_access_exact=True,frames=len(expected['frames']),hops=len(expected['hops']),readouts=case['ticks'],evaluation=evaluation)
        pair_specs=[('three_unit_d0',4,0,1),('three_unit_d1',4,0,1),('colocation_multihop',8,1,1)]
        need(len(saved['counterfactuals'])==3,'all fixed counterfactuals');pair_proofs=[]
        for (name,b,tid,dst),row in zip(pair_specs,saved['counterfactuals'],strict=True):
            case=next(c for c in cases if c['name']==name);end=b+4;cheap,full,labels=expected_fixture(case)
            keep=copy.deepcopy(case);keep['ticks']=end
            keep['transfers']=[x for x in case['transfers'] if x[0]<end and not(x[0]==b and x[1]==tid)]
            keep_expected=independent.expected(keep,cheap[:end],full[:end]);src=keep_expected['controls']['trace'][b]['owners'][tid]
            transfer=copy.deepcopy(keep);transfer['transfers'].append([b,tid,src,dst]);transfer['transfers'].sort(key=lambda e:(e[0],e[1]))
            transfer_expected=independent.expected(transfer,cheap[:end],full[:end])
            need(row['parent_case']==name and row['decision']==b and row['token_id']==tid and row['destination']==dst,'counterfactual identity')
            need(row['keep_case']==keep and row['transfer_case']==transfer and row['score_boundaries']==list(range(b+1,end+1)),'same other actions and exact scoring horizon')
            need(keep_expected['boundaries'][:b+1]==transfer_expected['boundaries'][:b+1] and keep_expected['controls']['trace'][:b]==transfer_expected['controls']['trace'][:b],'identical paid predecision state')
            for action,expected in [('keep',keep_expected),('transfer',transfer_expected)]:
                exact_simulation(row[action],expected);full_access_proof(row[action+'_full_accesses'],expected)
            ke=score_proof(row['keep_evaluation'],keep_expected['readouts'][b:end],labels[b:end]);te=score_proof(row['transfer_evaluation'],transfer_expected['readouts'][b:end],labels[b:end])
            gain=ke['NLL_total_nats']-te['NLL_total_nats'];need(abs(row['NLL_gain_KEEPminusTRANSFER_nats']-gain)<=1e-12,'counterfactual gain direction')
            pair_proofs.append(dict(parent_case=name,decision=b,all_fields_exact=True,score_boundaries=list(range(b+1,end+1)),NLL_gain_KEEPminusTRANSFER_nats=gain))
        report.update(complete=True,all_required_proofs_complete=True,case_proofs=proofs,counterfactual_proofs=pair_proofs,
                      input_bindings=[file_evidence(primary/'result.json',purpose='authenticated primary report')]+[file_evidence(p,purpose='independent replay input') for p in inputs+required_outputs],
                      new_native_values=0,new_optimizer_or_policy_fits=0,
                      scope='independent literal constructed-input task proof; no learned policy, native quality, algorithm advantage, physical frontier or Goal completion')
    except Exception as error:report['terminal_error']=type(error).__name__+': '+str(error)
    write_exclusive_json(output/'result.json',report);return report


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-dir',type=Path,default=BASE/'replay');args=ap.parse_args()
    need(args.output_dir.resolve()==(BASE/'replay').resolve(),'fixed output path')
    r=verify(args.output_dir);print(json.dumps({k:r.get(k) for k in ('complete','all_required_proofs_complete','terminal_error')}));return 0 if r['complete'] and r['all_required_proofs_complete'] else 1


if __name__=='__main__':raise SystemExit(main())
