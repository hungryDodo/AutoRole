#!/usr/bin/env python3
"""Source-free paid output delivery/task qualification; no policy or native fit."""
from __future__ import annotations
import argparse,copy,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import yaml
from autorole.data import delivered_inference as task,frontend_grants as grants
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/p1r_activity/delivered_inference_task_spec_v1'
CONFIG=ROOT/'configs/tasks/delivered_inference_task_spec_v1.yaml'
PARENT=ROOT/'outputs/p1r_activity/daphnet_fast_contract_v1/result.json'
CODE=('src/autorole/data/frontend_grants.py','src/autorole/data/delivered_inference.py',
      'scripts/data/audit_delivered_inference.py','scripts/data/replay_delivered_inference.py',
      'scripts/data/verify_delivered_inference.py','src/autorole/utils/provenance.py')


def need(ok,message):
    if not ok:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value,bytes):return value.hex()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    return value


def evidence(path,purpose='source-free instrument evidence'):return file_evidence(path,purpose=purpose)


def configuration():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    for path in CODE:committed_bytes(ROOT/path,ROOT,head)
    need(sha(PARENT)=='c2aa70e6c46f6bfe61c0331fdb482410f959b8b85bb4d33b6fb14b842259ad53','parent649 SHA')
    for line in (ROOT/'EXPERIMENT_INDEX.jsonl').read_bytes().splitlines(keepends=True):
        if json.loads(line)['id']=='autorole-p1r-daphnet-fast-contract-v1-20261029':
            need(hashlib.sha256(line).hexdigest()=='d4b9cc4fe62c71bc5475328c947118fb7e855494bfe489c769d9083c257fa84d','parent649 indexed row');break
    else:raise ValueError('parent649 not indexed')
    need(cfg['schema']=='autorole.delivered-inference-task-spec.v1','task schema')
    return cfg


def fixture(case):
    T,n=case['ticks'],case['nodes']
    if case['name']=='local_remote_golden':
        cheap=np.tile(np.asarray([51,102,204],np.uint8),(T,1));full=np.tile(np.asarray([153,230,26],np.uint8),(T,1))
    else:
        cheap=np.asarray([[(17+29*c+31*v)%256 for v in range(n)] for c in range(T)],np.uint8)
        full=np.asarray([[(235-11*c-37*v)%256 for v in range(n)] for c in range(T)],np.uint8)
    labels=np.asarray([int(c%3==1) for c in range(T)],np.uint8)
    return cheap,full,labels


class PaidFullFixture:
    """Gate scalar fixture access by the independently reviewable permission set."""
    def __init__(self,values,permissions):
        self.values=values;self.shape=values.shape;self.dtype=values.dtype;self.allowed=set(permissions);self.accesses=[]
    def __array__(self,*args,**kwargs):raise ValueError('unacquired full fixture materialization')
    def __getitem__(self,key):
        need(key in self.allowed,'unpermitted full output read')
        self.accesses.append(list(key));return self.values[key]


def simulate_gated(case,cheap,full):
    control=grants.simulate(case)
    allowed=[(r['tick'],node) for r in control['trace'] for node in r['permitted_nodes']]
    guarded=PaidFullFixture(full,allowed);result=task.simulate(case,cheap,guarded)
    need(guarded.accesses==[list(p) for p in allowed],'one full access per permitted node-window')
    return result,guarded.accesses


def evaluate(readouts,labels):
    labels=np.asarray(labels)
    need(labels.shape==(len(readouts),) and labels.dtype.kind in 'iu' and np.all((labels==0)|(labels==1)),'evaluation fixture')
    nll=[];square_sum=0;D=None
    for row,y in zip(readouts,labels,strict=True):
        numerator,denominator=row['probability_numerator'],row['probability_denominator']
        need(isinstance(numerator,int) and isinstance(denominator,int) and denominator>0 and 0<=numerator<=denominator,'exact readout bounds')
        if D is None:D=denominator
        need(D==denominator,'fixed readout denominator')
        probability=numerator/denominator
        nll.append(-math.log(max(probability if int(y) else 1-probability,1e-12)))
        square_sum+=(numerator-int(y)*denominator)**2
    total=math.fsum(nll)
    return dict(readout_count=len(nll),NLL_nats=nll,NLL_total_nats=total,NLL_mean_nats=total/len(nll),
                Brier_sum_numerator=square_sum,Brier_sum_denominator=D*D,
                Brier_mean_numerator=square_sum,Brier_mean_denominator=D*D*len(nll))


def counterfactual(case,cheap,full,labels,decision,token_id,destination):
    """Scripted paired future branches only; labels stay outside both engines."""
    end=decision+4;need(4<=decision and decision%4==0 and end<=case['ticks'],'counterfactual boundary')
    keep=copy.deepcopy(case);keep['ticks']=end
    keep['transfers']=[list(x) for x in case['transfers'] if x[0]<end and not(x[0]==decision and x[1]==token_id)]
    src=grants.simulate(keep)['trace'][decision]['owners'][token_id]
    need(src is not None and destination in grants.neighbors(src,case['nodes']),'counterfactual owner/destination')
    transfer=copy.deepcopy(keep);transfer['transfers'].append([decision,token_id,src,destination]);transfer['transfers'].sort(key=lambda x:(x[0],x[1]))
    kr,ka=simulate_gated(keep,cheap[:end],full[:end]);tr,ta=simulate_gated(transfer,cheap[:end],full[:end])
    need(kr['boundaries'][:decision+1]==tr['boundaries'][:decision+1],'identical paid predecision output history')
    ke=evaluate(kr['readouts'][decision:end],labels[decision:end]);te=evaluate(tr['readouts'][decision:end],labels[decision:end])
    return dict(decision=decision,token_id=token_id,destination=destination,score_boundaries=list(range(decision+1,end+1)),
                keep_case=keep,transfer_case=transfer,keep=kr,transfer=tr,keep_full_accesses=ka,transfer_full_accesses=ta,
                keep_evaluation=ke,transfer_evaluation=te,NLL_gain_KEEPminusTRANSFER_nats=ke['NLL_total_nats']-te['NLL_total_nats'],
                scope='scripted fixture consequences, not a learned or deployable policy advantage')


def primary(output):
    cfg=configuration();output.mkdir(parents=True,exist_ok=False);head,dirty=repository_state(ROOT)
    cases=cfg['implementation_metadata']['fixed_sourcefree_cases'];rows=[];artifacts=[]
    for case in cases:
        cheap,full,labels=fixture(case);simulation,accesses=simulate_gated(case,cheap,full)
        folder=output/case['name'];folder.mkdir()
        streams={'requests.bin':simulation['controls']['request_stream'],'tokens.bin':simulation['controls']['token_stream'],
                 'outputs.bin':b''.join(bytes.fromhex(f['wire_hex']) for f in simulation['frames']),
                 'output_hops.bin':b''.join(bytes.fromhex(h['wire_hex']) for h in simulation['hops'])}
        for filename,wire in streams.items():
            with (folder/filename).open('xb') as f:f.write(wire)
            artifacts.append(evidence(folder/filename,'canonical fixture protocol stream'))
        rows.append(dict(case=case,cheap_q=cheap,full_q=full,labels=labels,simulation=simulation,full_accesses=accesses,evaluation=evaluate(simulation['readouts'],labels)))
    pairs=[]
    for name,b,tid,dst in [('three_unit_d0',4,0,1),('three_unit_d1',4,0,1),('colocation_multihop',8,1,1)]:
        case=next(c for c in cases if c['name']==name);cheap,full,labels=fixture(case)
        pairs.append(dict(parent_case=name,**counterfactual(case,cheap,full,labels,b,tid,dst)))
    write_exclusive_json(output/'cases.json',plain(dict(cases=rows,counterfactuals=pairs)))
    artifacts.append(evidence(output/'cases.json','all fixtures, outputs, legal full accesses, costs and paired branches'))
    report=dict(schema='autorole.delivered-inference-task-primary.v1',complete=True,config=evidence(CONFIG),case_count=len(rows),counterfactual_pairs=len(pairs),
                provenance=dict(commit=head,git_status=dirty.splitlines()),
                input_bindings=[evidence(CONFIG),evidence(PARENT)]+[evidence(ROOT/p,'committed instrument source') for p in CODE],artifacts=artifacts,
                source_numeric_values=0,source_members_opened=0,old_parameters_opened=0,native_or_policy_fits=0,
                scope='ordinary constructed-input task instrument, not native quality, learned policy, algorithm novelty, resource frontier or Goal completion',publication_goal_ACTIVE=True)
    need(sum(x['size_bytes'] for x in artifacts)+len(json.dumps(plain(report)))<8<<20,'derived output cap')
    write_exclusive_json(output/'result.json',plain(report));return report


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output-dir',type=Path,default=BASE/'primary');args=ap.parse_args()
    need(args.output_dir.resolve()==(BASE/'primary').resolve(),'fixed output path')
    r=primary(args.output_dir);print(json.dumps({k:r[k] for k in ('complete','case_count','counterfactual_pairs','native_or_policy_fits')}))


if __name__=='__main__':main()
