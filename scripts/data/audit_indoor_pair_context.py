#!/usr/bin/env python3
"""Fit a stronger plan-conditioned static control from retained train labels."""
from collections import defaultdict
from audit_indoor_exchange_static import main as run
from run_indoor_local_pair_prediction import candidates, ROOT

CONFIG=ROOT/'configs/tasks/indoor_pair_context_audit.yaml'


def key(row,a,b):
    return (a,b,tuple(n for n,x in enumerate(row['masks'][0]) if x and n!=a))


def analyze(parent):
    import numpy as np
    panels=parent['result']['panels'];groups={}
    for name,panel in panels.items():
        for r in panel['samples']:
            if r['step']+8>651:continue
            for i,a,b in candidates(r):
                unit=(name.split('_direct_')[0],r['step'],a,b)
                item=groups.setdefault(unit,dict(context=key(r,a,b),targets=[]))
                if item['context']!=key(r,a,b):raise ValueError('paired context mismatch')
                item['targets'].append(r['cumulative_mse'][0]-r['cumulative_mse'][i])
    if not groups or any(len(r['targets'])!=2 for r in groups.values()):raise ValueError('paired training required')
    contexts=defaultdict(list);pairs=defaultdict(list)
    for r in groups.values():
        y=float(np.mean(r['targets']));contexts[r['context']].append(y);pairs[r['context'][:2]].append(y)
    means={k:float(np.mean(v)) for k,v in contexts.items()}
    pairmeans={k:float(np.mean(v)) for k,v in pairs.items()}
    ev={}
    for name,panel in panels.items():
        decisions=[];errors=[]
        for r in panel['samples']:
            if r['step']<651:continue
            opts=list(candidates(r));u=[];v=[]
            for i,a,b in opts:
                p=means.get(key(r,a,b),pairmeans.get((a,b),0.))
                u.append(p);v.append(pairmeans.get((a,b),0.))
                errors.append(dict(step=r['step'],donor=a,recipient=b,context_seen=key(r,a,b) in means,
                    prediction=p,target=r['cumulative_mse'][0]-r['cumulative_mse'][i]))
            selected={}
            for rule,scores in [('context',u),('pair',v)]:
                j=int(np.argmax([0.]+scores));selected[rule]=opts[j-1][0] if j else 0
            selected['retain']=0
            decisions.append(dict(step=r['step'],choices=selected,
                losses={name:r['cumulative_mse'][i] for name,i in selected.items()}))
        m={k:float(np.mean([d['losses'][k] for d in decisions])) for k in ('retain','pair','context')}
        # Existing pair-only baseline must be reproduced, not silently replaced.
        old=parent['result']['prediction']['variants']['linear11']['calibration'][name]['means']
        if m['pair']!=old['static_pair_rule'] or m['retain']!=old['retain']:raise ValueError('baseline changed')
        ev[name]=dict(means=m,decisions=decisions,errors=errors,
                     beats_both=all(m['context']<m[k] for k in ('retain','pair')))
    return dict(fit_rows=len(groups),context_count=len(means),pair_count=len(pairmeans),
        rules=[dict(donor=k[0],recipient=k[1],other_reporters=list(k[2]),count=len(contexts[k]),mean=v)
               for k,v in sorted(means.items())],calibration=ev)


def main(argv=None):return run(argv,config=CONFIG,evaluator=analyze)


if __name__=='__main__':raise SystemExit(main())
