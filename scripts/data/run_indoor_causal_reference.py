#!/usr/bin/env python3
"""Retained paired information and time-context ablation."""
import numpy as np
import yaml
from audit_indoor_exchange_static import main as run
from run_indoor_local_pair_prediction import ROOT,candidates
from autorole.data.causal_pair_context import context_features,fit_reference,predict_reference

CONFIG=ROOT/'configs/tasks/indoor_causal_reference.yaml'


def analyze(parent):
    cfg=yaml.safe_load(CONFIG.read_bytes());panels=parent['result']['panels'];result={}
    original=parent['result']['prediction']['variants']['linear11']['calibration']
    for mode in cfg['modes']:
        groups={};cal={}
        for name,panel in panels.items():
            rows=sorted(panel['samples'],key=lambda r:r['step']);cal[name]=[]
            for t,row in enumerate(rows):
                if row['step']+8>651 and row['step']<651:continue
                opts=list(candidates(row));xs=[]
                for i,a,b in opts:
                    x=context_features(rows,t,a,b,mode,history=cfg['history']);xs.append(x)
                    if row['step']+8<=651:
                        key=(name.split('_direct_')[0],row['step'],a,b)
                        item=groups.setdefault(key,dict(x=x,ys=[]))
                        if not np.array_equal(item['x'],x):raise ValueError('paired feature mismatch')
                        item['ys'].append(row['cumulative_mse'][0]-row['cumulative_mse'][i])
                if row['step']>=651:cal[name].append((row,opts,xs))
        if any(len(g['ys'])!=2 for g in groups.values()):raise ValueError('two decoder labels required')
        x=np.array([g['x'] for g in groups.values()]);y=np.array([np.mean(g['ys']) for g in groups.values()])
        for seed in cfg['seeds']:
            model,meta=fit_reference(x,y,seed=seed,updates=cfg['updates'],batch_size=cfg['batch_size'])
            ev={}
            for name,windows in cal.items():
                decisions=[];errors=[]
                for row,opts,xs in windows:
                    pred=predict_reference(model,meta,xs) if xs else []
                    j=int(np.argmax(np.r_[0.,pred]));chosen=opts[j-1][0] if j else 0
                    decisions.append(dict(step=row['step'],choice=chosen,loss=row['cumulative_mse'][chosen]))
                    errors.extend(dict(step=row['step'],donor=a,recipient=b,prediction=float(p),
                        target=row['cumulative_mse'][0]-row['cumulative_mse'][i]) for (i,a,b),p in zip(opts,pred))
                loss=float(np.mean([r['loss'] for r in decisions]));baseline=original[name]['means']
                ev[name]=dict(loss=loss,baselines={k:baseline[k] for k in ('retain','static_pair_rule','oracle')},
                    beats_both=all(loss<baseline[k] for k in ('retain','static_pair_rule')),decisions=decisions,errors=errors)
            result[f'{mode}_{seed}']=dict(model=meta,fit_rows=len(x),
                train_mse=float(np.mean((predict_reference(model,meta,x)-y)**2)),calibration=ev)
    return result


def main(argv=None):return run(argv,config=CONFIG,evaluator=analyze)


if __name__=='__main__':raise SystemExit(main())
