#!/usr/bin/env python3
"""Causal centralized reference on retained postassignment labels, not a local actor."""
import numpy as np
import yaml
from audit_indoor_exchange_static import ROOT, main as run
from autorole.data.local_risk import fit_signed_utility
from autorole.data.causal_pair_context import fit_reference, predict_reference

CONFIG = ROOT/'configs/tasks/indoor_persistent_reference.yaml'


def features(row, donor, recipient, mode='global'):
    x = np.asarray(row['features'], float)
    plan = np.asarray(row['planned_actions'])
    if x.shape != (13,12) or not np.isfinite(x).all():
        raise ValueError('expected finite predecision node features')
    if plan.shape != (26,13) or not np.isin(plan,[0,1]).all():
        raise ValueError('expected known assignment plan')
    if not (0 <= donor < 13 and 0 <= recipient < 13 and donor != recipient):
        raise ValueError('invalid endpoints')
    a = np.eye(13)[donor]; b = np.eye(13)[recipient]
    base = np.r_[x.ravel(),plan.ravel(),a,b]
    if mode == 'global':return base
    if mode == 'global_padded':return np.r_[base,np.zeros(24)]
    if mode == 'endpoint_conditioned':return np.r_[base,x[donor],x[recipient]]
    raise ValueError('unknown feature mode')


def candidates(row):
    return [(i,*pair) for i,pair in enumerate(row['pairs']) if pair is not None and row['feasible'][i]]


def analyze(parent, cfg=None):
    cfg = yaml.safe_load(CONFIG.read_bytes()) if cfg is None else cfg
    panels = parent['result']['panels']; fit_cycles = parent['config']['fit_cycles']
    groups = {}; calibration = {}
    for name,panel in panels.items():
        calibration[name] = []
        for row in panel['samples']:
            opts = candidates(row); xs = [features(row,a,b,cfg.get('feature_mode','global')) for _,a,b in opts]
            if row['cycle'] in fit_cycles:
                for (i,a,b),x in zip(opts,xs):
                    key = (name.split('_direct_')[0],row['step'],a,b)
                    item = groups.setdefault(key,dict(x=x,targets=[]))
                    if not np.array_equal(item['x'],x):raise ValueError('paired input mismatch')
                    item['targets'].append(row['means'][0]-row['means'][i])
            else:
                calibration[name].append((row,opts,xs))
    if not groups or any(len(v['targets'])!=2 for v in groups.values()):
        raise ValueError('two paired decoder targets required')
    x = np.array([v['x'] for v in groups.values()]); y = np.array([np.mean(v['targets']) for v in groups.values()])
    linear = fit_signed_utility(x,y,alpha=cfg['alpha'])
    models = [('linear',linear.predict,linear.to_dict())]
    for seed in cfg['seeds']:
        model,meta = fit_reference(x,y,seed=seed,updates=cfg['updates'],batch_size=cfg['batch_size'])
        models.append((f'mlp_{seed}',lambda z,m=model,s=meta:predict_reference(m,s,z),meta))
    result = {}
    for name,predict,meta in models:
        ev = {}
        for key,rows in calibration.items():
            decisions = []
            for row,opts,xs in rows:
                pred = predict(xs) if xs else np.array([])
                j = int(np.argmax(np.r_[0.,pred])); choice = opts[j-1][0] if j else 0
                fixed = panels[key]['static_choice']
                fixed = fixed if row['feasible'][fixed] else 0
                decisions.append(dict(step=row['step'],choice=choice,predictions=np.asarray(pred).tolist(),
                    candidates=[i for i,_,_ in opts],loss=row['means'][choice],retain=row['means'][0],
                    fixed=row['means'][fixed],oracle=min(v for v,ok in zip(row['means'],row['feasible']) if ok)))
            means = {k:float(np.mean([d[k] for d in decisions])) for k in ('loss','retain','fixed','oracle')}
            ev[key] = dict(means=means,beats_both=means['loss']<min(means['retain'],means['fixed']),decisions=decisions)
        result[name] = dict(model=meta,fit_rows=len(x),input_features=x.shape[1],
            train_mse=float(np.mean((predict(x)-y)**2)),calibration=ev)
    return result


def main(argv=None):
    return run(argv,config=CONFIG,evaluator=analyze)


if __name__ == '__main__':raise SystemExit(main())
