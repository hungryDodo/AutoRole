#!/usr/bin/env python3
"""Capacity versus receipt-pairing diagnostic, reusing frozen cumulative labels."""
import argparse
from copy import deepcopy
import json
import os
import subprocess
import sys
import time

from run_indoor_local_window_prediction import ROOT, load_config as load_parent, score
from run_indoor_local_timing import schedules
from run_indoor_spatial_received_covariance import _sha, _inside_output, _exclusive_json

CONFIG=ROOT/'configs/tasks/indoor_local_window_pairing.yaml'


def feature_map(mode):
    import numpy as np
    from autorole.data.local_window_utility import _features,age_pair_features
    if mode=='summary_quadratic':
        def transform(row):
            x=_features(row)
            return np.r_[x,[x[i]*x[j] for i in range(12) for j in range(i,12)]]
        return transform
    if mode not in ('age_paired','age_marginal_product'):raise ValueError('unknown representation')
    return lambda row:age_pair_features(row,paired=mode=='age_paired')


def recover(panels,values,mesh,pc,tc):
    import numpy as np
    from autorole.data.local_window_utility import recover_window_receipts
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1)
                     for s in range(13)] for r in range(13)],bool)
    panels=deepcopy(panels)
    for seed,models in panels.items():
        rows=next(iter(models.values()))['windows']
        receipts=recover_window_receipts(values,schedules(len(values),int(seed),pc,tc)['periodic_staggered'],
            graph,rows,bootstrap_receipts=True)
        for model in models.values():
            if len(model['windows'])!=len(receipts):raise ValueError('row count changed')
            for row,receipt in zip(model['windows'],receipts):
                if any(row[k]!=receipt[k] for k in ('step','actor','features')):
                    raise ValueError('historical summary/order mismatch')
                row['peer_tokens']=receipt['peer_tokens']
    return panels


def evaluate(panels,cfg,pcfg):
    import numpy as np
    variants={}
    for mode in cfg['modes']:
        transform=feature_map(mode);result=score(panels,pcfg,feature_fn=transform)
        result['coefficients_per_offset']={k:len(v['weights']) for k,v in result['models'].items()}
        fit=[]
        for models in panels.values():
            a,b=[m['windows'] for m in models.values()]
            fit.extend({**x,'cumulative_mse':np.mean([x['cumulative_mse'],y['cumulative_mse']],0)}
                for x,y in zip(a,b) if x['step']+pcfg['horizon']<=pcfg['fit_cut'])
        result['fit_errors']={}
        for offset in (1,2):
            rows=[r for r in fit if r['width']>offset];x=np.array([transform(r) for r in rows])
            y=np.array([r['cumulative_mse'][0]-r['cumulative_mse'][offset] for r in rows])
            m=result['models'][str(offset)];p=((x-m['mean'])/m['scale'])@m['weights'][1:]+m['weights'][0]
            result['fit_errors'][str(offset)]=dict(rows=len(y),mse=float(np.mean((p-y)**2)),
                r2=None if y.var()==0 else float(1-np.mean((p-y)**2)/y.var()))
        variants[mode]=result
    return variants


def main(argv=None):
    import yaml
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--allow-source-check',action='store_true')
    args=parser.parse_args(argv);content=CONFIG.read_bytes();cfg=yaml.safe_load(content)
    if (cfg['modes']!=['summary_quadratic','age_paired','age_marginal_product'] or cfg['half_lives']!=[1,4,16]
            or cfg['ridge_alpha']!=.001 or cfg['maximum_projection_seconds']!=60):raise ValueError('design changed')
    pcfg,tc,pc,base,snapshots=load_parent();snapshots[CONFIG]=content
    if not args.allow_source_check:
        print(json.dumps(dict(ready=True,opens_source=False,writes_output=False)));return 0
    if any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    output=_inside_output(ROOT/cfg['output_json'])
    if _sha(ROOT/cfg['parent_result'])!=cfg['parent_sha256']:raise ValueError('parent changed')
    parent=json.loads((ROOT/cfg['parent_result']).read_text())
    if parent['config']!=pcfg:raise ValueError('label config changed')
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    from autorole.data.local_receipt_history import LocalReceiptHistory
    from autorole.data.local_risk import risk_features
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    started=time.perf_counter();rng=np.random.default_rng(2026091213)
    values=rng.normal(size=(859,13,2));mesh,_=geometry_connected_radius(np.eye(13))
    graph=~np.eye(13,dtype=bool);synthetic={}
    for seed in pc['roster_seeds']:
        actions=schedules(859,seed,pc,tc)['periodic_staggered'];histories=[LocalReceiptHistory(2,12) for _ in range(13)];rows=[]
        for t in range(859):
            if t>0 and (t-1)//26 in pcfg['cycles']:
                for actor in np.flatnonzero(actions[t]):
                    width=min(3,26-(t-1)%26)
                    rows.append(dict(step=t,actor=int(actor),width=width,
                        features=risk_features(histories[actor].decision_view(t)).tolist(),
                        cumulative_mse=(1+rng.random(width)).tolist()))
            for r,h in enumerate(histories):h.advance(t,values[t,r] if actions[t,r] else None,
                [(int(s),values[t,s]) for s in np.flatnonzero(graph[r]&actions[t])])
        synthetic[str(seed)]={n:{'windows':deepcopy(rows)} for n in ('peer1','peer2')}
    stamp=time.perf_counter();probe=recover(synthetic,values,mesh,pc,tc)
    json.dumps(evaluate(probe,cfg,pcfg),allow_nan=False)
    estimate=1.5*(time.perf_counter()-stamp)
    print(json.dumps(dict(stage='sourcefree_cost',projected_seconds=estimate)),flush=True)
    result=dict(status='SOURCEFREE_COST_EXCEEDED',projected_seconds=estimate,variants={},decoder_execution=False)
    if estimate<=cfg['maximum_projection_seconds']:
        if _sha(ROOT/base['source_boundary'])!=base['source_boundary_sha256']:raise ValueError('source boundary changed')
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        source=load_development_campaign('Sample00');mesh,geometry=geometry_connected_radius(source.positions_m)
        if geometry!=parent['result']['geometry'] or not np.all(np.diff(source.local_timestamp_us)==10_000_000):raise ValueError('geometry/cadence changed')
        raw=np.stack([split_and_bin(getattr(source,n),30)[0] for n in pc['channels']],-1)[:859]
        norm=parent['result']['normalization'];values=(raw-norm['shared_channel_mean'])/norm['shared_channel_scale']
        panels=recover(parent['result']['panels'],values,mesh,pc,tc)
        if json.loads(json.dumps(score(panels,pcfg)))!=parent['result']['prediction']:
            raise ValueError('old linear score not exact')
        result.update(status='WINDOW_PAIRING_DIAGNOSTIC_COMPLETE',variants=evaluate(panels,cfg,pcfg),
            recovered_receipts={s:[{k:r[k] for k in ('step','actor','peer_tokens')} for r in next(iter(ms.values()))['windows']]
                                for s,ms in panels.items()},old_linear_exact=True)
    if any(p.read_bytes()!=b for p,b in snapshots.items()):raise ValueError('config changed during run')
    _exclusive_json(output,dict(schema=cfg['schema'],config=cfg,result=result,elapsed_seconds=time.perf_counter()-started,
        provenance=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            git_status=subprocess.check_output(['git','status','--short'],text=True),command=sys.argv,
            config_sha256=_sha(CONFIG),numpy_version=np.__version__)))
    print(json.dumps(dict(status=result['status'],output=str(output))),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
