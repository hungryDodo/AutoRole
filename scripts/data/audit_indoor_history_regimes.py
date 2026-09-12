#!/usr/bin/env python3
"""Post-hoc causal-change strata; no model fitting or policy threshold tuning."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from run_indoor_spatial_received_covariance import ROOT,_sha,_inside_output,_exclusive_json

CONFIG=ROOT/'configs/tasks/indoor_history_regimes.yaml'


def change_score(history,is_actor):
    import numpy as np
    h=np.asarray(history);actor=np.asarray(is_actor)
    if h.ndim!=4 or h.shape[-1]!=3 or actor.shape!=h.shape[:2] or actor.dtype!=bool or not np.all(actor.sum(1)==1):
        raise ValueError('valid two-channel local history and one actor required')
    own=h[np.arange(len(h)),actor.argmax(1)]
    score=np.zeros(len(h));supported=np.zeros(len(h),bool)
    for i,row in enumerate(own):
        mask=row[:,-1]
        if not np.all((mask==0)|(mask==1)):raise ValueError('binary mask required')
        ids=np.flatnonzero(mask)
        if len(ids)<2:continue
        a,b=ids[-2:];delta=(row[b,:2].astype(float)-row[a,:2])/(b-a)
        if not np.isfinite(delta).all():raise ValueError('nonfinite observed change')
        score[i]=np.mean(delta**2);supported[i]=True
    return score,supported


def assign_regimes(score,supported,fit):
    import numpy as np
    score,supported,fit=map(np.asarray,(score,supported,fit))
    if not np.any(fit&supported):raise ValueError('no training support')
    edges=np.quantile(score[fit&supported],[.25,.5,.75])
    # Equal edge values go into the upper bin; empty bins remain explicit.
    groups=np.searchsorted(edges,score,side='right');groups[~supported]=-1
    return edges,groups


def analyze(arrays,parent):
    import numpy as np
    score,support=change_score(arrays['local'],arrays['is_actor'])
    edges,groups=assign_regimes(score,support,arrays['fit'])
    result=dict(edges=edges.tolist(),score_units='mean_squared_normalized_channel_change_per_replay_step_squared',
        rows=[dict(roster=int(s),step=int(t),actor=int(a),width=int(w),score=float(x),supported=bool(ok),
                   regime=int(g),fit=bool(f),calibration=bool(c)) for s,t,a,w,x,ok,g,f,c in zip(
            arrays['rosters'],arrays['steps'],arrays['actors'],arrays['widths'],score,support,groups,arrays['fit'],arrays['calibration'])],
        variants={})
    for name,variant in parent['result']['variants'].items():
        result['variants'][name]={}
        for panel,ev in variant['calibration'].items():
            roster=int(panel.split('_')[0]);ids=np.flatnonzero(arrays['calibration']&(arrays['rosters']==roster))
            if len(ids)!=len(ev['decisions']):raise ValueError('decision alignment changed')
            for idx,d in zip(ids,ev['decisions']):
                if (d['step'],d['actor'])!=(arrays['steps'][idx],arrays['actors'][idx]):raise ValueError('window mismatch')
            tables=[]
            for group in (-1,0,1,2,3):
                for width in (0,1,2,3):
                    rows=[d for idx,d in zip(ids,ev['decisions']) if groups[idx]==group and (width==0 or d['width']==width)]
                    means={k:float(np.mean([r[k] for r in rows])) if rows else None
                           for k in ('early','late','constant','learned','oracle')}
                    tables.append(dict(regime=group,width=width,count=len(rows),means=means,
                        oracle_gain_vs_constant=None if not rows else means['constant']-means['oracle'],
                        learned_gain_vs_constant=None if not rows else means['constant']-means['learned']))
            result['variants'][name][panel]=tables
    return result


def main(argv=None):
    import yaml
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    args=parser.parse_args(argv);content=CONFIG.read_bytes();cfg=yaml.safe_load(content)
    if not args.run:print(json.dumps(dict(ready=True,opens_native=False)));return 0
    output=_inside_output(ROOT/cfg['output_json'])
    for key in ('parent','arrays'):
        if _sha(ROOT/cfg[key])!=cfg[key+'_sha256']:raise ValueError(key+' changed')
    import numpy as np
    parent=json.loads((ROOT/cfg['parent']).read_text());started=time.perf_counter()
    with np.load(ROOT/cfg['arrays'],allow_pickle=False) as arrays:result=analyze(arrays,parent)
    if CONFIG.read_bytes()!=content:raise ValueError('design changed')
    _exclusive_json(output,dict(schema=cfg['schema'],config=cfg,result=result,elapsed_seconds=time.perf_counter()-started,
        provenance=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                        command=__import__('sys').argv,config_sha256=_sha(CONFIG))))
    print(json.dumps(dict(output=str(output),edges=result['edges'])));return 0


if __name__=='__main__':raise SystemExit(main())
