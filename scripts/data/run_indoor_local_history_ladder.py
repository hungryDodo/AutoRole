#!/usr/bin/env python3
"""Matched local/causal-global history training on frozen cumulative labels."""
import argparse
from copy import deepcopy
import io
import json
import os
import subprocess
import sys
import time

from run_indoor_local_window_prediction import ROOT,load_config as load_parent,score as score_linear
from run_indoor_local_timing import schedules
from run_indoor_local_timing_validation import verify_arrays
from run_indoor_spatial_received_covariance import _sha,_inside_output,_exclusive_json

CONFIG=ROOT/'configs/tasks/indoor_local_history_ladder.yaml'


def assemble(values,mesh,parent,cfg,pcfg,tc,pc):
    import numpy as np
    from autorole.data.local_history_context import window_contexts
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1) for s in range(13)] for r in range(13)],bool)
    pieces=[];targets=[];widths=[];steps=[];rosters=[];actors=[]
    for seed,models in parent['result']['panels'].items():
        rows=[v['windows'] for v in models.values()]
        if len(rows)!=2 or len(rows[0])!=len(rows[1]):raise ValueError('matched decoder rows required')
        for a,b in zip(*rows):
            if any(a[k]!=b[k] for k in ('step','actor','width','features')):raise ValueError('label alignment changed')
            losses=np.mean([a['cumulative_mse'],b['cumulative_mse']],0)
            targets.append([losses[0]-losses[i] if a['width']>i else 0. for i in (1,2)])
            widths.append(a['width']);steps.append(a['step']);rosters.append(int(seed));actors.append(a['actor'])
        pieces.append(window_contexts(values,schedules(len(values),int(seed),pc,tc)['periodic_staggered'],
            graph,rows[0],history_steps=cfg['history_steps']))
    arrays={k:np.concatenate([p[k] for p in pieces]).astype(np.float32 if k in cfg['modes'] else bool)
            for k in pieces[0]}
    arrays.update(targets=np.array(targets),widths=np.array(widths),steps=np.array(steps),
                  rosters=np.array(rosters),actors=np.array(actors))
    arrays['fit']=arrays['steps']+pcfg['horizon']<=pcfg['fit_cut']
    arrays['calibration']=arrays['steps']>=pcfg['fit_cut']
    if np.any(arrays['fit']&arrays['calibration']):raise ValueError('temporal overlap')
    return arrays


def train_and_score(arrays,parent,cfg):
    import numpy as np
    from autorole.data.local_history_model import fit_history_model,predict_history
    fit=arrays['fit'];w=arrays['widths'];result={}
    constants={int(k):v for k,v in parent['result']['prediction']['constants'].items()}
    for mode in cfg['modes']:
        for seed in cfg['seeds']:
            key=f'{mode}_{seed}'
            model,norm=fit_history_model(arrays[mode][fit],arrays['is_actor'][fit],arrays['one_hop'][fit],
                w[fit],arrays['targets'][fit],seed=seed,updates=cfg['updates'],batch_size=cfg['batch_size'],
                learning_rate=cfg['learning_rate'])
            if norm['parameters']!=4770 or len(norm['losses'])!=cfg['updates']:raise ValueError('model/budget changed')
            prediction=predict_history(model,norm,arrays[mode],arrays['is_actor'],arrays['one_hop'],w)
            arrays['prediction_'+key]=prediction
            record=dict(normalization=norm,weights={k:v.tolist() for k,v in model.state_dict().items()},
                        fit_errors={},calibration={})
            for i in (0,1):
                valid=fit&(w>i+1);y=arrays['targets'][valid,i];error=prediction[valid,i]-y
                record['fit_errors'][str(i+1)]=dict(mse=float(np.mean(error**2)),
                    r2=None if y.var()==0 else float(1-np.mean(error**2)/y.var()))
            for roster,models in parent['result']['panels'].items():
                ids=np.flatnonzero((arrays['rosters']==int(roster))&arrays['calibration'])
                for name,panel in models.items():
                    lookup={(r['step'],r['actor']):r for r in panel['windows']}
                    decisions=[];target_errors={}
                    for idx in ids:
                        row=lookup[(int(arrays['steps'][idx]),int(arrays['actors'][idx]))]
                        width=row['width'];loss=row['cumulative_mse']
                        selected=int(np.argmax(np.r_[0.,prediction[idx,:width-1]]))
                        decisions.append(dict(step=row['step'],actor=row['actor'],width=width,selected_offset=selected,
                            early=loss[0],late=loss[-1],constant=loss[constants[width]],learned=loss[selected],oracle=min(loss)))
                    means={k:float(np.mean([r[k] for r in decisions])) for k in ('early','late','constant','learned','oracle')}
                    old=parent['result']['prediction']['calibration'][roster+'_'+name]['means']
                    for k in ('early','late','constant','oracle'):
                        if means[k]!=old[k]:raise ValueError('static comparator changed')
                    for i in (1,2):
                        valid=[idx for idx in ids if w[idx]>i]
                        y=np.array([lookup[(int(arrays['steps'][idx]),int(arrays['actors'][idx]))]['cumulative_mse'][0]
                            -lookup[(int(arrays['steps'][idx]),int(arrays['actors'][idx]))]['cumulative_mse'][i] for idx in valid])
                        error=prediction[valid,i-1]-y
                        target_errors[str(i)]=dict(count=len(y),mse=float(np.mean(error**2)),
                            constant_mse=float(np.mean((norm['mean'][i-1]-y)**2)))
                    record['calibration'][roster+'_'+name]=dict(means=means,decisions=decisions,
                        target_errors=target_errors,beats_static=means['learned']<min(means[k] for k in ('early','late','constant')))
            result[key]=record
    return result


def main(argv=None):
    import yaml
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--allow-source-check',action='store_true')
    args=parser.parse_args(argv);content=CONFIG.read_bytes();cfg=yaml.safe_load(content)
    expected=dict(history_steps=26,modes=['local','causal_global'],seeds=[2026091217,2026091218],
                  hidden=32,updates=300,batch_size=256,learning_rate=.001,maximum_projection_seconds=120)
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('history design changed')
    pcfg,tc,pc,base,snapshots=load_parent();snapshots[CONFIG]=content
    if not args.allow_source_check:
        print(json.dumps(dict(ready=True,opens_source=False,writes_output=False)));return 0
    if any(os.environ.get(k)!='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    output,npz=(_inside_output(ROOT/cfg[k]) for k in ('output_json','output_npz'))
    if _sha(ROOT/cfg['parent_result'])!=cfg['parent_sha256']:raise ValueError('parent changed')
    parent=json.loads((ROOT/cfg['parent_result']).read_text())
    if parent['config']!=pcfg:raise ValueError('label design changed')
    sys.path.insert(0,str(ROOT/'src'))
    import numpy as np
    import torch
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    started=time.perf_counter();rng=np.random.default_rng(2026091213)
    values=rng.normal(size=(859,13,2));mesh,_=geometry_connected_radius(np.eye(13))
    stamp=time.perf_counter();synthetic=deepcopy(parent)
    for models in synthetic['result']['panels'].values():
        a,b=[m['windows'] for m in models.values()]
        for x,y in zip(a,b):
            features=rng.normal(size=11).tolist();x['features']=features;y['features']=features
            for row in (x,y):row['cumulative_mse']=(1+rng.random(row['width'])).tolist()
    synthetic['result']['prediction']=score_linear(synthetic['result']['panels'],pcfg)
    arrays=assemble(values,mesh,synthetic,cfg,pcfg,tc,pc)
    probe=train_and_score(arrays,synthetic,cfg);buffer=io.BytesIO();np.savez_compressed(buffer,**arrays)
    buffer.seek(0);verify_arrays(buffer,arrays);json.dumps(probe,allow_nan=False)
    estimate=1.5*(time.perf_counter()-stamp)
    print(json.dumps(dict(stage='sourcefree_cost',projected_seconds=estimate)),flush=True)
    result=dict(status='SOURCEFREE_COST_EXCEEDED',projected_seconds=estimate,variants={},held_opened=False,decoder_training=False)
    if estimate<=cfg['maximum_projection_seconds']:
        if _sha(ROOT/base['source_boundary'])!=base['source_boundary_sha256']:raise ValueError('source boundary changed')
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        source=load_development_campaign('Sample00');mesh,geometry=geometry_connected_radius(source.positions_m)
        if geometry!=parent['result']['geometry'] or not np.all(np.diff(source.local_timestamp_us)==10_000_000):raise ValueError('geometry/cadence changed')
        raw=np.stack([split_and_bin(getattr(source,n),30)[0] for n in pc['channels']],-1)[:859]
        norm=parent['result']['normalization'];values=(raw-norm['shared_channel_mean'])/norm['shared_channel_scale']
        arrays=assemble(values,mesh,parent,cfg,pcfg,tc,pc);variants=train_and_score(arrays,parent,cfg)
        npz.parent.mkdir(parents=True,exist_ok=True)
        with npz.open('xb') as stream:np.savez_compressed(stream,**arrays)
        verify_arrays(npz,arrays)
        result.update(status='HISTORY_INFORMATION_LADDER_COMPLETE',variants=variants,
            counts=dict(fit=int(arrays['fit'].sum()),calibration=int(arrays['calibration'].sum()),
                        embargo=int((~(arrays['fit']|arrays['calibration'])).sum())),
            array_artifact=dict(path=cfg['output_npz'],sha256=_sha(npz),size_bytes=npz.stat().st_size))
    if any(p.read_bytes()!=b for p,b in snapshots.items()):raise ValueError('config changed during run')
    _exclusive_json(output,dict(schema=cfg['schema'],config=cfg,result=result,elapsed_seconds=time.perf_counter()-started,
        provenance=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            git_status=subprocess.check_output(['git','status','--short'],text=True),command=sys.argv,
            configs={str(p.relative_to(ROOT)):_sha(p) for p in snapshots},torch_version=torch.__version__,numpy_version=np.__version__)))
    print(json.dumps(dict(status=result['status'],output=str(output))),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
