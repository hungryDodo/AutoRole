#!/usr/bin/env python3
"""Frozen-context local cumulative timing predictability with temporal embargo."""
from run_indoor_local_window_opportunity import ROOT, collect, main as run_base
from run_indoor_local_timing import load_config as load_timing, schedules

CONFIG = ROOT / 'configs/tasks/indoor_local_window_prediction.yaml'


def load_config():
    import yaml
    content = CONFIG.read_bytes(); cfg = yaml.safe_load(content)
    expected = dict(id='indoor_local_window_prediction_v1', segment_start=0, segment_steps=859,
        cycles=list(range(1,32)), window_width=3, horizon=8, fit_cut=651, ridge_alpha=.001,
        sourcefree_steps=105, sourcefree_cycles=[1,2], maximum_projection_seconds=600)
    if any(cfg.get(k)!=v for k,v in expected.items()): raise ValueError('prediction design changed')
    tc,pc,base,snapshots = load_timing(); snapshots[CONFIG] = content
    return cfg,tc,pc,base,snapshots


def panel(values, mesh, models, cfg, tc, pc):
    import numpy as np
    import torch
    from autorole.data.local_set_decoder import snapshot_batch
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1)
                     for s in range(13)] for r in range(13)],bool)
    result={}
    for seed in pc['roster_seeds']:
        actions=schedules(len(values),seed,pc,tc)['periodic_staggered']
        result[str(seed)]={}
        for name,model in models.items():
            if '_peer_' not in name: continue
            def predict(rows):
                with torch.no_grad(): return model(snapshot_batch(rows,2,12))[0].numpy()
            rows=collect(values,actions,graph,predict,cfg,include_features=True,retain_losses=False)
            if rows['count']!=78*len(cfg['cycles']): raise ValueError('window count changed')
            result[str(seed)][name]=rows
    if len(result)!=2 or any(len(v)!=2 for v in result.values()): raise ValueError('four panels required')
    return result


def score(panels,cfg, *, feature_fn=None):
    import numpy as np
    from autorole.data.local_window_utility import temporal_partition,fit_window_policy,evaluate_window_policy,_features
    if feature_fn is None: feature_fn=_features
    pooled=[]; partition_counts={}
    for seed,models in panels.items():
        rows=[m['windows'] for m in models.values()]
        if len(rows)!=2 or len(rows[0])!=len(rows[1]): raise ValueError('two matched label models required')
        averaged=[]
        for a,b in zip(*rows):
            if any(a[k]!=b[k] for k in ('step','actor','width','features')):
                raise ValueError('decoder label features/order differ')
            averaged.append({**a,'cumulative_mse':np.mean([a['cumulative_mse'],b['cumulative_mse']],0).tolist()})
        fit,cal,excluded=temporal_partition(averaged,cut=cfg['fit_cut'],horizon=cfg['horizon'])
        pooled.extend(fit)
        partition_counts[seed]=dict(fit=len(fit),calibration=len(cal),
            excluded=[dict(step=r['step'],actor=r['actor']) for r in excluded])
    models,constants=fit_window_policy(pooled,alpha=cfg['ridge_alpha'],feature_fn=feature_fn)
    output=dict(models={str(k):v.to_dict() for k,v in models.items()},constants=constants,
                pooled_fit_rows=len(pooled),partitions=partition_counts,calibration={})
    means={i:float(np.mean([r['cumulative_mse'][0]-r['cumulative_mse'][i]
                           for r in pooled if r['width']>i])) for i in (1,2)}
    for seed,panel_models in panels.items():
        for name,record in panel_models.items():
            _,cal,_=temporal_partition(record['windows'],cut=cfg['fit_cut'],horizon=cfg['horizon'])
            result=evaluate_window_policy(cal,models,constants,feature_fn=feature_fn)
            result['signed_target_errors']={}
            for i in (1,2):
                eligible=[r for r in cal if r['width']>i]
                x=np.array([feature_fn(r) for r in eligible])
                y=np.array([r['cumulative_mse'][0]-r['cumulative_mse'][i] for r in eligible])
                prediction=models[i].predict(x)
                result['signed_target_errors'][str(i)]=dict(count=len(y),
                    mse=float(np.mean((prediction-y)**2)),constant_mse=float(np.mean((means[i]-y)**2)))
            output['calibration'][seed+'_'+name]=result
    return output


def main(argv=None):
    return run_base(argv,design_loader=load_config,evaluator=panel,finalize=score)


if __name__=='__main__': raise SystemExit(main())
