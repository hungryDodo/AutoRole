#!/usr/bin/env python3
"""Received-past predictive distribution versus mean-path assignment reference."""
import json
import numpy as np
import yaml
from run_indoor_local_timing import ROOT, load_config as load_timing, schedules
from run_indoor_local_window_opportunity import main as run
from run_indoor_spatial_received_covariance import _sha
from autorole.data.conditional_trajectory import ReceivedGaussianPrior, fit_training_dynamics, fit_level_dynamics, sample_prior_trajectories
from autorole.data.local_receipt_history import LocalReceiptHistory
from autorole.data.persistent_reporting import persistent_losses, persistent_draw_losses

CONFIG = ROOT/'configs/tasks/indoor_predictive_assignment.yaml'


def load_config():
    raw=CONFIG.read_bytes();cfg=yaml.safe_load(raw)
    expected=dict(segment_start=0,segment_steps=859,cycles=[21,23],sourcefree_cycles=[1],
        fit_cut=495,sourcefree_fit_cut=20,horizon=52,assignment_steps=26,draws=4)
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('predictive design changed')
    if _sha(ROOT/cfg['label_parent'])!=cfg['label_parent_sha256']:raise ValueError('label parent changed')
    tc,pc,base,snapshots=load_timing();snapshots[CONFIG]=raw
    return cfg,tc,pc,base,snapshots


def forecast(beliefs,fits,step,horizon,draws,seed):
    rng=np.random.default_rng(seed);channels=[]
    for belief,fit in zip(beliefs,fits):
        mean,covariance=belief.decision_view(step);d=len(mean);n=len(fit['observation'])
        args=(mean,covariance,fit['transition'],fit['process_covariance'],fit['observation'])
        samples=sample_prior_trajectories(*args,rng.normal(size=(draws,d)),
            rng.normal(size=(draws,horizon-1,d)),observation_covariance=fit['observation_covariance'],
            observation_normals=rng.normal(size=(draws,horizon,n)))
        average=sample_prior_trajectories(*args,np.zeros((1,d)),np.zeros((1,horizon-1,d)))
        channels.append(np.concatenate((average,samples),axis=0))
    return np.stack(channels,axis=-1)


def nested_forecast(beliefs,fits,step,horizon,draws,seed):
    if not isinstance(draws,int) or draws<4 or draws%4:raise ValueError('four-draw chunks required')
    chunks=[forecast(beliefs,fits,step,horizon,4,seed+104729*i) for i in range(draws//4)]
    return np.concatenate([chunks[0]]+[x[1:] for x in chunks[1:]],axis=0)


def panel(values,mesh,models,cfg,tc,pc,*,forecast_sampler=None):
    import torch
    from autorole.data.local_set_decoder import snapshot_batch
    from autorole.data.local_action_utility import _schedule_losses
    native=len(values)==cfg['segment_steps'];cut=cfg['fit_cut'] if native else cfg['sourcefree_fit_cut']
    starts={1+26*c for c in cfg['cycles']}
    if min(starts)<cut:raise ValueError('planning precedes dynamics fit boundary')
    mode=cfg.get('dynamics_model','increment_ar2')
    if mode not in ('increment_ar2','level_ar2'):raise ValueError('unknown dynamics model')
    fitter=fit_level_dynamics if mode=='level_ar2' else fit_training_dynamics
    fits=[fitter(values[:cut,:,c]) for c in range(2)]
    saved=json.loads((ROOT/cfg['label_parent']).read_text())['result']['panels'] if native else None
    old=(json.loads((ROOT/cfg['prefix_parent']).read_text())['result']['panels']
         if native and cfg.get('batched') and mode=='increment_ar2' else None)
    if old is not None and fits!=old['fits']:raise ValueError('prefix dynamics fit changed')
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1) for s in range(13)] for r in range(13)],bool)
    result={};budget=dict(credit_period=13,credit_refill=3,credit_capacity=tc['credit_capacity'])
    for seed in pc['roster_seeds']:
        for arm in cfg['arms']:
            actions=schedules(len(values),seed,pc,tc)[arm]
            histories=[LocalReceiptHistory(2,12) for _ in range(13)]
            beliefs=[ReceivedGaussianPrior(**{k:f[k] for k in ('mean','covariance','transition',
                'process_covariance','measurement_variance')}) for f in fits]
            for step in range(max(starts)+1):
                if step in starts:
                    sample=nested_forecast if cfg.get('batched') else forecast
                    paths=(forecast_sampler or sample)(beliefs,fits,step,cfg['horizon'],cfg['draws'],cfg['seed']+step)
                    # Shared physical future paths for every candidate AND decoder.
                    for name,model in models.items():
                        if '_peer_' not in name:continue
                        def predict(rows):
                            with torch.no_grad():return model(snapshot_batch(rows,2,12))[0].numpy()
                        if cfg.get('batched'):
                            pairs,valid,losses=persistent_draw_losses(histories,step,paths,actions,graph,predict,
                                assignment_steps=cfg['assignment_steps'],**budget)
                            if not all(valid):raise ValueError('pilot expects all candidate plans feasible')
                            scores=[[float(x.mean()) for x in draw] for draw in losses]
                        else:
                            scores=[]
                            for path in paths:
                                pairs,valid,losses=persistent_losses(histories,step,path,actions,graph,predict,
                                    assignment_steps=cfg['assignment_steps'],**budget)
                                if not all(valid):raise ValueError('pilot expects all candidate plans feasible')
                                scores.append([float(x.mean()) for x in losses])
                        choices=[int(np.argmin(scores[0])),int(np.argmin(np.mean(scores[1:],axis=0)))]
                        key=f'{seed}_{arm}_{name}'
                        prefixes={str(n):int(np.argmin(np.mean(scores[1:1+n],axis=0)))
                                  for n in cfg.get('prefix_draws',[]) }
                        if old is not None:
                            prior=next(r for r in old['windows'][key] if r['step']==step)
                            prefix=5 if forecast_sampler is None else 1
                            np.testing.assert_array_equal(paths[:prefix],prior['forecast_paths'][:prefix])
                            np.testing.assert_allclose(scores[:prefix],prior['scores'][:prefix],rtol=2e-6,atol=2e-6)
                            if choices[0]!=prior['choices'][0] or (forecast_sampler is None and prefixes['4']!=prior['choices'][1]):
                                raise ValueError('batch changed original action choices')
                        if native:
                            parent=saved[key];row=next(r for r in parent['samples'] if r['step']==step)
                            if row['pairs']!=[list(p) if p else None for p in pairs]:raise ValueError('candidate mapping changed')
                            actual=row['means'];fixed=parent['static_choice']
                            baseline=_schedule_losses(histories,step,values[step:step+cfg['horizon']],
                                actions[step:step+cfg['horizon']],graph,predict)
                            np.testing.assert_array_equal(baseline,row['losses'][0])
                        else:
                            _,_,losses=persistent_losses(histories,step,values[step:step+cfg['horizon']],
                                actions,graph,predict,assignment_steps=cfg['assignment_steps'],**budget)
                            actual=[float(x.mean()) for x in losses];fixed=0
                        result.setdefault(key,[]).append(dict(step=step,pairs=pairs,scores=scores,choices=choices,
                            actual_losses=actual,retain=actual[0],fixed=actual[fixed],oracle=min(actual),
                            selected_losses=[actual[i] for i in choices],forecast_paths=paths.tolist()))
                        if prefixes:
                            result[key][-1].update(prefix_choices=prefixes,
                                prefix_losses={n:actual[i] for n,i in prefixes.items()})
                selected=np.flatnonzero(actions[step])
                for c,belief in enumerate(beliefs):belief.advance_receipts(step,selected,values[step,selected,c])
                for n,h in enumerate(histories):
                    h.advance(step,values[step,n] if actions[step,n] else None,
                        [] if step==0 else [(int(j),values[step,j]) for j in np.flatnonzero(graph[n]&actions[step])])
    return dict(fits=fits,windows=result)


def main(argv=None):return run(argv,design_loader=load_config,evaluator=panel)


if __name__=='__main__':raise SystemExit(main())
