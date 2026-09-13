#!/usr/bin/env python3
"""Paired train-residual block/order-destruction planning pilot."""
import numpy as np
import yaml
from run_indoor_predictive_convergence import load_config as load_parent
from run_indoor_predictive_assignment import ROOT,panel,forecast,_sha
from run_indoor_local_window_opportunity import main as run
from autorole.data.conditional_trajectory import residual_block_paths,residual_block_indices,_root

CONFIG=ROOT/'configs/tasks/indoor_block_predictive.yaml'


def block_forecast(beliefs,fits,residuals,step,horizon,draws,seed,*,shuffle=False):
    if draws<4 or draws%4:raise ValueError('four-draw chunks required')
    chunks=[];record=[]
    mean=forecast(beliefs,fits,step,horizon,4,seed)[:1]
    for chunk in range(draws//4):
        rng=np.random.default_rng(seed+104729*chunk);channels=[]
        for c,(belief,fit,residual) in enumerate(zip(beliefs,fits,residuals)):
            mu,p=belief.decision_view(step);d=len(mu);n=len(fit['observation'])
            z=rng.normal(size=(4,d))
            rng.normal(size=(4,horizon-1,d))  # preserve454 initial/measurement tapes
            measurement=rng.normal(size=(4,horizon,n))
            ordered,permuted=residual_block_indices(len(residual),horizon-1,4,seed+104729*chunk+1009*(c+1))
            indices=permuted if shuffle else ordered
            driving=np.vstack((np.eye(n),np.eye(n),np.zeros((n,n))))
            paths=residual_block_paths(mu,p,fit['transition'],fit['observation'],z,residual,indices,driving)
            paths+=measurement@_root(fit['observation_covariance'],'observation_covariance',n).T
            channels.append(paths);record.append(dict(chunk=chunk,channel=c,indices=indices.tolist()))
        chunks.append(np.stack(channels,axis=-1))
    return np.concatenate([mean]+chunks,axis=0),record


def paired_panel(values,mesh,models,cfg,tc,pc):
    from autorole.data.conditional_trajectory import fit_training_dynamics
    native=len(values)==cfg['segment_steps'];cfg=dict(cfg)
    if not native:cfg['horizon']=26
    cut=cfg['fit_cut'] if native else cfg['sourcefree_fit_cut']
    residuals=[]
    for c in range(2):
        fit=fit_training_dynamics(values[:cut,:,c]);a,b=fit['coefficients'];delta=np.diff(values[:cut,:,c],axis=0)
        e=delta[2:]-a*delta[1:-1]-b*delta[:-2];residuals.append(e-e.mean(0))
    outputs={}
    for treatment in ('ordered','shuffled'):
        indices=[]
        def sample(beliefs,fits,step,horizon,draws,seed):
            paths,trace=block_forecast(beliefs,fits,residuals,step,horizon,draws,seed,shuffle=treatment=='shuffled')
            indices.append(dict(step=step,trace=trace));return paths
        outputs[treatment]=panel(values,mesh,models,cfg,tc,pc,forecast_sampler=sample)
        outputs[treatment]['block_indices']=indices
    outputs['centered_train_residuals']=[e.tolist() for e in residuals]
    return outputs


def load_config():
    cfg,tc,pc,base,snapshots=load_parent();raw=CONFIG.read_bytes();overlay=yaml.safe_load(raw)
    if _sha(ROOT/overlay['comparator_result'])!=overlay['comparator_sha256']:raise ValueError('comparator changed')
    cfg.update(overlay);snapshots[CONFIG]=raw
    return cfg,tc,pc,base,snapshots


if __name__=='__main__':raise SystemExit(run(design_loader=load_config,evaluator=paired_panel))
