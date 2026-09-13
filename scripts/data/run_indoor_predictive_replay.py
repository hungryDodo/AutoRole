#!/usr/bin/env python3
"""Continuous causal predictive assignment and outcome-free matched controls."""
from dataclasses import asdict
import json
import numpy as np
import yaml
from run_indoor_predictive_convergence import load_config as load_parent
from run_indoor_predictive_assignment import ROOT,nested_forecast,_sha
from run_indoor_persistent_replay import compose,request_pairs
from run_indoor_local_timing import schedules
from run_indoor_local_window_opportunity import main as run
from autorole.data.conditional_trajectory import ReceivedGaussianPrior,fit_training_dynamics
from autorole.data.local_receipt_history import LocalReceiptHistory
from autorole.data.persistent_reporting import select_predictive_transfer,reporting_budget_audit

CONFIG=ROOT/'configs/tasks/indoor_predictive_replay.yaml'


def sequential_actions(values,actions,graph,predict,fits,starts,*,horizon,assignment_steps,
                       draws,seed,budget,sampler=nested_forecast):
    if (starts!=sorted(set(starts)) or not starts or
            min(starts)<max(f['train_rows'] for f in fits)):
        raise ValueError('distinct ordered decisions after dynamics training required')
    work=actions.copy();nodes=work.shape[1];channels=values.shape[2]
    histories=[LocalReceiptHistory(channels,nodes-1) for _ in range(nodes)]
    beliefs=[ReceivedGaussianPrior(**{k:f[k] for k in ('mean','covariance','transition',
        'process_covariance','measurement_variance')}) for f in fits]
    trace=[]
    for step in range(len(values)):
        if step in starts:
            paths=sampler(beliefs,fits,step,horizon,draws,seed+step)
            work,decision=select_predictive_transfer(histories,step,paths,work,graph,predict,
                assignment_steps=assignment_steps,**budget)
            decision['forecast_paths']=paths.tolist();trace.append(decision)
        # No current outcome is accessed until the current action is committed.
        selected=np.flatnonzero(work[step])
        for c,belief in enumerate(beliefs):belief.advance_receipts(step,selected,values[step,selected,c])
        for n,h in enumerate(histories):
            h.advance(step,values[step,n] if work[step,n] else None,
                [] if step==0 else [(int(j),values[step,j]) for j in np.flatnonzero(graph[n]&work[step])])
    return work,trace


def panel(values,mesh,models,cfg,tc,pc):
    import torch
    from autorole.data.local_control_loop import run_local_control
    from autorole.data.local_set_decoder import snapshot_batch
    from run_indoor_local_control import static_policies
    native=len(values)==cfg['segment_steps'];cut=cfg['fit_cut'] if native else cfg['sourcefree_fit_cut']
    fits=[fit_training_dynamics(values[:cut,:,c]) for c in range(2)]
    labels=json.loads((ROOT/cfg['label_parent']).read_text())['result']['panels'] if native else None
    reference=json.loads((ROOT/cfg['comparator_result']).read_text())['result']['panels'] if native else None
    starts=[1+26*c for c in cfg['cycles']];first=starts[0];last=starts[-1]+cfg['assignment_steps']
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1) for s in range(13)] for r in range(13)],bool)
    budget=dict(credit_period=13,credit_refill=3,credit_capacity=tc['credit_capacity']);outputs={}
    assigned=np.zeros(len(values),bool)
    for step in starts:assigned[step:step+cfg['assignment_steps']]=True
    for roster in pc['roster_seeds']:
        for arm in cfg['arms']:
            base=schedules(len(values),roster,pc,tc)[arm]
            for name,model in models.items():
                if '_peer_' not in name:continue
                key=f'{roster}_{arm}_{name}';outputs[key]={}
                def predict(rows):
                    with torch.no_grad():return model(snapshot_batch(rows,2,12))[0].numpy()
                for method in cfg['methods']:
                    if method=='gaussian':
                        actions,trace=sequential_actions(values,base,graph,predict,fits,starts,
                            horizon=cfg['horizon'],assignment_steps=cfg['assignment_steps'],draws=cfg['draws'],
                            seed=cfg['seed'],budget=budget)
                        if native:
                            prior=reference['windows'][key][0]
                            np.testing.assert_array_equal(trace[0]['forecast_paths'],prior['forecast_paths'])
                            np.testing.assert_allclose(trace[0]['scores'],prior['scores'],rtol=2e-6,atol=2e-6)
                            if trace[0]['selected']!=prior['prefix_choices']['16']:raise ValueError('first decision changed')
                    else:
                        requests=request_pairs(labels[key],method,len(starts)) if native else [None]*len(starts)
                        actions,trace=compose(base,graph,cfg['cycles'],requests,tc['credit_capacity'])
                    replay=run_local_control(values,static_policies(actions),mesh,**budget)
                    predictions=np.array([predict([replay.snapshots[n][t] for n in range(13)]) for t in range(len(values))])
                    losses=(predictions-values)**2
                    if native and method=='retain':
                        for row in labels[key]['samples']:
                            np.testing.assert_array_equal(losses[row['step']:row['step']+52],row['losses'][0])
                    outputs[key][method]=dict(actions=actions.tolist(),trace=trace,losses=losses.tolist(),
                        costs=asdict(replay.costs),budget=reporting_budget_audit(actions,**budget),
                        evaluation_mse=float(losses[first:].mean()),assigned_mse=float(losses[assigned].mean()),
                        tail_mse=float(losses[last:].mean()),channel_mse=losses[first:].mean((0,1)).tolist())
                    np.testing.assert_array_equal(actions.sum(1),base.sum(1))
                for method in cfg['methods']:
                    for field in ('sense_count','report_count','receive_count','tx_bytes','rx_bytes','listening_node_slots'):
                        if outputs[key][method]['costs'][field]!=outputs[key]['retain']['costs'][field]:
                            raise ValueError('data budget changed')
    return dict(fits=fits,windows=outputs)


def load_config():
    cfg,tc,pc,base,snapshots=load_parent();raw=CONFIG.read_bytes();cfg.update(yaml.safe_load(raw));snapshots[CONFIG]=raw
    if _sha(ROOT/cfg['comparator_result'])!=cfg['comparator_sha256']:raise ValueError('comparator changed')
    return cfg,tc,pc,base,snapshots


if __name__=='__main__':raise SystemExit(run(design_loader=load_config,evaluator=panel))
