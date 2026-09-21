#!/usr/bin/env python3
"""Offline action labels on actual causal rollout prefixes, not policy inputs."""
import json
import numpy as np
import yaml
from run_indoor_predictive_convergence import load_config as load_parent
from run_indoor_predictive_assignment import ROOT,_sha
from run_indoor_local_timing import schedules
from run_indoor_local_window_opportunity import main as run
from autorole.data.local_receipt_history import LocalReceiptHistory
from autorole.data.persistent_reporting import persistent_draw_losses,transfer_reporting

CONFIG=ROOT/'configs/tasks/indoor_replay_action_audit.yaml'


def prefix_reserved_plan(actual,baseline,step):
    a,b=np.asarray(actual),np.asarray(baseline)
    if (a.shape!=b.shape or a.ndim!=2 or a.dtype!=bool or b.dtype!=bool
            or type(step)!=int or not 1<=step<len(a)):
        raise ValueError('matching boolean plans and interior decision required')
    work=b.copy();work[:step]=a[:step]
    return work


def panel(values,mesh,models,cfg,tc,pc):
    import torch
    from autorole.data.local_set_decoder import snapshot_batch
    native=len(values)==cfg['segment_steps'];step=1+26*cfg['cycles'][0]
    parent=json.loads((ROOT/cfg['replay_parent']).read_text())['result']['panels']['windows'] if native else None
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1) for s in range(13)] for r in range(13)],bool)
    budget=dict(credit_period=13,credit_refill=3,credit_capacity=tc['credit_capacity']);outputs={}
    for roster in pc['roster_seeds']:
        for arm in cfg['arms']:
            baseline=schedules(len(values),roster,pc,tc)[arm]
            for name,model in models.items():
                if '_peer_' not in name:continue
                key=f'{roster}_{arm}_{name}'
                old=parent[key]['gaussian'] if native else None
                actual=np.asarray(old['actions'],bool) if native else baseline
                work=prefix_reserved_plan(actual,baseline,step)
                histories=[LocalReceiptHistory(2,12) for _ in range(13)]
                for t in range(step):
                    for n,h in enumerate(histories):
                        h.advance(t,values[t,n] if work[t,n] else None,
                            [] if t==0 else [(int(j),values[t,j]) for j in np.flatnonzero(graph[n]&work[t])])
                def predict(rows):
                    with torch.no_grad():return model(snapshot_batch(rows,2,12))[0].numpy()
                pairs,valid,draws=persistent_draw_losses(histories,step,values[None,step:],work,graph,predict,
                    assignment_steps=26,**budget)
                losses=draws[0]
                selected=old['trace'][1]['selected'] if native else 0
                if native:
                    decision=old['trace'][1]
                    assert step==decision['step'] and valid==decision['feasible']
                    assert [list(x) if x else None for x in pairs]==decision['pairs']
                    recovered=transfer_reporting(work,graph,*pairs[selected],step,step+26) if selected else work
                    np.testing.assert_array_equal(recovered,actual)
                    np.testing.assert_allclose(losses[selected],old['losses'][step:],rtol=2e-6,atol=2e-6)
                means52=[float(x[:52].mean()) if x is not None else None for x in losses]
                meansfull=[float(x.mean()) if x is not None else None for x in losses]
                best=lambda means:min((i for i,ok in enumerate(valid) if ok),key=lambda i:means[i])
                outputs[key]=dict(step=step,pairs=pairs,feasible=valid,selected=selected,
                    means52=means52,meansfull=meansfull,best52=best(means52),bestfull=best(meansfull),
                    losses=[x.tolist() if x is not None else None for x in losses])
    return outputs


def load_config():
    cfg,tc,pc,base,snapshots=load_parent();raw=CONFIG.read_bytes();cfg.update(yaml.safe_load(raw));snapshots[CONFIG]=raw
    if cfg['cycles']!=[23] or _sha(ROOT/cfg['replay_parent'])!=cfg['replay_parent_sha256']:
        raise ValueError('replay design/source changed')
    return cfg,tc,pc,base,snapshots


if __name__=='__main__':raise SystemExit(run(design_loader=load_config,evaluator=panel))
