#!/usr/bin/env python3
"""Frozen26step responsibility opportunity against train-selected fixed rules."""
import numpy as np
import yaml
from run_indoor_local_timing import ROOT,load_config as load_timing,schedules
from run_indoor_local_window_opportunity import main as run
from autorole.data.persistent_reporting import persistent_losses
from autorole.data.local_receipt_history import LocalReceiptHistory
from autorole.data.local_risk import risk_features

CONFIG=ROOT/'configs/tasks/indoor_persistent_opportunity.yaml'


def load_config():
    raw=CONFIG.read_bytes();cfg=yaml.safe_load(raw)
    expected=dict(segment_start=0,segment_steps=859,cycles=[1,3,5,7,21,23,25,27],horizon=26,
                  fit_cycles=[1,3,5,7],sourcefree_cycles=[1],sourcefree_geometry='retained_parent')
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('persistent design changed')
    tc,pc,base,snapshots=load_timing();snapshots[CONFIG]=raw
    return cfg,tc,pc,base,snapshots


def collect(values,actions,graph,predict,cfg,capacity):
    # Independent baseline replay is checked by the caller using its mesh.
    histories=[LocalReceiptHistory(2,12) for _ in range(13)];rows=[]
    starts={1+26*c:c for c in cfg['cycles']}
    horizon=cfg.get('horizon',26);duration=cfg.get('assignment_steps',horizon)
    credits=np.full(13,capacity,dtype=int)
    for step in range(len(values)):
        if step:credits=np.minimum(capacity,credits+3)
        if step in starts:
            decision={}
            if cfg.get('capture_decision_state',False):
                # Freeze features before any current/future outcome is inspected.
                decision=dict(features=[np.r_[risk_features(h.decision_view(step)),
                    credits[n]/capacity].tolist() for n,h in enumerate(histories)],
                    credits=credits.tolist(),planned_actions=actions[step:step+duration].tolist())
            labels=values[step:step+horizon]
            if len(labels)!=horizon:raise ValueError('incomplete block')
            pairs,valid,losses=persistent_losses(histories,step,labels,actions,graph,predict,
                assignment_steps=duration,credit_period=13,credit_refill=3,credit_capacity=capacity)
            if len(pairs)!=17:raise ValueError('candidate set changed')
            rows.append(dict(step=step,cycle=starts[step],pairs=pairs,feasible=valid,
                means=[float(v.mean()) if v is not None else None for v in losses],
                losses=[v.tolist() if v is not None else None for v in losses],**decision))
        credits-=13*actions[step]
        if (credits<0).any():raise ValueError('baseline credit overdraw')
        for n,h in enumerate(histories):
            h.advance(step,values[step,n] if actions[step,n] else None,
                [] if step==0 else [(int(j),values[step,j]) for j in np.flatnonzero(graph[n]&actions[step])])
    return dict(samples=rows)


def summarize(panels,fit_cycles):
    contexts=sorted({n.split('_direct_')[0] for n in panels})
    for context in contexts:
        names=[n for n in panels if n.startswith(context+'_direct_')]
        if len(names)!=2:raise ValueError('two paired decoders required')
        training=[r for name in names for r in panels[name]['samples'] if r['cycle'] in fit_cycles]
        if not training:raise ValueError('no static selection windows')
        effective=lambda r:np.array([m if ok else r['means'][0] for m,ok in zip(r['means'],r['feasible'])])
        selected=int(np.mean([effective(r) for r in training],0).argmin())
        for name in names:
            cal=[r for r in panels[name]['samples'] if r['cycle'] not in fit_cycles]
            panels[name]['static_choice']=selected
            panels[name]['calibration']=[dict(step=r['step'],retain=r['means'][0],
                fixed=float(effective(r)[selected]),oracle=min(m for m,ok in zip(r['means'],r['feasible']) if ok)) for r in cal]
    return panels


def panel(values,mesh,models,cfg,tc,pc):
    import torch
    from autorole.data.local_set_decoder import snapshot_batch
    from autorole.data.local_control_loop import run_local_control
    from run_indoor_local_control import static_policies
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1) for s in range(13)] for r in range(13)],bool)
    results={}
    for seed in pc['roster_seeds']:
        tapes=schedules(len(values),seed,pc,tc)
        for arm in cfg['arms']:
            actions=tapes[arm]
            replay=run_local_control(values,static_policies(actions),mesh,credit_period=13,credit_refill=3,credit_capacity=tc['credit_capacity'])
            for name,model in models.items():
                if '_peer_' not in name:continue
                def predict(rows):
                    with torch.no_grad():return model(snapshot_batch(rows,2,12))[0].numpy()
                result=collect(values,actions,graph,predict,cfg,tc['credit_capacity'])
                for row in result['samples']:
                    baseline=np.array([(predict([replay.snapshots[n][t] for n in range(13)])-values[t])**2
                                       for t in range(row['step'],row['step']+cfg.get('horizon',26))])
                    np.testing.assert_array_equal(baseline,row['losses'][0])
                results[f'{seed}_{arm}_{name}']=result
    return summarize(results,cfg['fit_cycles'])


def main(argv=None):return run(argv,design_loader=load_config,evaluator=panel)


if __name__=='__main__':raise SystemExit(main())
