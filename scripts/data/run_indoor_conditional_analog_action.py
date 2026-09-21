#!/usr/bin/env python3
"""Train-history analog futures for the fixed second replay decision."""
import json
import numpy as np
import yaml

from run_indoor_local_timing import schedules
from run_indoor_local_window_opportunity import main as run
from run_indoor_predictive_assignment import ROOT, _sha
from run_indoor_replay_action_audit import load_config as load_parent, prefix_reserved_plan
from autorole.data.conditional_trajectory import masked_analog_paths
from autorole.data.local_receipt_history import LocalReceiptHistory
from autorole.data.persistent_reporting import persistent_draw_losses

CONFIG=ROOT/'configs/tasks/indoor_conditional_analog_action.yaml'


def _rank(losses, feasible, selected):
    return int(1+sum(bool(ok and losses[i]<losses[selected])
                     for i,ok in enumerate(feasible)))


def _score(draw_losses, feasible, weights):
    scores=np.array([[float(x.mean()) if x is not None else np.nan for x in row]
                     for row in draw_losses])
    weights=np.asarray(weights,float);valid=np.asarray(feasible,bool)
    if (weights.shape!=(len(scores),) or not np.isfinite(weights).all()
            or np.any(weights<0) or weights.sum()<=0 or not np.isfinite(scores[:,valid]).all()):
        raise ValueError('finite nonnegative draw weights and valid scores required')
    weights=weights/weights.sum();aggregate=np.full(scores.shape[1],np.nan)
    aggregate[valid]=weights@scores[:,valid]
    selected=min((i for i,ok in enumerate(feasible) if ok),key=lambda i:aggregate[i])
    return scores,aggregate,selected


def _optional(values):
    a=np.asarray(values,float)
    return [[float(x) if np.isfinite(x) else None for x in row] for row in a] if a.ndim==2 else [float(x) if np.isfinite(x) else None for x in a]


def causal_analog_paths(values,actions,*,cut,step,history,horizon,count):
    values=np.asarray(values);actions=np.asarray(actions)
    if (values.ndim!=3 or actions.shape!=values.shape[:2] or actions.dtype!=bool
            or not 0<cut<=step-history<step<=len(values)):
        raise ValueError('training library and causal query must be separate valid slices')
    return masked_analog_paths(values[:cut],values[step-history:step],
        actions[step-history:step],horizon=horizon,count=count)


def panel(values,mesh,models,cfg,tc,pc):
    import torch
    from autorole.data.local_set_decoder import snapshot_batch
    native=len(values)==cfg['segment_steps']
    cut=cfg['fit_cut'] if native else cfg['sourcefree_fit_cut']
    step=cfg['decision_step'] if native else cfg['sourcefree_decision_step']
    history=cfg['history_steps'] if native else cfg['sourcefree_history_steps']
    horizon=cfg['horizon'] if native else cfg['sourcefree_horizon']
    count=cfg['analog_count'] if native else cfg['sourcefree_analog_count']
    assignment=(cfg['assignment_steps'] if native else cfg['sourcefree_assignment_steps'])
    replay=(json.loads((ROOT/cfg['replay_parent']).read_text())['result']['panels']['windows']
            if native else None)
    audit=(json.loads((ROOT/cfg['audit_parent']).read_text())['result']['panels']
           if native else None)
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1) for s in range(13)]
                    for r in range(13)],bool)
    budget=dict(credit_period=13,credit_refill=3,credit_capacity=tc['credit_capacity'])
    outputs={}
    for roster in pc['roster_seeds']:
        for arm in cfg['arms']:
            baseline=schedules(len(values),roster,pc,tc)[arm]
            for name,model in models.items():
                if '_peer_' not in name:continue
                key=f'{roster}_{arm}_{name}'
                actual=(np.asarray(replay[key]['gaussian']['actions'],bool)
                        if native else baseline)
                work=prefix_reserved_plan(actual,baseline,step)
                histories=[LocalReceiptHistory(2,12) for _ in range(13)]
                for t in range(step):
                    for n,h in enumerate(histories):
                        h.advance(t,values[t,n] if actual[t,n] else None,
                            [] if t==0 else [(int(j),values[t,j])
                                             for j in np.flatnonzero(graph[n]&actual[t])])
                paths,neighbors=causal_analog_paths(values,actual,cut=cut,step=step,
                    history=history,horizon=horizon,count=count)
                def predict(rows):
                    with torch.no_grad():return model(snapshot_batch(rows,2,12))[0].numpy()
                pairs,feasible,draw_losses=persistent_draw_losses(histories,step,paths,work,
                    graph,predict,assignment_steps=assignment,**budget)
                uniform=np.full(count,1/count)
                methods={}
                for method,weights in [('uniform16',uniform),('kernel16',neighbors['weights'])]:
                    scores,aggregate,selected=_score(draw_losses,feasible,weights)
                    methods[method]=dict(selected=selected,scores=_optional(scores),
                        aggregate_losses=_optional(aggregate))
                result=dict(step=step,pairs=pairs,feasible=feasible,
                    neighbors={k:(v.tolist() if isinstance(v,np.ndarray) else v)
                               for k,v in neighbors.items()},paths=paths.tolist(),methods=methods)
                if native:
                    truth=audit[key]
                    if truth['step']!=step or truth['pairs']!=[list(p) if p else None for p in pairs]:
                        raise ValueError('audit candidate mapping changed')
                    if truth['feasible']!=feasible:raise ValueError('audit feasibility changed')
                    actual_losses=np.asarray(truth['means52'],float)
                    gaussian=int(truth['selected']);best=int(truth['best52'])
                    result.update(actual_losses=truth['means52'],gaussian_selected=gaussian,
                        true_best=best,gaussian_rank=_rank(actual_losses,feasible,gaussian))
                    for method in methods.values():
                        selected=method['selected'];loss=float(actual_losses[selected])
                        method.update(actual_loss=loss,actual_rank=_rank(actual_losses,feasible,selected),
                            true_best_hit=selected==best,
                            gain_vs_nochange_percent=float(100*(actual_losses[0]-loss)/actual_losses[0]),
                            gain_vs_gaussian_percent=float(100*(actual_losses[gaussian]-loss)/actual_losses[gaussian]))
                else:
                    truth=np.asarray(values[step:step+horizon])[None]
                    _,ok,loss=persistent_draw_losses(histories,step,truth,work,graph,predict,
                        assignment_steps=assignment,**budget)
                    if ok!=feasible:raise ValueError('sourcefree feasibility changed')
                    result['sourcefree_actual_losses']=[float(x.mean()) if x is not None else None for x in loss[0]]
                outputs[key]=result
    if native:
        panel_rows=list(outputs.values())
        gaussian_harm=sum(row['actual_losses'][row['gaussian_selected']]>row['actual_losses'][0]
                          for row in panel_rows)
        summaries={}
        for method in ('uniform16','kernel16'):
            rows=[row['methods'][method] for row in panel_rows]
            improved=sum(row['gain_vs_gaussian_percent']>0 for row in rows)
            harm=sum(row['gain_vs_nochange_percent']<0 for row in rows)
            hits=sum(row['true_best_hit'] for row in rows)
            summaries[method]=dict(improved_vs_gaussian=improved,
                harm_vs_nochange=harm,gaussian_harm_vs_nochange=gaussian_harm,true_best_hits=hits,
                mean_actual_rank=float(np.mean([row['actual_rank'] for row in rows])),
                gate_pass=improved>=6 and harm<=gaussian_harm)
        return dict(windows=outputs,summaries=summaries)
    return dict(windows=outputs)


def load_config():
    cfg,tc,pc,base,snapshots=load_parent();raw=CONFIG.read_bytes();cfg.update(yaml.safe_load(raw));snapshots[CONFIG]=raw
    if (_sha(ROOT/cfg['audit_parent'])!=cfg['audit_parent_sha256'] or cfg['cycles']!=[23]
            or cfg['analog_count']!=16 or cfg['history_steps']!=26 or cfg['horizon']!=52):
        raise ValueError('analog design or parent changed')
    return cfg,tc,pc,base,snapshots


if __name__=='__main__':raise SystemExit(run(design_loader=load_config,evaluator=panel))
