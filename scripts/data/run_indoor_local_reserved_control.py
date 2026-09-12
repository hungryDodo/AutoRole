#!/usr/bin/env python3
"""Frozen local scoring inside bounded reservations with matched static controls."""
from dataclasses import asdict
import json
import time

from run_indoor_local_rank_control import main as run_main
from run_indoor_local_timing import ROOT, load_config as load_timing, schedules, evaluate_schedule
from run_indoor_spatial_received_covariance import _sha

CONFIG=ROOT/'configs/tasks/indoor_local_reserved_control.yaml'


def load_config():
    import yaml
    content=CONFIG.read_bytes();cfg=yaml.safe_load(content)
    expected={'id':'indoor_local_reserved_control_v1','segment_start':1718,'segment_steps':859,
        'sourcefree_steps':105,'window_width':3,'maximum_projection_seconds':600,
        'completion_status':'LOCAL_RESERVED_CONTROL_COMPLETE',
        'arms':['static_pair','periodic_staggered','reserved_late','reserved_learned'],
        'label_sha256':'2b2e53d88f706ef9dbe5784f36657a8436bed8efae28f9db68818060a078839e',
        'label_npz_sha256':'403ba6a1ee48c9bac014a645cdc02db3053906a27202368e1832d3a71b4cd78b',
        'controller_sha256':'2aa4e57cbab3396d423b9f6a0c54dcd5fa574a936c16ddbd22cb5e05e6adfdc8'}
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('reservation design changed')
    tc,pc,base,snapshots=load_timing();snapshots[CONFIG]=content
    return cfg,tc,pc,base,snapshots


def restore_controller(_labels,_arrays,cfg):
    import numpy as np
    from autorole.data.local_risk import LocalRiskModel
    path=ROOT/cfg['controller_result']
    if _sha(path)!=cfg['controller_sha256']:raise ValueError('controller parent changed')
    parent=json.loads(path.read_text());fit=parent['result']['fit'];saved=fit['model']
    if saved.get('nonnegative') is not False:raise ValueError('signed controller expected')
    model=LocalRiskModel(*(np.asarray(saved[k],dtype=float) for k in ('mean','scale','weights')),nonnegative=False)
    if (model.mean.shape!=(77,) or model.scale.shape!=(77,) or model.weights.shape!=(78,)
            or not all(np.isfinite(a).all() for a in (model.mean,model.scale,model.weights))
            or np.any(model.scale<=0) or not np.isfinite(fit['threshold'])):
        raise ValueError('invalid retained controller')
    return model,fit['threshold'],{**fit,'controller_training_executed':False,
                                 'restored_from':cfg['controller_result']}


def evaluate(values,mesh,models,model,threshold,seed,pc,tc):
    import numpy as np
    from autorole.data.local_control_loop import ReservedSensingPolicy,run_local_control
    from autorole.data.local_risk import risk_features
    from run_indoor_local_utility_capacity import quadratic
    plans=schedules(len(values),seed,pc,tc)
    slots=[np.flatnonzero(plans['periodic_staggered'][1:27,n]) for n in range(13)]
    def policies(kind):
        if kind=='early':score=lambda _:1.;cutoff=0.
        elif kind=='late':score=lambda _:-1.;cutoff=0.
        else:score=lambda v:float(model.predict(quadratic(risk_features(v)[None,:]))[0]);cutoff=threshold
        return [ReservedSensingPolicy(score,slots=s,threshold=cutoff,width=3) for s in slots]
    # Action-only equivalence; no duplicate decoder inference for the early alias.
    early=run_local_control(values,policies('early'),mesh,credit_capacity=123)
    if not np.array_equal(early.sense,plans['periodic_staggered']):raise ValueError('early alias differs')
    arms={n:evaluate_schedule(values,plans[n],mesh,models,tc,retain_arrays=True)
          for n in ('static_pair','periodic_staggered')}
    for kind in ('late','learned'):
        ps=policies(kind);stamp=time.perf_counter()
        out=run_local_control(values,ps,mesh,credit_capacity=123);elapsed=time.perf_counter()-stamp
        arm=evaluate_schedule(values,out.sense,mesh,models,tc,retain_arrays=True)
        if arm['costs']!=asdict(out.costs):raise ValueError('reservation replay cost differs')
        if not np.all(out.sense[1:].reshape(-1,26,13).sum(1)==6):raise ValueError('reservation quota differs')
        maxgap=max(int(np.diff(np.flatnonzero(out.sense[:,n])).max()) for n in range(13))
        if maxgap>7:raise ValueError('reservation gap bound exceeded')
        arm.update(control_seconds=elapsed,score_calls=sum(p.score_calls for p in ps),
                   forced_count=sum(p.forced_count for p in ps),max_sensing_gap=maxgap)
        arms['reserved_'+kind]=arm
    for arm in arms.values():
        for k in ('sense_count','report_count','receive_count','tx_bytes','rx_bytes','listening_node_slots','policy_evaluations'):
            if arm['costs'][k]!=arms['static_pair']['costs'][k]:raise ValueError('unmatched '+k)
    comparisons={}
    for baseline in ('static_pair','periodic_staggered','reserved_late'):
        comparisons[baseline]={}
        for name,candidate in arms['reserved_learned']['variants'].items():
            reference=arms[baseline]['variants'][name]
            a,b=(np.asarray(v['per_node_channel_mse']) for v in (candidate,reference))
            comparisons[baseline][name]={'absolute_gain':reference['full_field_mse']-candidate['full_field_mse'],
                'relative_gain_percent':100*(reference['full_field_mse']-candidate['full_field_mse'])/reference['full_field_mse'],
                'per_channel_gain_percent':(100*(b.mean(0)-a.mean(0))/b.mean(0)).tolist(),
                'worse_node_channel_count':int((a>b).sum())}
    return {'arms':arms,'comparisons':comparisons,'early_alias_exact':True,
            'phase_provisioning':'preset_6_anchor_indices_per_node_plus_common_period_width_and_clock;not_measured_bytes_or_energy'}


def main(argv=None):
    return run_main(argv,design_loader=load_config,evaluator=evaluate,prepare_controller=restore_controller)


if __name__=='__main__':raise SystemExit(main())
