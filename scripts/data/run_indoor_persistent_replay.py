#!/usr/bin/env python3
"""Continuous-history replay of persistent requests and value-blind controls."""
from dataclasses import asdict
import json
import numpy as np
import yaml
from run_indoor_local_timing import ROOT,load_config as load_timing,schedules
from run_indoor_local_window_opportunity import main as run
from run_indoor_spatial_received_covariance import _sha
from autorole.data.persistent_reporting import guarded_transfer

CONFIG=ROOT/'configs/tasks/indoor_persistent_replay.yaml'


def load_config():
    raw=CONFIG.read_bytes();cfg=yaml.safe_load(raw)
    if cfg['cycles']!=[21,23,25,27] or cfg['methods']!=['retain','guarded_fixed','alternating_pair','illegal_requests']:
        raise ValueError('replay design changed')
    if _sha(ROOT/cfg['request_parent'])!=cfg['request_parent_sha256']:raise ValueError('request parent changed')
    tc,pc,base,snapshots=load_timing();snapshots[CONFIG]=raw
    return cfg,tc,pc,base,snapshots


def request_pairs(parent,method,count):
    if method=='retain':return [None]*count
    fixed=parent['samples'][0]['pairs'][parent['static_choice']]
    if method in ('guarded_fixed','alternating_pair'):
        return [fixed[::-1] if fixed is not None and method=='alternating_pair' and i%2 else fixed for i in range(count)]
    if method!='illegal_requests':raise ValueError('unknown method')
    rows={r['step']:r for r in parent['samples']};out=[]
    for cal in parent['calibration'][:count]:
        row=rows[cal['step']];i=min((i for i,ok in enumerate(row['feasible']) if ok),key=lambda i:row['means'][i])
        out.append(row['pairs'][i])
    if len(out)!=count:raise ValueError('missing stored requests')
    return out


def compose(base,graph,cycles,requests,capacity):
    if len(cycles)!=len(requests) or cycles!=sorted(set(cycles)):raise ValueError('ordered distinct request blocks required')
    work=base.copy();trace=[]
    for cycle,pair in zip(cycles,requests):
        start=1+26*cycle;accepted=True
        if start+26>len(base):raise ValueError('incomplete assignment block')
        if pair is not None:
            work,accepted=guarded_transfer(work,graph,*pair,start,start+26,
                credit_period=13,credit_refill=3,credit_capacity=capacity)
        trace.append(dict(step=start,pair=pair,accepted=accepted))
    np.testing.assert_array_equal(base.sum(1),work.sum(1))
    return work,trace


def panel(values,mesh,models,cfg,tc,pc):
    import torch
    from autorole.data.local_control_loop import run_local_control
    from autorole.data.local_set_decoder import snapshot_batch
    from run_indoor_local_control import static_policies
    parent=json.loads((ROOT/cfg['request_parent']).read_text())['result']['panels']
    graph=np.array([[s!=r and s in mesh.nodes_within_hops(r,1) for s in range(13)] for r in range(13)],bool)
    first=1+26*cfg['cycles'][0];last=1+26*(cfg['cycles'][-1]+1)
    assigned=np.zeros(len(values),bool)
    for c in cfg['cycles']:assigned[1+26*c:1+26*(c+1)]=True
    result={}
    for seed in pc['roster_seeds']:
        tapes=schedules(len(values),seed,pc,tc)
        for arm in cfg['arms']:
            for name,model in models.items():
                if '_peer_' not in name:continue
                key=f'{seed}_{arm}_{name}';result[key]={}
                for method in cfg['methods']:
                    actions,trace=compose(tapes[arm],graph,cfg['cycles'],request_pairs(parent[key],method,len(cfg['cycles'])),tc['credit_capacity'])
                    replay=run_local_control(values,static_policies(actions),mesh,credit_period=13,credit_refill=3,credit_capacity=tc['credit_capacity'])
                    with torch.no_grad():
                        prediction=np.array([model(snapshot_batch([replay.snapshots[n][t] for n in range(13)],2,12))[0].numpy()
                                             for t in range(len(values))])
                    loss=(prediction-values)**2
                    if method=='retain' and len(values)==859:
                        for row in parent[key]['samples']:
                            np.testing.assert_array_equal(loss[row['step']:row['step']+26],row['losses'][0])
                    result[key][method]=dict(trace=trace,actions=actions.tolist(),costs=asdict(replay.costs),losses=loss.tolist(),
                        evaluation_mse=float(loss[first:].mean()),assigned_mse=float(loss[assigned].mean()),
                        tail_mse=float(loss[last:].mean()) if last<len(values) else None,
                        channel_mse=loss[first:].mean((0,1)).tolist())
                base=result[key]['retain']['costs']
                for method in cfg['methods']:
                    for field in ('sense_count','report_count','receive_count','tx_bytes','rx_bytes','listening_node_slots'):
                        if result[key][method]['costs'][field]!=base[field]:raise ValueError('logical budget mismatch')
    return result


def main(argv=None):return run(argv,design_loader=load_config,evaluator=panel)


if __name__=='__main__':raise SystemExit(main())
