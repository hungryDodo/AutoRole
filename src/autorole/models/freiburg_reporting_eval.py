"""Evaluator-only fixed masks and descriptive statistics for paid reporting."""
from __future__ import annotations
import numpy as np
from autorole.models.freiburg_reporting import ARMS,COSTS


def evaluate_block(values,observed,route,trace):
    values=np.asarray(values,dtype=float);observed=np.asarray(observed,dtype=bool)
    H,N=observed.shape
    ready=np.zeros((H,N),bool)
    for t in range(5,H):ready[t]=observed[t-5:t+1].all(axis=0)
    peer=np.zeros((H,N,2),bool)
    peer[1:,:,0]=observed[1:,route]&observed[:-1,route]
    peer[2:,:,1]=observed[1:-1,route]&observed[:-2,route]
    future=np.zeros_like(observed);future[:-1]=observed[1:]
    common=ready&future&peer.all(axis=2);own=ready&future
    assert np.array_equal(ready,trace['ready'])
    target=np.full_like(values,np.nan);target[:-1]=values[1:]
    report=dict(common_support=common.sum(axis=0).tolist(),own_support=own.sum(axis=0).tolist(),arms={},fidelity={})
    for a,name in enumerate(ARMS):
        error=trace['predictions'][:,:,a]-target
        nodes=[]
        for n in range(N):
            e=error[common[:,n],n];assert len(e)
            nodes.append(dict(count=len(e),sum_squared_error_degC2=float(e@e),sum_absolute_error_degC=float(np.abs(e).sum()),sum_error_degC=float(e.sum()),RMSE_degC=float(np.sqrt(np.mean(e*e))),MAE_degC=float(np.mean(np.abs(e))),bias_degC=float(np.mean(e))))
        costs={k:int(v) for k,v in zip(COSTS,trace['costs'][:,:,a].sum(axis=(0,1)))}
        report['arms'][name]=dict(nodes=nodes,equal_node_RMSE_degC=float(np.mean([n['RMSE_degC'] for n in nodes])),costs=costs,
            peak_publications_per_tick=int(trace['actions'][:,:,a].sum(axis=1).max()),peak_deliveries_per_tick=int(trace['presence'][:,:,a].sum(axis=1).max()),
            state_capacity_bytes_per_node=40 if name=='LOCAL_ECONOMICAL' else 70,provision_bytes_per_node=49 if name=='LOCAL_ECONOMICAL' else 71,
            state_initialization_bytes=N*(40 if name=='LOCAL_ECONOMICAL' else 70),
            provision_once_bytes=N*(49 if name=='LOCAL_ECONOMICAL' else 71),
            own_supported_RMSE_degC=float(np.sqrt(np.mean(error[own]**2))))
        difference=(trace['predictions'][:,:,a]-trace['shadow'][:,:,a])[ready]
        fp_error=(trace['shadow'][:,:,a]-target)[own]
        increase=float(np.sqrt(np.mean(error[own]**2))-np.sqrt(np.mean(fp_error**2)))
        maximum=float(np.max(np.abs(difference)))
        report['fidelity'][name]=dict(own_ready_origins=int(ready.sum()),own_supported_targets=int(own.sum()),max_abs_prediction_difference_degC=maximum,RMSE_increase_degC=increase,pass_guard=bool(maximum<=.1 and increase<=.01))
    report['support_gate']=all(n>=128 for n in report['common_support'])
    return report


def aggregate_blocks(blocks):
    arms={}
    N=len(blocks[0]['common_support'])
    for name in ARMS:
        nodes=[]
        for n in range(N):
            rows=[b['arms'][name]['nodes'][n] for b in blocks]
            count=sum(r['count'] for r in rows);sse=sum(r['sum_squared_error_degC2'] for r in rows)
            nodes.append(dict(count=count,RMSE_degC=float(np.sqrt(sse/count)),sum_squared_error_degC2=sse))
        arms[name]=dict(equal_node_RMSE_degC=float(np.mean([r['RMSE_degC'] for r in nodes])),nodes=nodes,
            costs={k:sum(b['arms'][name]['costs'][k] for b in blocks) for k in COSTS},
            peak_publications_per_tick=max(b['arms'][name]['peak_publications_per_tick'] for b in blocks),
            peak_deliveries_per_tick=max(b['arms'][name]['peak_deliveries_per_tick'] for b in blocks),
            state_capacity_bytes_per_node=blocks[0]['arms'][name]['state_capacity_bytes_per_node'],
            provision_bytes_per_node=blocks[0]['arms'][name]['provision_bytes_per_node'],
            state_initialization_bytes_all_blocks=sum(b['arms'][name]['state_initialization_bytes'] for b in blocks),
            provision_once_bytes=blocks[0]['arms'][name]['provision_once_bytes'])
    current=arms['EPOCH_PRIORITY']['equal_node_RMSE_degC'];direct=arms['DIRECT_HISTORY']['equal_node_RMSE_degC']
    effects=[b['arms']['DIRECT_HISTORY']['equal_node_RMSE_degC']-b['arms']['EPOCH_PRIORITY']['equal_node_RMSE_degC'] for b in blocks]
    report_gate=True
    for name in ARMS[:9]:
        for field in ('publications','edge_deliveries','payload_bytes_published','payload_bytes_delivered'):
            assert arms[name]['costs'][field]*4==arms['ALL_REPORT']['costs'][field],(name,field)
    for field in ('publications','edge_deliveries','payload_bytes_published','payload_bytes_delivered'):
        assert arms['LOCAL_MATCHED']['costs'][field]==arms['LOCAL_ECONOMICAL']['costs'][field]==0
    gates=dict(support=all(b['support_gate'] for b in blocks),report_budget=report_gate,
        quality=bool(direct>0 and direct-current>=.001 and (direct-current)/direct>=.001 and sum(e>0 for e in effects)>=3),
        static_and_local=bool(current<min(arms[n]['equal_node_RMSE_degC'] for n in ('STATIC0','STATIC1','STATIC2','STATIC3','LOCAL_ECONOMICAL'))),
        information=bool(current<arms['PAID_ZERO']['equal_node_RMSE_degC']),
        fidelity=all(g['pass_guard'] for b in blocks for g in b['fidelity'].values()))
    gates['all']=all(gates.values())
    return dict(arms=arms,primary=dict(estimand='DIRECT_HISTORY minus EPOCH_PRIORITY; positive EPOCH better',RMSE_reduction_degC=direct-current,relative_RMSE_reduction=(direct-current)/direct if direct else None,block_effects_degC=effects,positive_blocks=sum(e>0 for e in effects)),gates=gates)
