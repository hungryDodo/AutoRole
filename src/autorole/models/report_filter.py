"""Frozen hard-report decoder baselines; not a policy, role, or gate rescue."""
from __future__ import annotations

import numpy as np


def _labels(value, shape, name):
    value = np.asarray(value)
    if value.shape != shape or value.dtype.kind not in "iu" or np.any((value < 0) | (value > 2)):
        raise ValueError(f"{name} must contain hard labels 0..2 with shape {shape}")
    return value.astype(np.int64, copy=False)


def fit_report_model(y, reports, alpha=1):
    """Fit smoothed S02-prefix transition/emission counts without IID-node claims."""
    if alpha != 1:
        raise ValueError("alpha is fixed at one")
    y = _labels(y, (180,), "y"); reports = _labels(reports, (180, 3), "reports")
    transition_counts = np.ones((3, 3), dtype=np.int64)
    np.add.at(transition_counts, (y[:-1], y[1:]), 1)
    emission_counts = np.ones((3, 3), dtype=np.int64)
    for node in range(3): np.add.at(emission_counts, (y, reports[:, node]), 1)
    prior_counts = np.bincount(y, minlength=3).astype(np.int64) + 1
    return {"transition_counts": transition_counts, "emission_counts": emission_counts, "prior_counts": prior_counts,
            "T": transition_counts / transition_counts.sum(axis=1, keepdims=True),
            "C": emission_counts / emission_counts.sum(axis=1, keepdims=True),
            "prior": prior_counts / prior_counts.sum(),
            "scope": "pooled correlated-node report baseline; no IID cross-node evidence claim"}


def _model(model):
    if not isinstance(model, dict) or not {"T", "C", "prior"} <= model.keys(): raise ValueError("model fields")
    T,C,prior=(np.asarray(model[k],dtype=np.float64) for k in ("T","C","prior"))
    if (T.shape != (3,3) or C.shape != (3,3) or prior.shape != (3,) or not np.isfinite(T).all() or not np.isfinite(C).all() or not np.isfinite(prior).all() or np.any(T<0) or np.any(C<=0) or np.any(prior<=0) or not np.allclose(T.sum(1),1,atol=1e-12,rtol=0) or not np.allclose(C.sum(1),1,atol=1e-12,rtol=0) or not np.isclose(prior.sum(),1,atol=1e-12,rtol=0)):
        raise ValueError("finite positive stochastic model required")
    return T,C,prior


def replay_report_decoder(reports, action_mask, delays, model, mode="latest"):
    """Replay fixed paid reports; packets are assimilated once at their arrival epoch."""
    reports=np.asarray(reports); action_mask=np.asarray(action_mask); T,C,prior=_model(model)
    if reports.ndim != 2 or reports.shape[1:] != (3,) or not 0 < len(reports) <= 32767: raise ValueError("reports shape")
    reports=_labels(reports,(len(reports),3),"reports")
    if action_mask.shape != reports.shape or action_mask.dtype != bool or not np.all(action_mask.sum(1)==2): raise ValueError("constant K2 action mask")
    delays=np.asarray(delays)
    if delays.shape!=(3,) or delays.dtype.kind not in "iu" or np.any((delays<0)|(delays>1)): raise ValueError("delays")
    if mode not in {"latest","filter"}: raise ValueError("mode")
    n=len(reports); prediction=np.empty(n,np.uint8); probability=np.empty((n,3)); source_trace=np.full((n,3),-1,np.int16); beliefs=np.empty((n,3,3)); assimilations=np.zeros((n,3),bool)
    node_belief=np.tile(prior,(3,1)); previous=np.tile(prior,(3,1)); latest=np.full(3,-1,np.int16); pending={}; delivered=0
    for tick in range(n):
        for node in np.flatnonzero(action_mask[tick]): pending.setdefault(tick+1+int(delays[node]),[]).append((int(node),tick,int(reports[tick,node])))
        arrivals = pending.pop(tick+1, [])
        by_node = {node:(source,label) for node,source,label in arrivals}
        for node,source,label in arrivals:
            delivered+=1; assimilations[tick,node]=True
            if source>latest[node]:
                latest[node]=source
                if mode=="latest": node_belief[node]=prior*C[:,label]; node_belief[node]/=node_belief[node].sum()
        if mode=="filter":
            for node in range(3):
                base = prior.copy() if tick==0 else previous[node].copy()
                if node in by_node and by_node[node][0] == tick-1:
                    base *= C[:,by_node[node][1]]; base /= base.sum()
                if tick > 0: base = base @ T
                if node in by_node and by_node[node][0] == tick:
                    base *= C[:,by_node[node][1]]; base /= base.sum()
                node_belief[node] = base
        valid=latest>=0
        probability[tick]=node_belief[valid].mean(axis=0) if valid.any() else prior
        prediction[tick]=np.argmax(probability[tick]); source_trace[tick]=latest; beliefs[tick]=node_belief; previous=node_belief.copy()
    selected=int(action_mask.sum())
    return {"predictions":prediction,"probabilities":probability,"latest_source_tick":source_trace,"per_node_beliefs":beliefs,"assimilations":assimilations,
            "costs":{"selected":selected,"delivered":delivered,"pending":selected-delivered,"updates":int(assimilations.sum()),"transition_propagations":3*(n-1) if mode=="filter" else 0},
            "scope":"fixed-action hard-report baseline; no selector, role, or gate claim"}


__all__=["fit_report_model","replay_report_decoder"]
