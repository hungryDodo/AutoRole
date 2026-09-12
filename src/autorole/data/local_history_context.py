"""Past paid-observation contexts for a local/global information diagnostic.

The global context centralizes observations already acquired by selected nodes.
It is causal but privileged relative to local execution; transport is not free
deployment capability. Neither context includes an unselected value or current
window outcome. This module has no decoder, fitting, topology synthesis or labels.
"""
from numbers import Integral
import numpy as np


def window_contexts(values, actions, graph, requests, *, history_steps=26):
    """Return node-set histories [request,node,lag,channel+known-mask].

    Lags run oldest to newest, ending strictly before the requested decision.
    Unknown/padded payloads are zero with mask zero. Local observations consist
    of own sensing and ideal one-hop delivered broadcasts under all-listen
    steady operation; bootstrap (step zero) is own-only. Global observations
    are the union of paid sensing. The shared channel order must be fixed by
    the caller. Node axes are bookkeeping, not numeric node-ID input features.
    ``is_actor`` and ``one_hop`` identify the requested node and its radio links.
    Any model consuming these arrays must separately enforce node-set invariance.
    """
    raw,actions,graph=map(np.asarray,(values,actions,graph))
    if (raw.ndim!=3 or not raw.size or raw.dtype.kind not in 'fiu'
            or not np.isfinite(raw).all() or isinstance(history_steps,(bool,np.bool_))
            or not isinstance(history_steps,Integral) or history_steps<1):
        raise ValueError('finite replay and positive history length required')
    steps,nodes,channels=raw.shape
    if (actions.dtype!=bool or actions.shape!=(steps,nodes) or graph.dtype!=bool
            or graph.shape!=(nodes,nodes) or np.diag(graph).any()):
        raise ValueError('boolean actions and loop-free graph required')
    local=np.zeros((len(requests),nodes,history_steps,channels+1))
    global_history=np.zeros_like(local)
    is_actor=np.zeros((len(requests),nodes),bool);one_hop=np.zeros_like(is_actor)
    for index,row in enumerate(requests):
        step,actor=row['step'],row['actor']
        if (any(isinstance(x,(bool,np.bool_)) or not isinstance(x,Integral) for x in (step,actor))
                or not 1<=step<steps or not 0<=actor<nodes):
            raise ValueError('valid predecision window coordinates required')
        is_actor[index,actor]=True;one_hop[index]=graph[actor]
        for lag,t in enumerate(range(step-history_steps,step)):
            if t<0:continue
            acquired=actions[t]
            visible=acquired & (is_actor[index] | (graph[actor] if t else False))
            global_history[index,:,lag,:channels]=np.where(acquired[:,None],raw[t],0.)
            global_history[index,:,lag,channels]=acquired
            local[index,:,lag,:channels]=np.where(visible[:,None],raw[t],0.)
            local[index,:,lag,channels]=visible
    return dict(local=local,causal_global=global_history,is_actor=is_actor,one_hop=one_hop)
