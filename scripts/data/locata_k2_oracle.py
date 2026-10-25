"""Pure lexicographic additive state-path DP for externally constructed K=2 leases."""
import numpy as np


def _validate(initial, transitions):
    a, e = np.asarray(initial), np.asarray(transitions)
    if (a.ndim != 2 or a.shape[1] != 3 or not 1 <= len(a) <= 105 or a.dtype.kind not in "iu"
            or np.any(a < 0) or e.ndim != 4 or e.shape[1:] != (len(a), len(a), 3)
            or e.dtype.kind not in "iu" or (len(e) and (np.any(e[...,1:] < 0) or np.any(e[...,0] < -1)
            or np.any(e[e[...,0] < 0,1:] != 0)))):
        raise ValueError("invalid additive state costs")
    limit = np.iinfo(np.int64).max
    for component in range(3):
        bound = int(a[:, component].max()) + sum(max(0, int(layer[..., component].max())) for layer in e)
        if bound >= limit:
            raise ValueError("additive costs exceed exact int64 capacity")
    return a.astype(np.int64), e.astype(np.int64)


def solve(initial, transitions):
    """Return lower-predecessor/final-index deterministic optimum, not a global path tie rule."""
    first, edges = _validate(initial, transitions); length, states = len(edges)+1, len(first)
    values = first.copy(); parent = np.full((length, states), -1, np.int16)
    if not np.any(values[:, 0] >= 0): raise ValueError("initial stage unreachable")
    for tick, edge in enumerate(edges, 1):
        next_values = np.full((states, 3), np.iinfo(np.int64).max, np.int64)
        for destination in range(states):
            best = None
            for predecessor in range(states):
                cost = edge[predecessor, destination]
                if cost[0] < 0 or values[predecessor, 0] == np.iinfo(np.int64).max: continue
                candidate = tuple((values[predecessor] + cost).tolist())
                if best is None or candidate < best[0] or (candidate == best[0] and predecessor < best[1]): best=(candidate,predecessor)
            if best is not None: next_values[destination],parent[tick,destination]=best
        if not np.any(next_values[:,0] != np.iinfo(np.int64).max): raise ValueError("unreachable stage")
        values=next_values
    final=min(range(states),key=lambda s:(tuple(values[s]),s)); path=np.empty(length,np.int16); path[-1]=final
    for tick in range(length-1,0,-1): path[tick-1]=parent[tick,path[tick]]
    obj=values[final]; return {"states":path,"objective":{"errors":int(obj[0]),"tx_bytes":int(obj[1]),"switches":int(obj[2])}}
