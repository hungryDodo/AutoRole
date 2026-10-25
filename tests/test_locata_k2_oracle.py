import importlib.util
from itertools import product
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]; s=importlib.util.spec_from_file_location("k2",ROOT/"scripts/data/locata_k2_oracle.py"); k2=importlib.util.module_from_spec(s);s.loader.exec_module(k2)

def exhaustive(initial, edges):
    best=None
    for path in product(range(len(initial)),repeat=len(edges)+1):
        value=np.array(initial[path[0]],np.int64); ok=True
        for t in range(len(edges)):
            edge=edges[t,path[t],path[t+1]]
            if edge[0]<0:ok=False;break
            value+=edge
        if ok and (best is None or tuple(value)<best[0]): best=(tuple(value),path)
    return best

@pytest.mark.parametrize("n,l",[(2,1),(2,3),(3,4)])
def test_matches_tiny_exhaustive_and_replay(n,l):
    rng=np.random.default_rng(n*10+l); initial=rng.integers(0,4,(n,3),dtype=np.int64); edges=rng.integers(0,4,(l-1,n,n,3),dtype=np.int64)
    if l>1: edges[:,0,1]=(-1,0,0)
    got=k2.solve(initial,edges); expected=exhaustive(initial,edges)
    assert tuple(got['objective'].values())==expected[0]
    assert tuple(got['states'])==tuple(k2.solve(initial,edges)['states'])
    value = initial[got['states'][0]].copy()
    for t, (a, b) in enumerate(zip(got['states'][:-1], got['states'][1:])):
        assert edges[t, a, b, 0] >= 0
        value += edges[t, a, b]
    assert tuple(value) == expected[0]

def test_deterministic_ties_secondary_and_greedy_failure():
    initial=np.array([[0,0,0],[0,0,0]],np.int64); edges=np.zeros((1,2,2,3),np.int64)
    assert k2.solve(initial,edges)['states'].tolist()==[0,0]
    edges[0,0,0]=[1,0,0];edges[0,0,1]=[0,9,0];edges[0,1,0]=[0,2,1];edges[0,1,1]=[0,1,0]
    got=k2.solve(initial,edges);assert got['objective']=={'errors':0,'tx_bytes':1,'switches':0}
    assert got['states'].tolist() == [1, 1]
    edges[:] = (0, 1, 1); edges[0, 0, 1] = (0, 1, 0)
    assert k2.solve(initial, edges)['states'].tolist() == [0, 1]

def test_invalid_and_unreachable():
    with pytest.raises(ValueError):k2.solve(np.zeros((2,2),int),np.zeros((1,2,2,3),int))
    edges=np.full((1,2,2,3),-1,np.int64)
    with pytest.raises(ValueError):k2.solve(np.zeros((2,3),int),edges)
    unreachable = np.zeros((1, 2, 2, 3), np.int64); unreachable[..., 0] = -1
    with pytest.raises(ValueError, match="unreachable"):
        k2.solve(np.zeros((2, 3), np.int64), unreachable)
    with pytest.raises(ValueError, match="capacity"):
        k2.solve(np.full((2, 3), np.iinfo(np.int64).max, np.uint64), np.zeros((0, 2, 2, 3), np.int64))
