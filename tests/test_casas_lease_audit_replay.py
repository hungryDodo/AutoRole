import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import replay_casas_lease_audit as replay


def test_independent_nll_full11_and_extreme_clamp():
    head={'theta':np.zeros((807,11)),'mean':np.zeros(806),'std':np.ones(806)}
    np.testing.assert_allclose(replay.nll(head,np.zeros((2,806)),np.array([0,10])),np.log(11))
    head['theta'][-1,0]=-1000
    assert replay.nll(head,np.zeros((1,806)),np.array([0]))[0]==-np.log(1e-300)


def test_vector_verification_preserves_exact_discrete_and_tight_float_bounds(tmp_path):
    p=tmp_path/'rows.npz';np.savez_compressed(p,f=np.array([1.]),i=np.array([1],np.int64))
    replay.npzcheck(p,{'f':np.array([1.+1e-13]),'i':np.array([1],np.int64)},[])
    with pytest.raises(ValueError):replay.npzcheck(p,{'f':np.array([1.+1e-8]),'i':np.array([1],np.int64)},[])
    with pytest.raises(ValueError):replay.npzcheck(p,{'f':np.array([1.]),'i':np.array([2],np.int64)},[])


def test_replay_identity_binds_invariants_not_command_arguments(monkeypatch,tmp_path):
    monkeypatch.setattr(replay,'BASE',tmp_path);d=tmp_path/'replay_fold0';d.mkdir()
    prov={'commit':'x','config_sha256':'cfg','module_sha256':{},'argv':['fold','--fold','0']}
    r={'complete':True,'schema':'autorole.casas.lease-audit-replay-result.v1','stage':'replay_fold0',
       'provenance':prov,'elapsed_seconds':.1,'resources':{'address_space_limit_bytes':1<<30},'artifacts':[],'input_bindings':[]}
    (d/'result.json').write_text(json.dumps(r))
    assert replay.ownprior('replay_fold0',[],{**prov,'argv':['summarize']})['complete']
    with pytest.raises(ValueError):replay.ownprior('replay_fold0',[],{**prov,'commit':'changed'})
