import importlib.util
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/data'))
spec=importlib.util.spec_from_file_location('crossed',ROOT/'scripts/data/audit_dipco_crossed_delivery.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


def test_crossed_effects_retain_interaction_and_both_path_decompositions():
    effects=runner.contrasts([.5,.4,.6,.55])
    assert effects['total']==pytest.approx(.05)
    assert effects['delivery_at_A0']==pytest.approx(-.1)
    assert effects['delivery_at_Ad']==pytest.approx(-.05)
    assert effects['action_at_zero_delivery']==pytest.approx(.1)
    assert effects['action_at_d_delivery']==pytest.approx(.15)
    assert effects['interaction']==pytest.approx(.05)
    assert effects['total']==pytest.approx(effects['delivery_at_A0']+effects['action_at_d_delivery'])
    assert effects['total']==pytest.approx(effects['action_at_zero_delivery']+effects['delivery_at_Ad'])


def test_parent_gate_and_replay_checks_precede_array_reads(monkeypatch,tmp_path):
    monkeypatch.setattr(np,'load',lambda *args,**kwargs:pytest.fail('premature array read'))
    with pytest.raises(ValueError,match='parent gate'):
        runner.evaluate({'summary':{'analysis':{'opportunity_gate':True}}},tmp_path,{})
    with pytest.raises(ValueError,match='independently replayed'):
        runner.evaluate({'summary':{'analysis':{'opportunity_gate':False}},'replay':{'verified':{'verified_rows':967}}},tmp_path,{})


def test_natural_prediction_or_cost_disagreement_rejects():
    identity='example';p=np.array([0,1],np.uint8);cache=np.zeros((2,3),np.int16);readout=np.array([[1.,0.,0.],[0.,1.,0.]])
    archive={identity+'__predictions':p,identity+'__cache_source_tick':cache,identity+'__readout':readout}
    replay={'predictions':p.copy(),'cache_source_tick':cache,'readout':readout,
            'cost':dict(selected_windows=2,delivered_reports=2,pending_reports=0,membershipchanges=3,maskchange_epochs=2)}
    original={'quality':{'macroF1':.5},'cost':dict(selected_windows=2,unique_reports_delivered_by_lastdeadline=2,pending_reports_at_end=0,membership_state_changes=3,membership_mask_change_epochs=2)}
    runner.require_natural(replay,archive,identity,original['quality'],original)
    replay['predictions'][0]=2
    with pytest.raises(ValueError,match='predictions exact'):runner.require_natural(replay,archive,identity,original['quality'],original)
    replay['predictions']=p.copy();replay['cost']['pending_reports']=1
    with pytest.raises(ValueError,match='charged resource'):runner.require_natural(replay,archive,identity,original['quality'],original)
