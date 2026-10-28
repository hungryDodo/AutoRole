"""Synthetic trace and aggregation checks for the independent clock replay."""
from pathlib import Path
import sys
import numpy as np
import pytest


ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts/data/replay_casas_context_clock.py'
sys.path.insert(0,str(ROOT/'scripts/data'))
import casas_authority_driver as driver
import replay_casas_context_clock as replay


def test_aggregate_uses_pooled_onsets_not_unweighted_daily_f1_or_gate_input():
    def rec(name,count,correct):
        labels=np.zeros(count,np.int64);p=np.zeros((count,11),float)
        p[:,1]=.9;p[:,0]=.1
        p[:correct,0]=.9;p[:correct,1]=.1
        return {'name':name,'labels':labels,'probabilities':p,
                'report':{'costs':{'TX_bytes':count,'utility_prediction_MACs':0},'elapsed_seconds':1.0,
                          'numerical_quality_wire_gate':False}}
    first,second=rec('short',1,1),rec('long',99,0)
    pooled=replay.aggregate('clock',[first,second])
    unweighted=(replay.old.metric(first['labels'],first['probabilities'])['macroF1']+
                replay.old.metric(second['labels'],second['probabilities'])['macroF1'])/2
    assert pooled['metrics']['macroF1'] != unweighted
    assert pooled['costs']['TX_bytes']==100


@pytest.mark.parametrize('offset',(43,86400))
@pytest.mark.parametrize('k',(0,1,144,287,288))
def test_clock_fixture_replays_full_uint16_wire_state_without_probability_artifact(tmp_path,offset,k):
    """The generic trace verifier is deliberately usable before task scoring."""
    count=60;on=np.zeros((count,31),np.uint16);off=on.copy()
    on[0,2]=np.uint16(65535);off[1,8]=np.uint16(65534)
    on[16,1]=np.uint16(32768);off[29,:]=np.uint16(17);on[31,:]=np.uint16(29)
    y=np.arange(count,dtype=np.int64)%11;scored=np.ones(count,bool)
    schedule=replay.beatty(k);modes=schedule[:count//30]
    def decision(local,_features):
        j=local//30
        return ((j+1)*k)//288-(j*k)//288
    result=driver.simulate(tmp_path,on,off,y,scored,(2,8),offset,decision,clock_schedule=True)
    x,labels,cost=replay.verify_trace(tmp_path,on,off,y,scored,(2,8),offset,modes,False,True,[])
    assert x.shape==(count,806) and np.array_equal(labels,y)
    assert cost==result['costs']
    assert not (tmp_path/'probabilities.npz').exists()
