from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import casas_authority_driver as driver
import run_casas_query_authority as frozen


@pytest.mark.parametrize('offset',[43,86400])
@pytest.mark.parametrize('policy',['static','cyclic','alternating'])
def test_general_driver_preserves_frozen619_wire_state_history_and_actual_costs(tmp_path,offset,policy):
    on=np.zeros((60,31),np.uint16);off=on.copy()
    on[0,2]=65535;off[1,8]=256;on[16,1]=1;off[29,:]=17;on[31,:]=29
    labels=np.arange(60,dtype=np.int64)%11;scored=np.ones(60,bool)
    old=tmp_path/'old';old.mkdir();new=tmp_path/'new';new.mkdir()
    expected=frozen.simulate(old,on,off,labels,scored,(2,8),offset,'persistent',policy)
    def choose(local,_):return 1 if policy=='static' else 0 if policy=='cyclic' else (local//30)%2
    actual=driver.simulate(new,on,off,labels,scored,(2,8),offset,choose)
    for name in ('snapshot_fields.npz','rows.npz','boundary.npz','costs.npz'):
        a,b=frozen.load_npz(old/name),frozen.load_npz(new/name)
        assert set(a)<=set(b)
        for key in a:assert a[key].dtype==b[key].dtype and np.array_equal(a[key],b[key])
    for name in ('trace_jobs.json.gz','grants.json.gz','final_state.bin','authority_state.bin'):
        assert (old/name).read_bytes()==(new/name).read_bytes()
    assert actual['next_tick']==offset+60
    assert actual['analytical_private_state_bytes']==149 and actual['analytical_host_state_bytes']==150
    for key,value in expected['costs'].items():assert actual['costs'][key]==value
    assert all(value==0 for key,value in actual['costs'].items() if key.startswith('public_clock_'))


def test_clock_callback_has_no_source_or_labels_and_real_integer_costs_are_retained(tmp_path):
    on=np.zeros((60,31),np.uint16);off=on.copy();labels=np.zeros(60,np.int64);scored=np.ones(60,bool)
    seen=[]
    def choose(local,features):
        assert features.shape==(806,) and not features.flags.writeable
        seen.append(local)
        j=local//30
        return ((j+1)*144)//288-(j*144)//288
    result=driver.simulate(tmp_path,on,off,labels,scored,(2,8),0,choose,clock_schedule=True)
    assert seen==[0,30] and result['costs']['utility_prediction_MACs']==0
    assert result['costs']['public_clock_schedule_evaluations']==2
    assert result['costs']['public_clock_integer_divisions']==6
    assert result['costs']['public_clock_integer_multiplications']==4
    assert result['costs']['public_clock_integer_subtractions']==2
    assert result['costs']['public_clock_integer_additions']==2
    assert result['controller_clock_quota_bytes']==2
