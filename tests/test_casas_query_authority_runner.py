from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import run_casas_query_authority as run


@pytest.mark.parametrize('transport',['persistent','explicit'])
@pytest.mark.parametrize('policy',['static','cyclic','alternating'])
def test_finite_authority_preserves_source_history_pays_each_address_and_counts_query_loss(tmp_path,transport,policy):
    on=np.zeros((60,31),np.uint16);off=on.copy()
    on[0,2]=65535;off[1,8]=256;on[16,1]=1;off[17,2]=3
    y=np.arange(60,dtype=np.int64)%11;scored=np.zeros(60,bool);scored[[0,1,16,30,59]]=True
    result=run.simulate(tmp_path,on,off,y,scored,(2,8),0,transport,policy)
    rows=run.load_npz(tmp_path/'rows.npz');cost=run.load_npz(tmp_path/'costs.npz')
    assert np.array_equal(rows['scene_ticks'],np.flatnonzero(scored))
    assert np.array_equal(rows['target_ids_private'],y[scored])
    assert result['costs']['all_node_history_updates']==60*31
    assert np.all(cost['control_TX_bytes']==cost['control_RX_bytes'])
    assert np.all(cost['control_TX_bytes']<=12)
    assert np.all(cost['missed_public_query_opportunities']+cost['data_queries']==2)
    assert result['costs']['authority_grant_validations']*6==result['costs']['control_TX_bytes']
    assert len((tmp_path/'authority_state.bin').read_bytes())==31*6
    assert len((tmp_path/'final_state.bin').read_bytes())==31*139
    if transport=='explicit':
        assert result['costs']['data_queries']==60 and result['costs']['control_TX_bytes']==360
    elif policy=='static':
        assert result['costs']['data_queries']==116 and result['costs']['control_TX_bytes']==24
    elif policy=='cyclic':
        assert result['costs']['data_queries']==56 and result['costs']['control_TX_bytes']==372
    if policy=='static':
        assert cost['raw_TX_bytes'][1]==18 and cost['B12_overflows'][1]==1


def test_excluded_decision_precedes_current_counts_and_labels_and_keeps_control_tick_onsets(tmp_path):
    # A nonzero public bias gives a deterministic legal policy without task labels.
    model={'theta':[1.]+[0.]*806,'mean':[0.]*806,'std':[1.]*806}
    on=np.zeros((60,31),np.uint16);off=on.copy();y=np.zeros(60,np.int64);mask=np.ones(60,bool)
    first=tmp_path/'first';first.mkdir();second=tmp_path/'second';second.mkdir()
    run.simulate(first,on,off,y,mask,(2,8),0,'persistent','excluded',model)
    poisoned=on.copy();poisoned[30:]=65535
    run.simulate(second,poisoned,off,(y+7)%11,mask,(2,8),0,'persistent','excluded',model)
    a=run.load_npz(first/'boundary.npz');b=run.load_npz(second/'boundary.npz')
    assert np.array_equal(a['modes'],b['modes'])
    assert np.array_equal(a['features'],b['features'])
    rows=run.load_npz(first/'rows.npz')
    assert len(rows['scene_ticks'])==60 and 0 in rows['scene_ticks'] and 30 in rows['scene_ticks']


def test_explicit_cyclic_grants_address_next_data_tick():
    packets=run.packet_batch('explicit',0,(2,8),30,0,())
    from autorole.data.casas_query_authority import decode_grant
    assert tuple(decode_grant(p).node for p in packets)==(0,1)
    assert tuple(decode_grant(p).valid_from for p in packets)==(31,31)
