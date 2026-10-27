"""Source-free differential replay of delayed and sparse observation contracts."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import replay_casas_local_observations as independent
from autorole.data.casas_context import receiver_features, simulate_context
from autorole.data.casas_direct import simulate_direct


@pytest.mark.parametrize('arm',['CUR','HIST','coarse','NULL','fifo','lifo','history_k1','full_current','full_history'])
def test_all_wire_and_receiver_contracts_have_an_independent_replay(arm):
    on=np.zeros((80,31),np.uint16); off=on.copy()
    on[2,0]=3; on[5,0]=7; on[7,13]=65535; off[8,13]=99; on[19,30]=1; on[31,0]=2
    offset=86400; mask=independent.fixed_mask(len(on),offset)
    codes=np.full(on.shape,255,np.uint8); codes[mask]=0
    if arm!='NULL': codes[mask]=(np.argwhere(mask)[:,0]//7)%11
    if arm in ('CUR','HIST','coarse','NULL'):
        trace=simulate_context(on,off,codes,mask,offset,'sparse')
    else: trace=simulate_direct(on,off,offset,arm)
    proof=independent.verify(arm,'assessment',on=on,off=off,mask=mask,tick_offset=offset,
        wire=np.frombuffer(trace['streams'],np.uint8),offsets=trace['offsets'],coords=trace['coords'],codes=codes,
        source_ticks=trace.get('source_ticks'),expired_records=trace.get('expired_records'))
    for key,value in proof['observation'].items(): assert np.array_equal(value,trace[key]),key
    expected=hashlib.sha256(receiver_features(trace).astype('<f8').tobytes()).hexdigest()
    assert proof['feature_sha256']==expected
    assert proof['reports']==len(trace['coords'])
    if 'tx_bytes_per_tick' in trace: assert np.array_equal(proof['tx_bytes_per_tick'],trace['tx_bytes_per_tick'])


def test_noncanonical_padding_rejected():
    # Raw 9-byte escape has only 70 significant bits.
    value=(1<<37)|(32<<38)|(1<<71)
    with pytest.raises(ValueError,match='padding'):
        independent.decode(value.to_bytes(9,'little'),'raw')
