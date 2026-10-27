from __future__ import annotations
import sys
from pathlib import Path
import pytest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import run_casas_queue_ring as runner

def test_parse_typed_records_and_truncation():
    job=bytes([0,30])+ (43).to_bytes(4,'little') + b'\0'*18 + bytes([0])
    final=bytes([2])+b'\0'*(31*139)+(44).to_bytes(4,'little')
    jobs,expired,state,next_tick=runner.parse(job+final)
    assert jobs[0][0:2]==(30,43) and not expired and len(state)==31*139 and next_tick==44
    with pytest.raises(ValueError):runner.parse(job[:-1])

def test_raw_global_clock_and_legacy_order_are_not_assumed_sorted():
    packet=runner.raw(30,86400,65535,0)
    assert runner.decode_raw(packet)==(30,86400,65535,0)
    mask=runner.mask(2,43)
    assert mask.sum()==4 and mask.dtype==bool

def test_raw_padding_poison_and_source_reader_never_names_labels():
    packet=bytearray(runner.raw(0,7,1,0)); packet[4]|=0x20
    with pytest.raises(ValueError):runner.decode_raw(packet)
    text=runner.Path(runner.__file__).read_text()
    assert 'target_ids' not in text and 'scored_mask' not in text

def test_source_only_requests_the_two_counter_fields(monkeypatch):
    requested=[]
    class Archive:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def __getitem__(self,key):
            requested.append(key)
            assert key in ('on_counts','off_counts')
            return np.broadcast_to(np.zeros(31,np.uint16),(120960,31))
    monkeypatch.setattr(runner.np,'load',lambda *a,**k:Archive())
    on,off,offset=runner.source('unused','train')
    assert requested==['on_counts','off_counts'] and on.shape==off.shape==(86400,31) and offset==0

@pytest.mark.parametrize('policy',['fifo','lifo'])
def test_full_c_replay_rejects_job_history_and_final_state_poison(tmp_path,policy):
    from autorole.data.casas_direct import simulate_direct
    on=np.zeros((77,31),np.uint16);off=on.copy();on[2:60,0]=65535;off[9,13]=65535
    reference=simulate_direct(on,off,tick_offset=43,kind=policy)
    reference['wire']=np.frombuffer(reference['streams'],np.uint8)
    records,layout,_=runner.run_c(on,off,policy,43,tmp_path)
    assert layout['charged_payload_bytes']==143 and runner.verify(on,off,43,policy,records,reference)['jobs']==154
    poison=bytearray(records);assert poison[0]==0;poison[10]^=1
    with pytest.raises(ValueError,match='H30'):runner.verify(on,off,43,policy,bytes(poison),reference)
    poison=bytearray(records);poison[-5]^=1
    with pytest.raises(ValueError,match='final rings'):runner.verify(on,off,43,policy,bytes(poison),reference)
