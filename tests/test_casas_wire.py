from __future__ import annotations
import numpy as np
import pytest
from autorole.data.casas_wire import *

def test_raw_boundaries_and_escape_canonicality():
 assert decode_raw(encode_raw(30,2**32-1,31,0))==(30,2**32-1,31,0)
 assert len(encode_raw(0,0,32,65535))==9
 with pytest.raises(ValueError):decode_raw(bytes(9))
 for bad in ((31,0,0,0),(False,0,0,0),(0,-1,0,0)):
  with pytest.raises(ValueError):encode_raw(*bad)

def test_hard_and_scores_are_fixed_synthetic_payloads():
 assert decode_hard(encode_hard(1,9,10))==(1,9,10)
 assert decode_scores(encode_scores(2,7,[-128,*range(-4,5),127]))==(2,7,(-128,*range(-4,5),127))
 with pytest.raises(ValueError):encode_hard(0,0,11)

def test_history_boundaries_padding_and_escape():
 x=encode_history(0,3,31,0,0,30,1023,0);assert len(x)==10 and decode_history(x)==(0,3,31,0,0,30,1023,0)
 x=encode_history(0,2**32-1,32,65535,0,0,1024,30*65535);assert len(x)==16 and decode_history(x)==(0,2**32-1,32,65535,0,0,1024,30*65535)
 with pytest.raises(ValueError):decode_history(bytes(16))
 with pytest.raises(ValueError):encode_history(0,0,2,0,31,0,2,0)

def test_history_age_window_reset_and_nonmutation():
 on=np.zeros((32,31),np.uint16);off=on.copy();on[0,0]=1;before=on.copy();h=build_history(on,off)
 assert h['age_on'][0,0]==0 and h['age_on'][29,0]==29 and h['age_on'][30,0]==30
 assert h['rolling_on'][29,0]==1 and h['rolling_on'][30,0]==0 and np.array_equal(on,before)
 later=on.copy();later[31,1]=65535;z=build_history(later,off);assert np.array_equal(h['rolling_on'][:31],z['rolling_on'][:31])

def test_padding_reserved_and_nonbyte_inputs_rejected():
 raw=bytearray(encode_raw(0,0,32,0));raw[-1]|=0x80
 hist=bytearray(encode_history(0,0,1,0,0,30,1,0));hist[-1]|=0x80
 hard=bytearray(encode_hard(0,0,1));hard[-1]|=0x80
 for fn,value in ((decode_raw,raw),(decode_history,hist),(decode_hard,hard),(decode_scores,17)):
  with pytest.raises(ValueError):fn(value)
 reserved=(31).to_bytes(6,'little')
 with pytest.raises(ValueError):decode_raw(reserved)

def test_push_reconstruction_and_conditional_k2_witness():
 on=np.zeros((3,31),np.uint16);off=on.copy();on[0,2]=4;h=build_history(on,off)
 rebuilt=np.zeros_like(on)
 for t in range(3):
  for n in range(31):
   if on[t,n] or off[t,n]:assert decode_raw(encode_raw(n,t,on[t,n],off[t,n]))==(n,t,int(on[t,n]),int(off[t,n]));rebuilt[t,n]=on[t,n]
 assert np.array_equal(rebuilt,on)
 clean=build_history(np.zeros_like(on),off)
 assert np.array_equal(h['current_on'][1,:2],clean['current_on'][1,:2])
 assert h['rolling_on'][1,2]!=clean['rolling_on'][1,2]  # node 2 was unselected at tick 0, paid later at tick 1

@pytest.mark.parametrize('x',[(np.zeros((2,30),int),np.zeros((2,30),int)),(np.zeros((2,31),float),np.zeros((2,31),float)),(np.full((2,31),65536,int),np.zeros((2,31),int))])
def test_history_rejects_bad_arrays(x):
 with pytest.raises(ValueError):build_history(*x)
 with pytest.raises(ValueError):build_history(np.zeros((1,31),np.uint16),np.zeros((2,31),np.uint16))
