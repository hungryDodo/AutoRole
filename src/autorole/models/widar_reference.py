"""Frozen first-window header reference rows for the Widar matched baseline."""
from __future__ import annotations
import numpy as np

_VALUE=np.asarray((6,7,8,12),np.int64)
_COUNT=np.asarray((3,4,5,0),np.int64)

def _require(ok,message):
    if not ok:raise ValueError(message)

def _profile(profile):
    if profile=='cheap':return 13,60
    if profile=='full':return 29,124
    raise ValueError('profile')

def center_from_raw(raw,*,profile):
    """Rebuild centered rows from the reference-aware raw transcript, without mutation."""
    step,width=_profile(profile);x=np.asarray(raw)
    _require(x.ndim==2 and x.shape[1]==width and x.dtype==np.float64 and np.isfinite(x).all(),'raw reference rows')
    values=x[:,-8:-4];flags=x[:,-4:]
    _require(np.all((flags==0)|(flags==1)),'reference flags')
    valid=flags.astype(np.uint8)
    out=x.copy()
    for row in range(len(out)):
        for tick in range(4):
            base=tick*step
            for j,(value,count) in enumerate(zip(_VALUE,_COUNT)):
                if valid[row,j] and out[row,base+count]>0:
                    out[row,base+value]-=values[row,j]
    return out

def reference_rows(cheap,heavy=None,*,centered=False):
    """Return causal four-window rows plus the retained first-window reference state."""
    cheap=np.asarray(cheap)
    _require(type(centered) is bool,'centered must be boolean')
    _require(cheap.ndim==2 and cheap.dtype==np.int32 and cheap.shape[1]==13 and len(cheap)>=4,'cheap [W,13] int32')
    if heavy is None:
        step=13;source=cheap.astype(np.float64)
    else:
        heavy=np.asarray(heavy);_require(heavy.ndim==2 and heavy.dtype==np.int8 and heavy.shape==(len(cheap),16),'heavy [W,16] int8')
        step=29;source=np.concatenate((cheap,heavy),axis=1).astype(np.float64)
    values=cheap[0,_VALUE].astype(np.int32,copy=True);valid=(cheap[0,_COUNT]>0).astype(np.uint8,copy=True)
    rows=[];host_subtractions=0
    subtractions=int(sum(bool(valid[j] and cheap[tick,count]>0)
                         for tick in range(len(cheap)) for j,count in enumerate(_COUNT))) if centered else 0
    for end in range(3,len(cheap)):
        part=source[end-3:end+1].copy()
        if centered:
            for tick in range(4):
                for j,(value,count) in enumerate(zip(_VALUE,_COUNT)):
                    if valid[j] and cheap[end-3+tick,count]>0:
                        part[tick,value]-=values[j]
                        host_subtractions+=1
        rows.append(np.concatenate((part.reshape(-1),values.astype(np.float64),valid.astype(np.float64))))
    X=np.asarray(rows,dtype=np.float64);width=4*step+8
    _require(X.shape==(len(cheap)-3,width),'reference row layout')
    return {'X':X,'reference_values':values,'reference_valid':valid,'centering_subtractions':int(subtractions),
            'host_reconstruction_subtractions':host_subtractions}
