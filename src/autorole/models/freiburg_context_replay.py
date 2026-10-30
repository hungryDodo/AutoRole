"""Regenerate INT8 forecasts from paid own state and reconstructed peer frames.

Only own40 and received frames enter prediction. Other retained state bytes,
legacy packet headers, target masks and truth never enter the decoder.
"""
from __future__ import annotations
import numpy as np
from autorole.models.freiburg_forecast import quantize_residual
from autorole.models.int8_affine import forward_affine


def signed32(bytes4):
    b=np.asarray(bytes4,dtype=np.uint8)
    value=sum(b[...,i].astype(np.uint32) << (8*i) for i in range(4))
    return np.ascontiguousarray(value).view(np.int32).astype(np.int64)


def regenerate(state,received,presence,curve,models,arm_names):
    state=np.asarray(state,dtype=np.uint8);received=np.asarray(received,dtype=np.uint8)
    presence=np.asarray(presence,dtype=bool)
    H,N,A,_=state.shape
    if state.shape!=(H,N,A,70) or received.shape!=(H,N,A,8) or presence.shape!=(H,N,A):
        raise ValueError('unsupported reconstructed replay shape')
    own=state[:,:,:,:40]
    if not np.array_equal(own,np.broadcast_to(own[:,:,0:1],own.shape)):
        raise ValueError('own observations differ between matched arms')
    ring=own[:,:,0,:30].reshape(H,N,6,5)
    temperature=signed32(ring[...,:4]);valid=ring[...,4].astype(bool)
    anchor=signed32(own[:,:,0,30:34]);has=own[:,:,0,34].astype(bool)
    cq=np.asarray(curve['codes'],dtype=np.int64)
    codes=np.zeros((H,N,A,5),np.int8);head=np.full((H,N,A),-1,np.int8)
    residual=np.zeros((H,N,A),np.int64);accumulators=residual.copy()
    predictions=np.full((H,N,A),np.nan)
    for t in range(H):
        ready=valid[t].all(axis=1)&(t>=5)
        order=[(t-5+i)%6 for i in range(6)]
        values=temperature[t][:,order]
        q,_=quantize_residual(np.diff(values,axis=1)-10*cq[(np.arange(t-5,t))%24])
        for a,name in enumerate(arm_names):
            head[t,:,a]=np.where(has[t],0,-1)
            predictions[t,has[t],a]=anchor[t,has[t]]/1000
            use=ready&presence[t,:,a]&(received[t,:,a,7]!=0)
            if name in ('LOCAL_MATCHED','LOCAL_ECONOMICAL'):use[:]=False
            ids=np.flatnonzero(ready);codes[t,ids,a]=q[ids];head[t,ids,a]=1
            current=np.flatnonzero(use)
            codes[t,current,a,:4]=q[current,1:]
            codes[t,current,a,4]=0 if name=='PAID_ZERO' else received[t,current,a,6].astype(np.int8)
            head[t,current,a]=2
    for mode,name in ((1,'OWN5'),(2,'CURRENT_PEER')):
        select=head==mode;model=models[name]['integer'];q=codes[select]
        residual[select]=forward_affine(q,model)
        accumulators[select]=q.astype(np.int64)@np.asarray(model['weights'],np.int64)+model['bias']
    for t in range(H):
        for a in range(A):
            select=head[t,:,a]>=1
            predictions[t,select,a]=(temperature[t,select,t%6]+10*cq[t%24]+residual[t,select,a])/1000
    return dict(codes=codes,head=head,residual_predictions=residual,accumulators=accumulators,predictions=predictions)
