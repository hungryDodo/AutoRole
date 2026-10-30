"""Independent scalar/NumPy oracle for the frozen Freiburg paid-context pilot.

It intentionally imports no producer module.  The affine kernel is Python-int
nearest-even arithmetic, providing an ABI cross-check as well as a replay.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import struct
import numpy as np

ARMS = ("ACTIVE_CONTEXT", "IGNORED_CONTEXT", "COMPILED_CONTEXT", "DENSE",
        "LOCAL_MATCHED", "LOCAL_ECONOMICAL") + tuple(f"STATIC{i}" for i in range(16))
ACTIVE_CONTEXT, IGNORED_CONTEXT, COMPILED_CONTEXT, DENSE, LOCAL_MATCHED, LOCAL_ECONOMICAL = range(6)
Q30 = 1 << 30

def _even(n: int, d: int) -> int:
    if d <= 0: raise ValueError("nonpositive divisor")
    s = -1 if n < 0 else 1; q, r = divmod(abs(int(n)), int(d))
    return s * (q + int(2*r > d or (2*r == d and q & 1)))

def _code(x: int) -> tuple[int, bool]:
    q = _even(x, 100); return min(127, max(-127, q)), not -127 <= q <= 127

def _export(w: np.ndarray, b: float) -> dict[str, object]:
    w = np.asarray(w, float)
    if w.shape != (5,) or not np.isfinite(w).all() or not np.isfinite(b): raise ValueError("invalid affine")
    scale = float(np.max(np.abs(w))/127) if np.any(w) else 1/127
    qw = np.rint(w/scale).astype(np.int64); qb = int(np.rint(b/(.1*scale))); m = int(np.rint(100*scale*Q30))
    bound = abs(qb) + 127*sum(abs(int(x)) for x in qw)
    if np.any(qw < -127) or np.any(qw > 127) or bound > (1<<31)-1 or bound*m >= (1<<63)-1: raise ValueError("unsafe export")
    return {"weights": qw.astype(int).tolist(), "bias": qb, "scale": scale, "multiplier": m,
            "accumulator_bound": bound, "product_bound": bound*m}

def _affine(codes: np.ndarray, integer: Mapping[str, object]) -> tuple[int, int]:
    weights = [int(x) for x in integer["weights"]]
    if len(codes) != 5 or len(weights) != 5: raise ValueError("five codes required")
    acc = int(integer["bias"]) + sum(int(x)*w for x,w in zip(codes, weights, strict=True))
    if abs(acc) > (1<<31)-1: raise ValueError("int32 overflow")
    prod = acc * int(integer["multiplier"])
    if abs(prod) >= (1<<63)-1: raise ValueError("int64 overflow")
    return _even(prod, Q30), acc

def _curve(v: np.ndarray, o: np.ndarray) -> dict[str, object]:
    f=[]; support=[]
    for hour in range(24):
        take=((np.arange(len(v)-1)%24 == hour)[:,None] & o[:-1] & o[1:]); count=take.sum(0)
        if not np.any(count): raise ValueError("unsupported curve hour")
        mean=np.divide(np.where(take,v[1:]-v[:-1],0.).sum(0), count, out=np.zeros(v.shape[1]), where=count!=0)
        f.append(float(mean[count!=0].mean())); support.append(count.astype(int).tolist())
    raw=np.rint(np.asarray(f)*100).astype(np.int64)
    return {"float":f,"codes":np.clip(raw,-127,127).astype(int).tolist(),"clipped":int(np.count_nonzero(abs(raw)>127)),"support":support}

def _own(v: np.ndarray, o: np.ndarray, curve: Mapping[str, object]):
    h,n=v.shape; milli=np.rint(np.where(o,v,0.)*1000).astype(np.int64); qc=np.asarray(curve["codes"],np.int64); fc=np.asarray(curve["float"],float)
    q=np.zeros((h,n,5),np.int8); fp=np.zeros((h,n,5)); ready=np.zeros((h,n),bool)
    for t in range(5,h):
        for j in range(n):
            if o[t-5:t+1,j].all():
                ready[t,j]=True
                for k,s in enumerate(range(t-5,t)):
                    q[t,j,k]=_code(int(milli[s+1,j]-milli[s,j]-10*qc[s%24]))[0]
                    fp[t,j,k]=v[s+1,j]-v[s,j]-fc[s%24]
    return milli,q,fp,ready

def _ridge(x:np.ndarray,y:np.ndarray,node:np.ndarray,n:int):
    count=np.bincount(node,minlength=n)
    if np.any(count<128): raise ValueError("insufficient equal-node common support")
    wt=1/(n*count[node]); mx=(x*wt[:,None]).sum(0)/wt.sum(); my=float((y*wt).sum()/wt.sum())
    xc=x-mx; yc=y-my; normal=xc.T@(xc*wt[:,None])+.001*np.eye(5); rhs=xc.T@(wt*yc)
    w=np.linalg.solve(normal,rhs); return w,my-float(mx@w),float(np.max(abs(normal@w-rhs))),count

def reference_fit(values: object, observed: object, route: object) -> dict[str, object]:
    """Independent curve/B/mu/alpha fit with the frozen 699 common support."""
    v=np.asarray(values,float); o=np.asarray(observed,bool); r=np.asarray(route,np.int64)
    if v.ndim!=2 or o.shape!=v.shape or r.shape!=(v.shape[1],) or np.any(r==np.arange(v.shape[1])): raise ValueError("invalid fit arrays")
    curve=_curve(v,o); milli,q,fp,ready=_own(v,o,curve); h,n=v.shape; qc=np.asarray(curve["codes"],np.int64)
    sender=np.zeros((h,n),np.int8); valid=np.zeros((h,n),bool)
    for t in range(1,h):
        valid[t]=o[t]&o[t-1]
        for j in np.flatnonzero(valid[t]): sender[t,j]=_code(int(milli[t,j]-milli[t-1,j]-10*qc[(t-1)%24]))[0]
    future=np.zeros_like(o); future[:-1]=o[1:]; common=ready&future; common[1:] &= valid[1:,r]&valid[:-1,r]
    t,j=np.nonzero(common); y=v[t+1,j]-v[t,j]-np.asarray(curve["float"])[t%24]
    b,bb,be,count=_ridge(fp[t,j],y,j,n); mutarget=sender[t,r[j]].astype(float)*.1
    mu,mb,me,_=_ridge(fp[t,j],mutarget,j,n); e=y-(fp[t,j]@b+bb); z=mutarget-(fp[t,j]@mu+mb); wt=1/(n*count[j]); den=float((wt*z*z).sum()); alpha=float((wt*z*e).sum()/den) if den else 0.
    correction=np.array([alpha,-alpha,0.,0.,0.])
    return {"curve":curve,"models":{"B":{"weights":b.tolist(),"bias":bb,"integer":_export(b,bb),"normal_equation_max_abs_residual":be},"MU":{"weights":mu.tolist(),"bias":mb,"integer":_export(mu,mb),"normal_equation_max_abs_residual":me},"CORRECTION":{"weights":correction.tolist(),"bias":0.,"integer":_export(correction,0.)}},"alpha":alpha,"common_train_counts":count.astype(int).tolist(),"common_mask":common}

def _static(t: int, rotation: int, total: int) -> bool:
    cycle, offset = divmod(t,16)
    if total-16*cycle >= 16: return offset in {((16*k)//5+rotation)%16 for k in range(5)}
    return offset < 8 and offset in {((8*k)//3+rotation)%8 for k in range(3)}

def reference_block(values: object, observed: object, route: object, models: Mapping[str, object]) -> dict[str, np.ndarray]:
    """Independent causal L16 replay, including reverse hints and per-receiver cache."""
    v=np.asarray(values,float); o=np.asarray(observed,bool); r=np.asarray(route,np.int64)
    if v.ndim!=2 or o.shape!=v.shape or r.shape!=(v.shape[1],) or np.any(r==np.arange(v.shape[1])): raise ValueError("invalid block arrays")
    curve=models["curve"]; heads:Mapping[str,Any]=models["models"]
    if not {"B","MU","CORRECTION"} <= set(heads): raise ValueError("missing frozen heads")
    h,n=v.shape; a=len(ARMS); milli,ownq,ownfp,ready=_own(v,o,curve); qc=np.asarray(curve["codes"],np.int64); fc=np.asarray(curve["float"],float)
    sender=np.zeros((h,n),np.int8); valid=np.zeros((h,n),bool)
    for t in range(1,h):
        valid[t]=o[t]&o[t-1]
        for j in np.flatnonzero(valid[t]): sender[t,j]=_code(int(milli[t,j]-milli[t-1,j]-10*qc[(t-1)%24]))[0]
    actions=np.zeros((h,n,a),bool); pred=np.full((h,n,a),np.nan); shadow=pred.copy(); hint_current=np.zeros((h,n,2),np.int8); hint_publish=np.zeros((h,n),bool)
    cache_code=np.zeros((h,n,n),np.int8); cache_valid=np.zeros((h,n,n),bool); cache_tick=np.full((h,n,n),-1,np.int64)
    code_state=np.zeros((n,n),np.int8); valid_state=np.zeros((n,n),bool); tick_state=np.full((n,n),-1,np.int64); plan=np.full((n,3),3,np.int8); indegree=np.bincount(r,minlength=n)
    bint=heads["B"]["integer"]; muint=heads["MU"]["integer"]; cint=heads["CORRECTION"]["integer"]
    for t in range(h):
        if t%16==0:
            for receiver in range(n):
                if ready[t,receiver]:
                    mu,_=_affine(ownq[t,receiver],muint); code_state[r[receiver],receiver]=_code(mu)[0]; valid_state[r[receiver],receiver]=True
                else: code_state[r[receiver],receiver]=0; valid_state[r[receiver],receiver]=False
                tick_state[r[receiver],receiver]=t; hint_current[t,receiver]=(code_state[r[receiver],receiver],int(valid_state[r[receiver],receiver])); hint_publish[t,receiver]=True
        cache_code[t]=code_state; cache_valid[t]=valid_state; cache_tick[t]=tick_state
        # Decide at slot 1, then retain that plan until the fallback slot 3.
        if t%4==1:
            for source in range(n):
                sub=np.flatnonzero(r==source); usable=(len(sub)>0 and t>0 and valid[t,source] and valid[t-1,source] and np.all(valid_state[source,sub]) and np.all(t-tick_state[source,sub]<16))
                if usable:
                    now=sum((int(sender[t,source])-int(code_state[source,x]))**2 for x in sub); old=sum((int(sender[t-1,source])-int(code_state[source,x]))**2 for x in sub)
                    plan[source,0]=plan[source,2]=1 if now>=old else 3
                    plan[source,1]=1 if int(sender[t,source])**2>=int(sender[t-1,source])**2 else 3
                else: plan[source]=3
        for source in range(n):
            live=indegree[source]>0
            actions[t,source,ACTIVE_CONTEXT]=live and t%4==plan[source,0]; actions[t,source,COMPILED_CONTEXT]=live and t%4==plan[source,2]; actions[t,source,IGNORED_CONTEXT]=live and t%4==plan[source,1]; actions[t,source,DENSE]=live
            for rotation in range(16): actions[t,source,6+rotation]=live and _static(t,rotation,h)
        for receiver in range(n):
            source=int(r[receiver])
            for arm in range(a):
                if not ready[t,receiver]: continue
                base,_=_affine(ownq[t,receiver],bint); basefp=v[t,receiver]+fc[t%24]+float(ownfp[t,receiver]@np.asarray(heads["B"]["weights"],float))+float(heads["B"]["bias"])
                pred[t,receiver,arm]=(milli[t,receiver]+10*qc[t%24]+base)/1000; shadow[t,receiver,arm]=basefp
                if arm in (LOCAL_MATCHED,LOCAL_ECONOMICAL) or not (actions[t,source,arm] and valid[t,source]): continue
                mu,_=_affine(ownq[t,receiver],muint); muq,_=_code(mu); correction,_=_affine(np.asarray([sender[t,source],muq,0,0,0],np.int8),cint)
                pred[t,receiver,arm]=(milli[t,receiver]+10*qc[t%24]+base+correction)/1000; mufp=float(ownfp[t,receiver]@np.asarray(heads["MU"]["weights"],float))+float(heads["MU"]["bias"]); shadow[t,receiver,arm]=basefp+float(models["alpha"])*(float(sender[t,source])*.1-mufp)
    # Each receiver has one subscription, so this compact view is precisely
    # the cache entry held at its source; the full source/receiver matrix is
    # retained for auditing fan-out and zero-degree pruning.
    compact_code=np.empty((h,n),np.int8); compact_valid=np.empty((h,n),bool); compact_tick=np.empty((h,n),np.int64)
    for receiver in range(n):
        compact_code[:,receiver]=cache_code[:,r[receiver],receiver]
        compact_valid[:,receiver]=cache_valid[:,r[receiver],receiver]
        compact_tick[:,receiver]=cache_tick[:,r[receiver],receiver]
    return {"actions":actions,"publication_mask":actions.copy(),"predictions":pred,"shadow":shadow,"FPshadow":shadow,"ready":ready,"owncodes":ownq,"sender_codes":sender,"sender_valid":valid,"hint_current":hint_current,"hint_publications":hint_publish,"cached_hint":np.stack((compact_code,compact_valid.astype(np.int8)),axis=2),"cached_hint_tick":compact_tick,"cached_hint_code":cache_code,"cached_hint_valid":cache_valid,"cached_hint_matrix_tick":cache_tick}

def reference_state(values: object, observed: object, route: object, trace: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rebuild the fixed public state ABI from this reference replay alone."""
    v=np.asarray(values,float); o=np.asarray(observed,bool); r=np.asarray(route,np.int64)
    actions=np.asarray(trace["actions"],bool); sender=np.asarray(trace["sender_codes"],np.int8); qvalid=np.asarray(trace["sender_valid"],bool)
    h,n=v.shape; a=len(ARMS); degree=np.bincount(r,minlength=n); width=44+6*int(degree.max())
    if o.shape!=v.shape or r.shape!=(n,) or actions.shape!=(h,n,a): raise ValueError("invalid state inputs")
    state=np.zeros((h,n,a,width),np.uint8); cache=np.zeros((h,n,a,6),np.uint8)
    ccode=np.asarray(trace["cached_hint_code"],np.int8); cvalid=np.asarray(trace["cached_hint_valid"],bool); ctick=np.asarray(trace["cached_hint_matrix_tick"],np.int64)
    last=np.zeros(n,np.int64); has=np.zeros(n,bool)
    paid={ACTIVE_CONTEXT,IGNORED_CONTEXT,COMPILED_CONTEXT}
    for t in range(h):
        here=np.flatnonzero(o[t]); last[here]=np.rint(v[t,here]*1000).astype(np.int64); has[here]=True
        for ai in range(a):
            if ai in paid:
                for receiver in range(n):
                    packed=struct.pack("<bBI",int(ccode[t,r[receiver],receiver]),int(cvalid[t,r[receiver],receiver]),max(0,int(ctick[t,r[receiver],receiver])))
                    cache[t,receiver,ai]=np.frombuffer(packed,np.uint8)
        for node in range(n):
            own=b""
            for slot in range(6):
                j=t-((t-slot)%6)
                own += struct.pack("<iB",int(np.rint(v[j,node]*1000)) if j>=0 and o[j,node] else 0,int(j>=0 and o[j,node]))
            own += struct.pack("<iBBI",int(last[node]),int(has[node]),t%6,t)
            source=int(r[node]); subscribers=np.flatnonzero(r==node)
            for ai,name in enumerate(ARMS):
                state[t,node,ai,:40]=np.frombuffer(own,np.uint8)
                if ai==LOCAL_ECONOMICAL: continue
                previous=int(sender[t,node]) if ai in paid and degree[node]>0 else 0
                previous_ok=int(qvalid[t,node]) if ai in paid and degree[node]>0 else 0
                base=t-((t-1)%4)
                planned=int(base>=0 and actions[base,node,ai]) if ai in paid else 0
                pending=int(base<0 or not actions[base,source,ai]) if ai in paid else 0
                tail=bytes((previous&255,previous_ok,planned,pending))
                if ai in paid:
                    for receiver in subscribers:
                        tail += struct.pack("<bBI",int(ccode[t,node,receiver]),int(cvalid[t,node,receiver]),max(0,int(ctick[t,node,receiver])))
                state[t,node,ai,40:40+len(tail)]=np.frombuffer(tail,np.uint8)
    return {"state":state,"receivercache":cache,"cache":cache}

__all__=["ARMS","reference_fit","reference_block","reference_state"]
