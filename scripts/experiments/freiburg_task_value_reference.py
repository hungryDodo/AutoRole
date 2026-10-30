"""Independent scalar/NumPy oracle for frozen Freiburg direct task value."""
from __future__ import annotations
from collections.abc import Mapping
import struct
from fractions import Fraction
import numpy as np

ARMS=("DIRECT_TASK_LOSS","COMPILED_DIRECT")+tuple(f"STATIC{i}" for i in range(16))+("TRAIN_SELECTED_STATIC","DENSE","LOCAL_MATCHED","LOCAL_ECONOMICAL")
DIRECT_TASK_LOSS,COMPILED_DIRECT=0,1
TRAIN_SELECTED_STATIC,DENSE,LOCAL_MATCHED,LOCAL_ECONOMICAL=18,19,20,21
Q30=1<<30; I32=(1<<31)-1; I64=(1<<63)-1

def _even(n:int,d:int)->int:
    if d<=0: raise ValueError("nonpositive divisor")
    s=-1 if n<0 else 1; q,r=divmod(abs(int(n)),int(d))
    return s*(q+int(2*r>d or (2*r==d and q&1)))
def _code(x:int)->tuple[int,bool]:
    q=_even(x,100); return min(127,max(-127,q)), -127<=q<=127
def _poly(q:int,p:int)->np.ndarray:
    q,p=int(q),int(p)
    return np.asarray((q,p,_even(q*q,127),_even(q*p,127),_even(p*p,127)),np.int8)
def _affine(codes:object, model:Mapping[str,object])->tuple[int,int]:
    c=[int(x) for x in np.asarray(codes).reshape(-1)]; w=[int(x) for x in model["weights"]] # type: ignore[index]
    if len(c)!=5 or len(w)!=5 or any(x<-127 or x>127 for x in c+w): raise ValueError("five signed codes required")
    a=int(model["bias"])+sum(x*y for x,y in zip(c,w,strict=True))
    if abs(a)>I32: raise ValueError("int32 overflow")
    z=a*int(model["multiplier"])
    if abs(z)>=I64: raise ValueError("int64 overflow")
    return _even(z,Q30),a
def _export(w:np.ndarray,b:float)->dict[str,object]:
    w=np.asarray(w,float)
    if w.shape!=(5,) or not np.isfinite(w).all() or not np.isfinite(b): raise ValueError("invalid affine")
    scale=float(np.max(abs(w))/127) if np.any(w) else 1/127; iw=np.rint(w/scale).astype(np.int64); ib=int(np.rint(b/(.1*scale))); m=int(np.rint(100*scale*Q30)); bound=abs(ib)+127*sum(abs(int(x)) for x in iw)
    if np.any(iw<-127) or np.any(iw>127) or abs(ib)>I32 or bound>I32 or m<0 or bound*m>=I64: raise ValueError("unsafe export")
    return {"weights":iw.astype(int).tolist(),"bias":ib,"scale":scale,"multiplier":m,"accumulator_bound":bound,"product_bound":bound*m}
def _inputs(values:object,observed:object,route:object):
    v=np.asarray(values,float); o=np.asarray(observed,bool); r=np.asarray(route,np.int64)
    if v.ndim!=2 or o.shape!=v.shape or r.shape!=(v.shape[1],) or np.any(r<0)|np.any(r>=v.shape[1])|np.any(r==np.arange(v.shape[1])): raise ValueError("invalid arrays")
    return v,o,r
def _parent(p:Mapping[str,object]):
    try: curve,b,mu,c,a=p["curve"],p["b"],p["mu"],p["correction"],float(p["alpha"])
    except (KeyError,TypeError,ValueError) as e: raise ValueError("invalid flat parent") from e
    if not isinstance(curve,Mapping) or not all(isinstance(x,Mapping) for x in (b,mu,c)) or not np.isfinite(a): raise ValueError("invalid parent")
    # b and mu are full heads; correction is already its integer export.
    if not isinstance(b.get("integer"),Mapping) or not isinstance(mu.get("integer"),Mapping): raise ValueError("invalid parent heads")
    return curve,b,mu,c,a
def _own(v,o,curve):
    h,n=v.shape; milli=np.rint(np.where(o,v,0.)*1000).astype(np.int64); qc=np.asarray(curve["codes"],np.int64); fc=np.asarray(curve["float"],float)
    q=np.zeros((h,n,5),np.int8); fp=np.zeros((h,n,5)); ready=np.zeros((h,n),bool)
    for t in range(5,h):
        for j in np.flatnonzero(o[t-5:t+1].all(0)):
            ready[t,j]=True
            for k,s in enumerate(range(t-5,t)):
                q[t,j,k]=_code(int(milli[s+1,j]-milli[s,j]-10*qc[s%24]))[0]; fp[t,j,k]=v[s+1,j]-v[s,j]-fc[s%24]
    return milli,q,fp,ready
def _sender(milli,o,curve):
    h,n=o.shape; q=np.zeros((h,n),np.int8); one=np.zeros((h,n),bool); qc=np.asarray(curve["codes"],np.int64)
    for t in range(1,h):
        one[t]=o[t]&o[t-1]
        for j in np.flatnonzero(one[t]): q[t,j]=_code(int(milli[t,j]-milli[t-1,j]-10*qc[(t-1)%24]))[0]
    valid=one.copy(); valid[:2]=False; valid[2:]&=one[1:-1]
    return q,one,valid
def _common(ready,o,valid,r):
    # ``valid`` means both q_t and q_(t-1) are present (three observations),
    # so adding valid[t-1] here would incorrectly demand a fourth hour.
    future=np.zeros_like(o); future[:-1]=o[1:]; c=ready&future; c[:2]=False; c[2:]&=valid[2:,r]; return c
def _decode(milli,ownq,t,j,sq,curve,b,mu,correction):
    base,_=_affine(ownq[t,j],b["integer"]); local=(int(milli[t,j])+10*int(np.asarray(curve["codes"])[t%24])+base)/1000
    m,_=_affine(ownq[t,j],mu["integer"]); mq,_=_code(m); corr,_=_affine((sq,mq,0,0,0),correction)
    # Preserve the decoder's single integer anchor/residual division.
    return local,(int(milli[t,j])+10*int(np.asarray(curve["codes"])[t%24])+base+corr)/1000
def _ridge(x,y,node,n,active_count):
    cnt=np.bincount(node,minlength=n)
    if np.any(cnt[node.astype(int)]<128): raise ValueError("insufficient source fit rows")
    wt=1/(active_count*cnt[node]); mx=(x*wt[:,None]).sum(0)/wt.sum(); my=float((y*wt).sum()/wt.sum()); xc=x-mx; yc=y-my; normal=xc.T@(xc*wt[:,None])+.001*np.eye(5); rhs=xc.T@(wt*yc); w=np.linalg.solve(normal,rhs)
    return w,my-float(mx@w),float(np.max(abs(normal@w-rhs))),cnt
def _slots(total,main,tail):
    return (main if total>=16 else tail)
def _static(t,total,main,tail): return (t%16) in _slots(total-(t-t%16),main,tail)
def _own40(v,o,t,j):
    last=0; has=False
    for k in range(t+1):
        if o[k,j]: last=int(np.rint(v[k,j]*1000)); has=True
    raw=b""
    for slot in range(6):
        k=t-((t-slot)%6); raw+=struct.pack("<iB",int(np.rint(v[k,j]*1000)) if k>=0 and o[k,j] else 0,int(k>=0 and o[k,j]))
    return raw+struct.pack("<iBBI",last,int(has),t%6,t)

def _select_static(v,o,r,p,common):
    """Exhaustive train-only main/tail mask selection, lexicographic within 1e-12."""
    import itertools
    curve,b,mu,c,_=_parent(p); h,n=v.shape; milli,ownq,_,_=_own(v,o,curve); sender,_,_=_sender(milli,o,curve)
    # Decode each scored row once.  A schedule's SSE is local SSE minus its
    # selected current-vs-local gain; this keeps the 244,608 search bounded.
    base=np.zeros(n); count=np.zeros(n); main_gain=np.zeros((n,16)); tail_gain=np.zeros((n,8))
    for t,j in zip(*np.nonzero(common),strict=True):
        local,current=_decode(milli,ownq,int(t),int(j),int(sender[t,r[j]]),curve,b,mu,c); el=(v[t+1,j]-local)**2; ec=(v[t+1,j]-current)**2
        base[j]+=el; count[j]+=1
        if h-(int(t)-int(t)%16)<16: tail_gain[j,int(t)%16]+=el-ec
        else: main_gain[j,int(t)%16]+=el-ec
    if not np.all(count): raise ValueError("empty static common support")
    import math
    mains=list(itertools.combinations(range(16),5));tails=list(itertools.combinations(range(8),3))
    mg=[[sum(float(main_gain[j,s])for s in slots)for j in range(n)]for slots in mains]
    tg=[[sum(float(tail_gain[j,s])for s in slots)for j in range(n)]for slots in tails]
    scores=[]
    for m in mg:
        for t in tg:scores.append(sum(math.sqrt(max(0,float(base[j])-m[j]-t[j])/float(count[j]))for j in range(n))/n)
    minimum=min(scores);index=next(i for i,value in enumerate(scores)if value<=minimum+1e-12);mi,ti=divmod(index,len(tails))
    return {"main_slots":list(mains[mi]),"tail_slots":list(tails[ti]),"mean_node_RMSE_degC":scores[index],"global_minimum_RMSE_degC":minimum,"pairs":len(scores)}

def reference_labels(values:object,observed:object,route:object,parent:Mapping[str,object])->dict[str,object]:
    """Build the frozen label/support independently, without fitting any model."""
    v,o,r=_inputs(values,observed,route); curve,b,mu,c,_=_parent(parent); h,n=v.shape
    milli,ownq,_,ready=_own(v,o,curve); sender,one,valid=_sender(milli,o,curve); common=_common(ready,o,valid,r)
    labels=np.zeros((h,n),float); fitmask=np.zeros((h,n),bool); degree=np.bincount(r,minlength=n)
    for t in range(2,h-1):
        for source in np.flatnonzero(degree>0):
            if not valid[t,source]: continue
            receivers=np.flatnonzero((r==source)&common[t])
            if not len(receivers): continue
            for j in receivers:
                local,current=_decode(milli,ownq,t,int(j),int(sender[t,source]),curve,b,mu,c)
                labels[t,source]+=((v[t+1,j]-local)**2-(v[t+1,j]-current)**2)*h/int(common[:,j].sum())
            fitmask[t,source]=True
    return {"labels":labels,"fitmask":fitmask,"common_counts":common.sum(0).astype(int),"common_mask":common,
            "source_codes":sender,"source_packet_valid":one,"source_valid":valid,"features":np.asarray([[_poly(int(sender[t,j]),int(sender[t-1,j])) if t>=2 else np.zeros(5,np.int8) for j in range(n)] for t in range(h)],np.int8)}

def reference_fit(values:object,observed:object,route:object,parent:Mapping[str,object],*,label_trace=None,selected_static=None)->dict[str,object]:
    """Fit the sole permitted utility ridge, retaining every parent decoder value."""
    v,o,r=_inputs(values,observed,route); curve,_,_,_,_=_parent(parent); h,n=v.shape
    if label_trace is None:label_trace=reference_labels(v,o,r,parent)
    sender=np.asarray(label_trace["source_codes"],np.int8); valid=np.asarray(label_trace["source_valid"],bool); common=np.asarray(label_trace["common_mask"],bool); degree=np.bincount(r,minlength=n)
    xs=[]; ys=[]; nodes=[]; fit=np.asarray(label_trace["fitmask"],bool).sum(0).astype(np.int64); thresholds=np.zeros(n,np.int64)
    for t,source in zip(*np.nonzero(np.asarray(label_trace["fitmask"],bool)),strict=True):
        xs.append(_poly(int(sender[t,source]),int(sender[t-1,source]))); ys.append(float(np.asarray(label_trace["labels"])[t,source])); nodes.append(int(source))
    for t in range(2,h-1):
        for source in np.flatnonzero(degree>0):
            if valid[t,source]: thresholds[source]+=1
    active=degree>0
    if not xs or np.any(fit[active]<128): raise ValueError("insufficient utility support")
    # FP design is the exact signed feature code divided by ten.
    w,bias,residual,_=_ridge(np.asarray(xs,float)/10,np.asarray(ys),np.asarray(nodes),n,int(active.sum())); integer=_export(w,bias)
    histogram:dict[int,Fraction]={}
    for source in np.flatnonzero(active):
        row=[_affine(_poly(int(sender[t,source]),int(sender[t-1,source])),integer)[0] for t in range(2,h-1) if valid[t,source]]
        if not row: raise ValueError("empty threshold source")
        mass=Fraction(1,int(active.sum())*len(row))
        for score in row: histogram[int(score)]=histogram.get(int(score),Fraction())+mass
    def quantile(target:Fraction)->int:
        cumulative=Fraction()
        for score in sorted(histogram):
            cumulative+=histogram[score]
            if cumulative>=target: return score
        raise ValueError("threshold CDF did not reach one")
    cuts={"main":quantile(Fraction(11,16)),"tail":quantile(Fraction(5,8))}
    if selected_static is None:selected_static=_select_static(v,o,r,parent,common)
    return {"weights":w.tolist(),"bias":bias,"integer":integer,"normal_equation_max_abs_residual":residual,"cutoffs":cuts,"train_static":selected_static,"fit_counts":fit.astype(int).tolist(),"threshold_counts":thresholds.astype(int).tolist(),"common_mask":common}

def reference_block(values:object,observed:object,route:object,parent:Mapping[str,object],utility:Mapping[str,object])->dict[str,np.ndarray]:
    """Causal quota/receipt replay; direct and compiled have independently written transitions."""
    v,o,r=_inputs(values,observed,route); curve,b,mu,c,alpha=_parent(parent); h,n=v.shape; a=len(ARMS); milli,ownq,ownfp,ready=_own(v,o,curve); sender,packet_valid,valid=_sender(milli,o,curve); degree=np.bincount(r,minlength=n)
    if not isinstance(utility.get("integer"),Mapping) or not isinstance(utility.get("cutoffs"),Mapping) or not isinstance(utility.get("train_static"),Mapping): raise ValueError("invalid utility")
    cuts=utility["cutoffs"]; static=utility["train_static"]; main=tuple(int(x) for x in static["main_slots"]); tailslots=tuple(int(x) for x in static["tail_slots"])
    actions=np.zeros((h,n,a),bool); use=np.zeros_like(actions); listens=np.zeros_like(actions); utility_used=np.zeros_like(actions); pred=np.full((h,n,a),np.nan); shadow=pred.copy(); score_integer=np.zeros((h,n,a),np.int64); score_fp=np.full((h,n,a),np.nan); utility_input=np.zeros((h,n,5),np.int8); state=np.zeros((h,n,a,44),np.uint8); tx=np.zeros((n,a),np.int8); rx=np.zeros((n,a),np.int8)
    for t in range(h):
        tail=h-(t-t%16)<16; slots,quota=(8,3) if tail else (16,5)
        if t%16==0:
            tx[:,:2]=0
            tx[degree>0,:2]=quota
            rx[:,:2]=quota
        for source in range(n):
            for ai in range(a):
                if degree[source]==0 or ai in (LOCAL_MATCHED,LOCAL_ECONOMICAL): continue
                if ai==DENSE: actions[t,source,ai]=True
                elif 2<=ai<18: actions[t,source,ai]=_static(t,h,tuple(((16*k)//5+ai-2)%16 for k in range(5)),tuple(((8*k)//3+ai-2)%8 for k in range(3)))
                elif ai==TRAIN_SELECTED_STATIC: actions[t,source,ai]=_static(t,h,main,tailslots)
                else:
                    remain=int(tx[source,ai]); forced=remain==slots-(t%16)
                    # A forced frame is still published when private sensing is invalid.
                    if remain>0 and forced: actions[t,source,ai]=True
                    elif remain>0 and valid[t,source]:
                        codes=_poly(int(sender[t,source]),int(sender[t-1,source])); utility_input[t,source]=codes; utility_used[t,source,ai]=True
                        score,_=_affine(codes,utility["integer"])
                        score_integer[t,source,ai]=score
                        score_fp[t,source,ai]=float((codes.astype(float)/10)@np.asarray(utility["weights"],float)+float(utility["bias"]))
                        if score>=int(cuts["tail" if tail else "main"]): actions[t,source,ai]=True
                    if actions[t,source,ai]: tx[source,ai]-=1
        for j in range(n):
            source=int(r[j]); own=_own40(v,o,t,j)
            for ai in range(a):
                if ai in (DIRECT_TASK_LOSS,COMPILED_DIRECT):
                    listens[t,j,ai]=rx[j,ai]>0
                    if listens[t,j,ai] and actions[t,source,ai]: rx[j,ai]-=1
                elif ai in (LOCAL_MATCHED,LOCAL_ECONOMICAL): listens[t,j,ai]=False
                else: listens[t,j,ai]=actions[t,source,ai]
                use[t,j,ai]=listens[t,j,ai] and actions[t,source,ai] and packet_valid[t,source]
                if ready[t,j]:
                    local,current=_decode(milli,ownq,t,j,int(sender[t,source]),curve,b,mu,c); pred[t,j,ai]=current if use[t,j,ai] else local
                    base=v[t,j]+float(np.asarray(curve["float"])[t%24])+float(ownfp[t,j]@np.asarray(b["weights"],float))+float(b["bias"]); shadow[t,j,ai]=base
                    if use[t,j,ai]: shadow[t,j,ai]=base+alpha*(float(sender[t,source])/10-(float(ownfp[t,j]@np.asarray(mu["weights"],float))+float(mu["bias"])))
                state[t,j,ai,:40]=np.frombuffer(own,np.uint8)
                if ai in (DIRECT_TASK_LOSS,COMPILED_DIRECT):
                    # Source fields are absent for a zero-outdegree publisher;
                    # receiver quota is nevertheless physical state for every node.
                    state[t,j,ai,40:44]=(int(sender[t,j])&255 if degree[j]>0 else 0,int(packet_valid[t,j]) if degree[j]>0 else 0,int(tx[j,ai]) if degree[j]>0 else 0,int(rx[j,ai]))
    # Numerical qualification audits every legal source digitizer input,
    # independently of whether the quota policy requests an inference.
    audit_codes=np.zeros((h,n,5),np.int8);audit_integer=np.zeros((h,n),np.int64);audit_fp=np.zeros((h,n))
    for t,j in zip(*np.nonzero(valid)):
        codes=_poly(int(sender[t,j]),int(sender[t-1,j]));audit_codes[t,j]=codes
        audit_integer[t,j]=_affine(codes,utility['integer'])[0]
        audit_fp[t,j]=float((codes.astype(float)/10)@np.asarray(utility['weights'])+utility['bias'])
    return {"actions":actions,"publication_mask":actions.copy(),"predictions":pred,"shadow":shadow,"FPshadow":shadow,"used_score_integer":score_integer,"utility_used":utility_used,"utility_input_codes":audit_codes,"score_integer":audit_integer,"scoreFP":audit_fp,"usemask":use,"listens":listens,"state":state,"ready":ready,"owncodes":ownq,"sender_codes":sender,"sender_packet_valid":packet_valid,"sender_valid":valid,"tx_remaining":tx,"rx_remaining":rx}

__all__=["ARMS","reference_labels","reference_fit","reference_block"]
