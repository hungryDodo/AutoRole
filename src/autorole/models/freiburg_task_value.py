"""Frozen direct task-loss scheduler over the paid-context decoder bank.

Utility FP targets are squared Celsius; the generic affine ABI returns
thousandths of squared Celsius for this head. Parent decoder outputs remain
milli-Celsius. Full-input qualification audits are separate from lazy calls.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations
import struct
import numpy as np

from autorole.models.int8_affine import export_affine, forward_affine, round_div_even

ARMS=("DIRECT_TASK_LOSS","COMPILED_DIRECT")+tuple(f"STATIC{i}" for i in range(16))+(
    "TRAIN_SELECTED_STATIC","DENSE","LOCAL_MATCHED","LOCAL_ECONOMICAL")


def feature_codes(prepared):
    q=np.asarray(prepared["current_code"],np.int64); valid=np.asarray(prepared["current_valid"],bool)
    h,n=q.shape; x=np.zeros((h,n,5),np.int8); source=np.zeros((h,n),bool)
    for t in range(1,h):
        source[t]=valid[t]&valid[t-1]
        for i in np.flatnonzero(source[t]):
            a,b=int(q[t,i]),int(q[t-1,i])
            row=(a,b,round_div_even(a*a,127),round_div_even(a*b,127),round_div_even(b*b,127))
            x[t,i]=np.asarray([min(127,max(-127,z)) for z in row],np.int8)
    return x,source


def _head(codes, model):
    return forward_affine(np.asarray(codes,np.int8).reshape(-1,5),model["integer"]).reshape(np.asarray(codes).shape[:-1])


def decoder(prepared,parent):
    """Parent decoder predictions using actual current peer reports only."""
    h,n=np.asarray(prepared["ready"]).shape; q=np.asarray(prepared["own5"],np.int8)
    r=np.asarray(prepared["route"],np.int64); ready=np.asarray(prepared["ready"],bool)
    peerok=np.asarray(prepared["current_valid"],bool)[:,r]; peer=np.asarray(prepared["current_code"],np.int8)[:,r]
    b=_head(q,parent["b"]); mu=_head(q,parent["mu"])
    mucode=np.asarray([min(127,max(-127,round_div_even(int(z),100))) for z in mu.flat],np.int8).reshape(h,n)
    corr=np.zeros((h,n),np.int64); actual=ready&peerok
    correction_codes=np.stack((peer,mucode,np.zeros_like(peer),np.zeros_like(peer),np.zeros_like(peer)),2)
    corr[actual]=forward_affine(correction_codes[actual],parent['correction'])
    hour=(np.arange(h)[:,None]+int(prepared["start_hour"]))%24
    cq=np.asarray(parent["curve"]["codes"],np.int64)[hour]; cf=np.asarray(parent["curve"]["float"],float)[hour]
    base=(np.asarray(prepared["anchor"],np.int64)+10*cq+b)/1000
    dense=(np.asarray(prepared["anchor"],np.int64)+10*cq+b+corr)/1000
    bfp=np.asarray(prepared["FPown"],float)@np.asarray(parent["b"]["weights"])+float(parent["b"]["bias"])
    mfp=np.asarray(prepared["FPown"],float)@np.asarray(parent["mu"]["weights"])+float(parent["mu"]["bias"])
    basefp=np.asarray(prepared["anchor_fp"],float)+cf+bfp
    densefp=basefp+np.where(actual,float(parent["alpha"])*(peer*.1-mfp),0.)
    for a in(base,dense,basefp,densefp):a[~ready]=np.nan
    base=np.where(ready,base,np.nan); dense=np.where(ready,dense,np.nan)
    basefp=np.where(ready,basefp,np.nan); densefp=np.where(ready,densefp,np.nan)
    return dict(base=base,dense=dense,baseFP=basefp,denseFP=densefp,actual=actual,
                b_output=b,mu_output=mu,mu_code=mucode,correction_output=corr,
                b_codes=q,mu_codes=q,correction_codes=correction_codes)


def _ridge(x,y,node,n):
    counts=np.bincount(node,minlength=n); active=int(np.count_nonzero(counts)); w=1/(active*counts[node]); d=np.c_[x,np.ones(len(x))]
    lhs=d.T@(d*w[:,None])+np.diag([.001]*5+[0]); z=np.linalg.solve(lhs,d.T@(w*y)); return z[:5],float(z[5]),counts


def _quantile(scores,source,num,den,n):
    values=[]
    for s in range(n):
        z=sorted(int(scores[t,s]) for t in range(2,len(scores)-1) if source[t,s])
        if z: values.extend((v,Fraction(1,len(z))) for v in z)
    if not values: raise ValueError("no source-valid threshold rows")
    hist={};
    for v,w in values: hist[v]=hist.get(v,Fraction())+w/Fraction(n)
    total=sum(hist.values()); run=Fraction()
    for key in sorted(hist):
        run+=hist[key]
        if run/total >= Fraction(num,den): return int(key)
    return int(max(hist))


def _select_static(p, d):
    """Frozen train-only 4368x56 schedule search, scored equal-node RMSE."""
    from autorole.models.freiburg_paid_context import training_mask
    h,n=np.asarray(p["ready"]).shape; r=np.asarray(p["route"],np.int64)
    values=np.asarray(p["values"],float); mask=training_mask(p)
    counts=mask.sum(0)
    if np.any(counts==0): raise ValueError("static selection requires target support")
    mains=list(combinations(range(16),5)); tails=list(combinations(range(8),3))
    target=np.full_like(values,np.nan); target[:-1]=values[1:]
    base=np.array([np.sum(((d["base"][:,i]-target[:,i])**2)[mask[:,i]]) for i in range(n)])
    gain=np.where(mask,(d["dense"]-target)**2-(d["base"]-target)**2,0.)
    fg=np.zeros((16,n)); tg=np.zeros((8,n)); split=h-8 if h%16==8 else h
    for t in range(h):
        for node in range(n):
            if mask[t,node] and d["actual"][t,node]:
                (fg if t<split else tg)[t%(16 if t<split else 8),node]+=gain[t,node]
    metrics=[]
    main_sums=fg[np.asarray(mains)].sum(axis=1);tail_sums=tg[np.asarray(tails)].sum(axis=1)
    for start in range(0,len(mains),128):
        sse=base+main_sums[start:start+128,None,:]+tail_sums[None,:,:]
        metrics.append(np.sqrt(np.maximum(0.,sse)/counts).mean(axis=2).reshape(-1))
    metric=np.concatenate(metrics);minimum=float(metric.min());index=int(np.flatnonzero(metric<=minimum+1e-12)[0]);mi,ti=divmod(index,len(tails));chosen=(mains[mi],tails[ti])
    return dict(main_slots=list(chosen[0]),tail_slots=list(chosen[1]),rmse=float(metric[index]),global_minimum_rmse=minimum,
                pairs=len(mains)*len(tails),counts=counts.tolist())


def training_labels(prepared, decoded):
    """Causal train labels and fit support, without fitting any parameter."""
    from autorole.models.freiburg_paid_context import training_mask
    p=prepared; v=np.asarray(p["values"],float); r=np.asarray(p["route"],np.int64)
    common=training_mask(p); h,n=v.shape; x,source=feature_codes(p)
    labels=np.zeros((h,n)); fit=np.zeros((h,n),bool);common_counts=common.sum(axis=0)
    for t in range(2,h-1):
        for s in range(n):
            rec=np.flatnonzero((r==s)&common[t])
            if len(rec):
                target=v[t+1,rec]
                gain=(decoded['base'][t,rec]-target)**2-(decoded['dense'][t,rec]-target)**2
                labels[t,s]=np.sum(gain*h/common_counts[rec])
                fit[t,s]=source[t,s]
    return labels,fit,common_counts


def fit_utility(values,observed,route,parent):
    """Train one equal-source weighted utility affine head and two cutoffs."""
    from autorole.models.freiburg_paid_context import prepare, training_mask
    p=prepare(values,observed,route,parent["curve"]); x,source=feature_codes(p); d=decoder(p,parent)
    v=np.asarray(values,float); r=np.asarray(route,np.int64); h,n=v.shape
    labels,usable,common_counts=training_labels(p,d);counts=usable.sum(axis=0);out=np.bincount(r,minlength=n)>0;source &= out
    if np.any(counts[(np.bincount(r,minlength=n)>0)]<128): raise ValueError("active source utility support below 128")
    t,s=np.nonzero(usable); w,b,fitcounts=_ridge(x[t,s].astype(float)/10,labels[t,s],s,n)
    model=dict(weights=w.tolist(),bias=b,integer=export_affine(w,b))
    score=_head(x,model); full=_quantile(score,source,11,16,n); tail=_quantile(score,source,5,8,n)
    selected=_select_static(p,d)
    threshold_counts=[int(np.sum(source[2:-1,i])) for i in range(n)]
    return dict(weights=model["weights"],bias=model["bias"],integer=model["integer"],cutoffs=dict(main=full,tail=tail),
                train_static=selected,fit_counts=counts.tolist(),threshold_counts=threshold_counts,
                diagnostics=dict(labels=labels,usable=usable,common_counts=common_counts,feature_codes=x,sourcevalid=source,score=score))


def _decode_actions(p,parent,actions):
    """Execute only requested ABI rows; batching does not expose absent reports."""
    h,n,a=actions.shape;ready=p['ready'];rows,cols=np.nonzero(ready)
    pred=np.full((h,n,a),np.nan);shadow=pred.copy();calls=np.zeros((h,n,a,3),np.uint8)
    correction_codes=np.zeros((h,n,a,5),np.int8);r=p['route'];curve=parent['curve']
    for ai,name in enumerate(ARMS):
        q=p['own5'][ready];baseq=_head(q,parent['b']);calls[:,:,ai,0]=ready
        base=p['anchor'][ready]+10*np.asarray(curve['codes'])[(rows+p['start_hour'])%24]+baseq
        fp=p['anchor_fp'][ready]+np.asarray(curve['float'])[(rows+p['start_hour'])%24]+p['FPown'][ready]@np.asarray(parent['b']['weights'])+parent['b']['bias']
        use=(actions[:,r,ai]&p['current_valid'][:,r]&ready) if not name.startswith('LOCAL') else np.zeros_like(ready)
        selected=use[ready];correction=np.zeros(len(q),np.int64)
        if np.any(selected):
            mu=_head(q[selected],parent['mu']);mucode=np.array([min(127,max(-127,round_div_even(int(v),100)))for v in mu],np.int8)
            peer=p['current_code'][:,r][use];inputs=np.zeros((len(peer),5),np.int8);inputs[:,0]=peer;inputs[:,1]=mucode
            correction[selected]=forward_affine(inputs,parent['correction']);correction_codes[:,:,ai][use]=inputs
            mufp=p['FPown'][use]@np.asarray(parent['mu']['weights'])+parent['mu']['bias'];fp[selected]+=parent['alpha']*(peer.astype(float)*.1-mufp)
        pred[:,:,ai][ready]=(base+correction)/1000;shadow[:,:,ai][ready]=fp;calls[:,:,ai,1]=use;calls[:,:,ai,2]=use
    return pred,shadow,calls,correction_codes

def simulate(prepared,route,parent,utility):
    """Causal quota scheduler; utility inputs are private source codes only."""
    r=np.asarray(route,np.int64); h,n=np.asarray(prepared["ready"]).shape; a=len(ARMS)
    x,source=feature_codes(prepared)
    actions=np.zeros((h,n,a),bool); listens=np.zeros_like(actions); used=np.zeros_like(actions)
    pred=np.full((h,n,a),np.nan); shadow=pred.copy(); tx=np.zeros((h,n,a),np.uint8); rx=tx.copy()
    state=np.zeros((h,n,a,44),np.uint8); observed=np.asarray(prepared["observed"],bool); values=np.asarray(prepared["values"],float)
    runtime_score=np.zeros((h,n,a),np.int64)
    degree=np.bincount(r,minlength=n); out=degree>0; remain=np.zeros((n,a),np.int64); receive=np.zeros((n,a),np.int64)
    main={0,1}; selected=utility["train_static"]
    for t in range(h):
        tail=(h-t<=8 and h%16==8); period,budget=(8,3) if tail else (16,5)
        if t%period==0:
            remain[:,list(main)]=budget*out[:,None];receive[:,list(main)]=budget
        for ai,name in enumerate(ARMS):
            local=name.startswith("LOCAL")
            for s in range(n):
                forced=remain[s,ai]>0 and (period-(t%period)==remain[s,ai]) if ai in main else False
                send=False
                if name in ("DIRECT_TASK_LOSS","COMPILED_DIRECT"):
                    cutoff=int(utility["cutoffs"]["tail" if tail else "main"]); use=bool(out[s] and source[t,s] and remain[s,ai]>0 and not forced)
                    used[t,s,ai]=use
                    value=int(_head(x[t,s][None],utility)[0]) if use else 0;runtime_score[t,s,ai]=value
                    if name=='DIRECT_TASK_LOSS':send=bool(out[s] and remain[s,ai]>0 and (forced or (use and value>=cutoff)))
                    else:send=bool(out[s] and remain[s,ai]>0 and not (period-(t%period)>remain[s,ai] and (not use or value<cutoff)))
                elif name.startswith("STATIC"):
                    rot=int(name[6:]); slots={(rot+(j*period)//budget)%period for j in range(budget)}; send=bool(out[s] and (t%period in slots))
                elif name=="TRAIN_SELECTED_STATIC": send=bool(out[s] and (t%period in set(selected["tail_slots"] if tail else selected["main_slots"])))
                elif name=="DENSE": send=bool(out[s])
                actions[t,s,ai]=send
                if ai in main and send: remain[s,ai]-=1
                tx[t,s,ai]=max(0,remain[s,ai])
            for node in range(n):
                got=bool(actions[t,r[node],ai]);
                if ai in main: listens[t,node,ai]=receive[node,ai]>0; receive[node,ai]-=int(got)
                elif name=="DENSE": listens[t,node,ai]=True
                elif local: listens[t,node,ai]=False
                else: listens[t,node,ai]=got
                rx[t,node,ai]=max(0,receive[node,ai])
                own=b""
                for slot in range(6):
                    j=t-((t-slot)%6)
                    if j>=0 and observed[j,node]: own+=struct.pack("<iB",int(np.rint(values[j,node]*1000)),1)
                    else: own+=struct.pack("<iB",0,0)
                own+=struct.pack("<iBBI",int(np.rint(prepared["anchor"][t,node])),int(prepared["has"][t,node]),t%6,t)
                state[t,node,ai,:40]=np.frombuffer(own,np.uint8)
                if ai<2:
                    state[t,node,ai,40:]=np.frombuffer(struct.pack("<bBBB",int(prepared["current_code"][t,node]) if out[node] else 0,int(prepared["current_valid"][t,node]) if out[node] else 0,int(tx[t,node,ai]),int(rx[t,node,ai])),np.uint8)
    pred,shadow,head_rows,correction_codes=_decode_actions(prepared,parent,actions)
    # These whole-input rows are qualification audits, outside deployed calls.
    score=_head(x,utility)
    return dict(actions=actions,predictions=pred,shadow=shadow,ARMS=ARMS,listens=listens,source_valid=source,
                utility_used=used,utility_input_codes=x,score_integer=score,
                scoreFP=x.astype(float)/10@np.asarray(utility["weights"])+float(utility["bias"]),TXstate=tx,RXstate=rx,
                state=state,runtime_utility_score=runtime_score,decoder_head_rows=head_rows,correction_codes=correction_codes)


__all__=["ARMS","feature_codes","decoder","training_labels","fit_utility","simulate"]
