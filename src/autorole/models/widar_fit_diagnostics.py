"""Frozen feature-repeatability and rounding diagnostics; no model selection."""
from __future__ import annotations
import numpy as np
from autorole.models.int8_linear import accumulate,quantize_input

def require(ok,message):
    if not ok:raise ValueError(message)

def pair_statistics(centroids,units):
    centers=np.asarray(centroids,np.float64)
    require(centers.ndim==2 and centers.shape[0]==24 and centers.shape[1]>0 and np.isfinite(centers).all(),'24 finite centroids')
    keys=[(u['gesture'],u['repetition'],u['receiver']) for u in units]
    require(len(keys)==len(set(keys))==24 and set(keys)=={(g,d,r) for g in range(1,7) for d in (1,2) for r in (1,2)},'exact FIT centroid units')
    bykey=dict(zip(keys,centers));cross=[];receivers={}
    def distance(a,b):return float(np.mean((bykey[a]-bykey[b])**2))
    for r in (1,2):
        same=[];different=[];nearest=[]
        for g in range(1,7):
            choices=[]
            for h in range(1,7):
                value=distance((g,1,r),(h,2,r));choices.append((value,h))
                (same if g==h else different).append(value)
                cross.append(dict(receiver=r,gesture_rep1=g,gesture_rep2=h,same_class=g==h,distance=value))
            order=sorted(choices)
            nearest.append(dict(gesture=g,nearest_gesture=order[0][1],
                                matching_rank=next(i+1 for i,(_,h) in enumerate(order) if h==g)))
        s=float(np.mean(same));d=float(np.mean(different))
        receivers[str(r)]=dict(same_mean_distance=s,different_mean_distance=d,different_minus_same=d-s,
                               different_over_same=None if s==0 else d/s,nearest_correct=sum(x['nearest_gesture']==x['gesture'] for x in nearest),
                               nearest=nearest)
    crossrx=[dict(gesture=g,repetition=d,distance=distance((g,d,1),(g,d,2))) for g in range(1,7) for d in (1,2)]
    return dict(dimension=centers.shape[1],cross_repetition=cross,cross_receiver=crossrx,receivers=receivers,
                mean_matched_cross_receiver_distance=float(np.mean([x['distance'] for x in crossrx])))

def factorial_logits(phi,theta,quantized):
    phi=np.asarray(phi,np.float64);theta=np.asarray(theta,np.float64)
    require(phi.ndim==2 and len(phi)>0 and theta.shape==(phi.shape[1]+1,6) and np.isfinite(phi).all() and np.isfinite(theta).all(),'six-class finite inputs')
    q={**quantized,'dimension':phi.shape[1],'n_classes':6}
    sx=float(q['input_scale']);sw=float(q['weight_scale'])
    qx=quantize_input(phi,sx);integer=accumulate(q,qx)
    xq=qx.astype(np.float64)*sx;W=theta[:-1];bias=theta[-1]
    Wq=np.asarray(q['W'],np.float64)*sw;bq=np.asarray(q['bias'],np.float64)*sx*sw
    L00=phi@W+bias;L10=xq@W+bias;L01=phi@Wq+bq;L11=integer.astype(np.float64)*sx*sw
    interaction=L11-L10-L01+L00;expected=(xq-phi)@(Wq-W)
    total=L11-L00;input_error=L10-L00;weight_error=L01-L00
    require(np.max(np.abs(interaction-expected))<=1e-12,'rounding cross-term identity')
    require(np.max(np.abs(total-input_error-weight_error-interaction))<=1e-12,'total error identity')
    margin=np.sort(L00,axis=1)[:,-1]-np.sort(L00,axis=1)[:,-2]
    linf=np.abs(total).max(1);pred00=L00.argmax(1);pred11=L11.argmax(1)
    require(np.all(margin[pred11!=pred00]<=2*linf[pred11!=pred00]+1e-12),'argmax flip necessary margin bound')
    return dict(L00=L00,L10=L10,L01=L01,L11=L11,qx=qx,integer=integer,
                input_error=input_error,weight_error=weight_error,interaction=interaction,
                expected_interaction=expected,total_error=total,pred00=pred00,pred10=L10.argmax(1),
                pred01=L01.argmax(1),pred11=pred11,margin00=margin,error_linf=linf)

def error_summary(arrays):
    summary={}
    for key in ('input_error','weight_error','interaction','total_error'):
        x=arrays[key];summary[key]=dict(max_abs=float(np.abs(x).max()),RMS=float(np.sqrt(np.mean(x*x))))
    summary.update(rows=len(arrays['margin00']),input_only_flips=int(np.count_nonzero(arrays['pred10']!=arrays['pred00'])),
                   weights_only_flips=int(np.count_nonzero(arrays['pred01']!=arrays['pred00'])),
                   full_flips=int(np.count_nonzero(arrays['pred11']!=arrays['pred00'])),
                   float_margin_min=float(arrays['margin00'].min()),float_margin_mean=float(arrays['margin00'].mean()),
                   float_margin_max=float(arrays['margin00'].max()),flip_necessary_bound_PASS=True,
                   interaction_identity_max_abs=float(np.abs(arrays['interaction']-arrays['expected_interaction']).max()))
    return summary
