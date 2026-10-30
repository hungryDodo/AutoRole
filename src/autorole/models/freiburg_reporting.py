"""Causal, paid, fixed-budget reporting over a shared two-head INT8 bank.

Counters are typed logical path operations, not host instructions or measured
energy. Every main arm stores the same local information capacity. Publications
and directed edge deliveries are different counters. Snapshots are audit bytes.
"""
from __future__ import annotations

from fractions import Fraction
import struct
import numpy as np
from autorole.models.int8_affine import forward_affine, round_div_even

ARMS=("STATIC0","STATIC1","STATIC2","STATIC3","DIRECT_CURRENT","DIRECT_HISTORY",
      "EPOCH_PRIORITY","COMPILED_EPOCH","PAID_ZERO","ALL_REPORT","LOCAL_MATCHED","LOCAL_ECONOMICAL")
COSTS=("sensing_attempts","canonical_rounds","ownhistorywrites","qhistwrites",
       "encoder_subtractions","encoder_round_divisions","encoder_clip_comparisons",
       "score_reads","absolute_adds","comparisons","priority_evaluations","priority_writes",
       "priority_changes","token_writes","schedule_checks","listen_slots","publications",
       "edge_deliveries","payload_bytes_published","payload_bytes_delivered","packet_encodes",
       "cache_writes","validity_checks","feature_reads","integer_MACs","rescale_products",
       "rescale_round_divisions","output_additions","mode_switches","prediction_writes",
       "snapshot_audit_bytes","clock_reads","feature_writes","schedule_writes","mode_writes")
CI={name:i for i,name in enumerate(COSTS)}


def _encode(x):
    raw=round_div_even(int(x),100)
    return min(127,max(-127,raw)), abs(raw)>127


def _inputs(values,observed,curve):
    v=np.asarray(values,dtype=np.float64);o=np.asarray(observed,dtype=bool)
    cq=np.asarray(curve["codes"]);cf=np.asarray(curve["float"],dtype=np.float64)
    if v.ndim!=2 or v.shape!=o.shape or not np.isfinite(v[o]).all():
        raise ValueError("finite observed hourly node values required")
    if cq.shape!=(24,) or cq.dtype.kind not in "iu" or np.any(np.abs(cq)>127) or cf.shape!=(24,) or not np.isfinite(cf).all():
        raise ValueError("invalid clock curve")
    raw=np.rint(np.where(o,v,0)*1000)
    if np.any(np.abs(raw)>np.iinfo(np.int32).max):
        raise ValueError("canonical input outside int32")
    return v,o,raw.astype(np.int64),cq.astype(np.int64),cf


def _quantile(histograms):
    totals=[sum(h.values()) for h in histograms]
    if any(n<128 for n in totals):
        raise ValueError("threshold support below 128")
    lo=min(k for h in histograms for k in h);hi=max(k for h in histograms for k in h)
    while lo<hi:
        mid=(lo+hi)//2
        cdf=sum((Fraction(sum(n for k,n in h.items() if k<=mid),total)
                 for h,total in zip(histograms,totals)),Fraction())
        if cdf>=Fraction(3*len(totals),4):hi=mid
        else:lo=mid+1
    return lo


def calibrate(values,observed,curve):
    """Exactly two equal-node-weighted scalar quantiles; no affine fitting."""
    v,o,m,cq,_=_inputs(values,observed,curve);H,N=v.shape
    q=np.zeros((H,N),dtype=np.int8);valid=np.zeros((H,N),dtype=bool)
    current=[{} for _ in range(N)];history=[{} for _ in range(N)]
    for t in range(1,H):
        valid[t]=o[t]&o[t-1]
        for n in np.flatnonzero(valid[t]):
            q[t,n]=_encode(m[t,n]-m[t-1,n]-10*cq[(t-1)%24])[0]
            score=abs(int(q[t,n]));current[n][score]=current[n].get(score,0)+1
        if t>=4:
            for n in np.flatnonzero(valid[t-3:t+1].all(axis=0)):
                score=sum(abs(int(x)) for x in q[t-3:t+1,n])
                history[n][score]=history[n].get(score,0)+1
    return dict(current=_quantile(current),history=_quantile(history),
                counts_current=[sum(h.values()) for h in current],
                counts_history=[sum(h.values()) for h in history],
                support=dict(minimum=128,nodes=N))


def replay_reporting(values,observed,route,curve,models,thresholds):
    """All actors see only their prefix, current local code and received frame.

    Code history has four ring slots. Own temperature has six ring slots.
    EPOCH and COMPILED use different decision expressions but identical state.
    """
    v,o,m,cq,cf=_inputs(values,observed,curve);H,N=v.shape;A=len(ARMS)
    route=np.asarray(route,dtype=np.int64)
    if (H%4 or route.shape!=(N,) or np.any(route<0) or np.any(route>=N)
            or np.any(route==np.arange(N)) or not 0<=int(thresholds["current"])<=127
            or not 0<=int(thresholds["history"])<=508):
        raise ValueError("complete four-hour epochs, fixed nonself route and thresholds required")
    actions=np.zeros((H,N,A),bool);packets=np.zeros((H,N,A,8),np.uint8)
    received=packets.copy();presence=np.zeros((H,N,A),bool)
    state=np.zeros((H,N,A,70),np.uint8);codes=np.zeros((H,N,A,5),np.int8)
    head=np.full((H,N,A),-1,np.int8);pred=np.full((H,N,A),np.nan);shadow=pred.copy()
    residual=np.zeros((H,N,A),np.int64);accum=residual.copy()
    costs=np.zeros((H,N,A,len(COSTS)),np.int64)
    sender_codes=np.zeros((H,N),np.int8);sender_valid=np.zeros((H,N),bool)
    sender_clips=np.zeros((H,N),bool);feature_clips=np.zeros((H,N,A),np.int64)
    ready=np.zeros((H,N),bool)
    own=np.zeros((6,N),np.int64);own_valid=np.zeros((6,N),bool)
    own_fp=np.zeros((6,N));qring=np.zeros((4,N),np.int8);qvalid=np.zeros((4,N),bool)
    last=np.zeros(N,np.int64);last_fp=np.zeros(N);has=np.zeros(N,bool)
    priority=np.zeros((N,A),np.uint8);token=np.zeros((N,A),np.uint8)
    planned=np.full((N,A),255,np.uint8);mode=np.full((N,A),255,np.uint8)
    for ai,name in enumerate(ARMS):
        if name.startswith('STATIC'):planned[:,ai]=int(name[-1])
    cache=np.zeros((N,A,2,8),np.uint8);cache_present=np.zeros((N,A,2),np.uint8)
    for t in range(H):
        slot=t%4;pointer=t%6;previous=(t-1)%6
        previous_value=own[previous].copy();previous_valid=own_valid[previous].copy()
        own[pointer]=m[t];own_valid[pointer]=o[t];own_fp[pointer]=np.where(o[t],v[t],0)
        last[o[t]]=m[t,o[t]];last_fp[o[t]]=v[t,o[t]];has|=o[t]
        sender_valid[t]=o[t]&previous_valid&(t>0)
        for n in np.flatnonzero(sender_valid[t]):
            sender_codes[t,n],sender_clips[t,n]=_encode(m[t,n]-previous_value[n]-10*cq[(t-1)%24])
        qring[slot]=sender_codes[t];qvalid[slot]=sender_valid[t]
        ready[t]=own_valid.all(axis=0)&(t>=5)
        for ai,name in enumerate(ARMS):
            c=costs[t,:,ai]
            def add(key,amount):c[:,CI[key]]+=amount
            economical=name=="LOCAL_ECONOMICAL"
            local=name in ("LOCAL_MATCHED","LOCAL_ECONOMICAL")
            epoch=name in ("EPOCH_PRIORITY","COMPILED_EPOCH","PAID_ZERO")
            direct=name in ("DIRECT_CURRENT","DIRECT_HISTORY")
            add("sensing_attempts",1);add("clock_reads",1)
            add("canonical_rounds",o[t].astype(int))
            # Two ring writes + pointer/tick, two last-anchor writes if observed.
            add("ownhistorywrites",4+2*o[t].astype(int))
            add("validity_checks",6)
            if not economical:
                add("qhistwrites",2)
                add("encoder_subtractions",2*sender_valid[t].astype(int))
                add("encoder_round_divisions",sender_valid[t].astype(int))
                add("encoder_clip_comparisons",2*sender_valid[t].astype(int))
            if not local:
                add("listen_slots",1);add("schedule_checks",1)
                if slot==0:
                    token[:,ai]=0;add("token_writes",1)
                    if direct:planned[:,ai]=255;add('schedule_writes',1)
            send=np.zeros(N,bool)
            if name.startswith("STATIC"):
                send[:]=slot==int(name[-1])
            elif name=="ALL_REPORT":
                send[:]=True
            elif direct or (epoch and slot==0):
                evaluate=(token[:,ai]==0) if direct else np.ones(N,bool)
                count=1 if name=="DIRECT_CURRENT" else 4
                eligible=sender_valid[t] if count==1 else qvalid.all(axis=0)
                score=np.zeros(N,np.int64)
                ids=np.flatnonzero(evaluate&eligible)
                for n in ids:
                    score[n]=abs(int(sender_codes[t,n])) if count==1 else sum(abs(int(x)) for x in qring[:,n])
                add("priority_evaluations",evaluate.astype(int))
                add("validity_checks",evaluate.astype(int)*count)
                add("score_reads",(evaluate&eligible).astype(int)*count)
                add("absolute_adds",(evaluate&eligible).astype(int)*(2*count-1))
                add("comparisons",(evaluate&eligible).astype(int))
                decision=eligible&(score>=int(thresholds["current" if count==1 else "history"]))
                if direct:
                    send=evaluate&(decision|(slot==3))
                else:
                    before=priority[:,ai].copy()
                    priority[:,ai]=decision.astype(np.uint8)
                    planned[:,ai]=np.where(decision,0,3)
                    add("priority_writes",1);add("schedule_writes",1);add("priority_changes",(before!=priority[:,ai]).astype(int))
            if epoch:
                if name=="COMPILED_EPOCH":
                    send=(planned[:,ai]==slot)
                else:
                    send=((slot==0)&(priority[:,ai]!=0))|((slot==3)&(priority[:,ai]==0))
            actions[t,:,ai]=send
            if not local:
                token[send,ai]=1;add("token_writes",send.astype(int))
                if direct:planned[send,ai]=slot;add('schedule_writes',send.astype(int))
                for n in np.flatnonzero(send):
                    packets[t,n,ai]=np.frombuffer(struct.pack("<HIbB",n,t,int(sender_codes[t,n]),int(sender_valid[t,n])),np.uint8)
                presence[t,:,ai]=send[route]
                received[t,:,ai]=packets[t,route,ai]
                cache[:,ai,1]=cache[:,ai,0];cache_present[:,ai,1]=cache_present[:,ai,0]
                cache[:,ai,0]=received[t,:,ai];cache_present[:,ai,0]=presence[t,:,ai]
                add("cache_writes",4);add("validity_checks",presence[t,:,ai].astype(int))
            add("publications",send.astype(int));add("edge_deliveries",presence[t,:,ai].astype(int))
            add("payload_bytes_published",8*send.astype(int));add("payload_bytes_delivered",8*presence[t,:,ai].astype(int))
            add("packet_encodes",send.astype(int))
            new_mode=np.where(has,0,255).astype(np.uint8)
            head[t,:,ai]=np.where(has,0,-1)
            pred[t,has,ai]=last[has]/1000;shadow[t,has,ai]=last_fp[has]
            ids=np.flatnonzero(ready[t])
            for n in ids:
                use=bool(not local and presence[t,n,ai] and received[t,n,ai,7])
                which="CURRENT_PEER" if use else "OWN5";new_mode[n]=2 if use else 1
                own_count=4 if use else 5
                own_codes=[];own_features=[];clips=0
                for j in range(t-own_count+1,t+1):
                    p=j%6;prev=(j-1)%6
                    code,clip=_encode(own[p,n]-own[prev,n]-10*cq[(j-1)%24])
                    own_codes.append(code);clips+=int(clip)
                    own_features.append(own_fp[p,n]-own_fp[prev,n]-cf[(j-1)%24])
                if use:
                    peer=0 if name=="PAID_ZERO" else int(np.frombuffer(received[t,n,ai,6:7].tobytes(),dtype=np.int8)[0])
                    own_codes.append(peer);own_features.append(peer*.1)
                q=np.asarray(own_codes,dtype=np.int8);codes[t,n,ai]=q
                feature_clips[t,n,ai]=clips;head[t,n,ai]=new_mode[n]
                model=models[which]
                residual[t,n,ai]=forward_affine(q[None],model["integer"])[0]
                accum[t,n,ai]=int(q.astype(np.int64)@np.asarray(model["integer"]["weights"],dtype=np.int64)+model["integer"]["bias"])
                pred[t,n,ai]=(m[t,n]+10*cq[t%24]+residual[t,n,ai])/1000
                shadow[t,n,ai]=v[t,n]+cf[t%24]+float(np.asarray(own_features)@np.asarray(model["weights"]))+model["bias"]
                for key,value in (("encoder_subtractions",2*own_count),("encoder_round_divisions",own_count),
                                  ("encoder_clip_comparisons",2*own_count),("feature_reads",5),
                                  ("feature_writes",5),("integer_MACs",5),("rescale_products",1),
                                  ("rescale_round_divisions",1),("output_additions",2)):
                    c[n,CI[key]]+=value
            add("mode_switches",(mode[:,ai]!=new_mode).astype(int));mode[:,ai]=new_mode
            add('mode_writes',0 if economical else 1)
            add("prediction_writes",1);add("snapshot_audit_bytes",40 if economical else 70)
            for n in range(N):
                own_bytes=b"".join(struct.pack("<iB",int(own[j,n]),int(own_valid[j,n])) for j in range(6))
                own_bytes+=struct.pack("<iBBI",int(last[n]),int(has[n]),pointer,t)
                assert len(own_bytes)==40
                state[t,n,ai,:40]=np.frombuffer(own_bytes,np.uint8)
                if not economical:
                    tail=qring[:,n].tobytes()+qvalid[:,n].astype(np.uint8).tobytes()
                    tail+=cache[n,ai].tobytes()+cache_present[n,ai].tobytes()
                    tail+=bytes((priority[n,ai],token[n,ai],planned[n,ai],mode[n,ai]))
                    assert len(tail)==30
                    state[t,n,ai,40:]=np.frombuffer(tail,np.uint8)
    return dict(actions=actions,packets=packets,received=received,presence=presence,state=state,
                codes=codes,head=head,predictions=pred,shadow=shadow,
                residual_predictions=residual,accumulators=accum,ready=ready,
                sender_codes=sender_codes,sender_valid=sender_valid,costs=costs,
                sender_clips=sender_clips,feature_clips=feature_clips)
