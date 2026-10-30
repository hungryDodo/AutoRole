"""Frozen L16 paid-context decoder used by the Freiburg pilot.

This is deliberately a small, explicit reference implementation: actor state is
made only from local history and delivered reverse hints.  Targets/availability
are never consulted by the actor.
"""
from __future__ import annotations

import struct
import numpy as np

from autorole.models.freiburg_forecast import clock_curve, quantize_residual
from autorole.models.int8_affine import export_affine, forward_affine, round_div_even
from autorole.models.freiburg_paid_costs import COSTS,count_costs

ARMS = ("ACTIVE_CONTEXT", "IGNORED_CONTEXT", "COMPILED_CONTEXT", "DENSE",
        "LOCAL_MATCHED", "LOCAL_ECONOMICAL") + tuple(f"STATIC{i}" for i in range(16))


def _inputs(values, observed, route, curve):
    v = np.asarray(values, dtype=np.float64); o = np.asarray(observed, dtype=bool)
    if v.ndim != 2 or v.shape != o.shape or not np.isfinite(v[o]).all():
        raise ValueError("finite hourly values and matching observation mask required")
    h, n = v.shape; r = np.asarray(route, dtype=np.int64)
    if r.shape != (n,) or np.any(r < 0) or np.any(r >= n) or np.any(r == np.arange(n)):
        raise ValueError("fixed nonself route required")
    cq = np.asarray(curve["codes"]); cf = np.asarray(curve["float"], dtype=np.float64)
    if cq.shape != (24,) or cf.shape != (24,) or cq.dtype.kind not in "iu" or np.any(abs(cq) > 127) or not np.isfinite(cf).all():
        raise ValueError("clock curve requires 24 finite float/int8 increments")
    m = np.rint(np.where(o, v, 0) * 1000)
    if np.any(abs(m) > np.iinfo(np.int32).max): raise ValueError("canonical input exceeds int32")
    return v, o, m.astype(np.int64), r, cq.astype(np.int64), cf


def prepare(values, observed, route, curve, start_hour=0):
    """Build causal own-five codes/FP features and current local anchors."""
    v, o, m, r, cq, cf = _inputs(values, observed, route, curve); h, n = v.shape
    q = np.zeros((h, n, 5), np.int8); fp = np.zeros((h, n, 5)); ready = np.zeros((h, n), bool)
    qvalid = np.zeros((h, n), bool); anchor = np.zeros((h, n), np.int64); anchor_fp = np.zeros((h, n)); has_trace=np.zeros((h,n),bool)
    own = np.zeros((6, n), np.int64); ownfp = np.zeros((6, n)); ok = np.zeros((6, n), bool)
    last = np.zeros(n, np.int64); lastfp = np.zeros(n); has = np.zeros(n, bool)
    current = np.zeros((h, n), np.int8); current_valid = np.zeros((h, n), bool)
    for t in range(h):
        p, prev = t % 6, (t - 1) % 6
        old, oldok = own[prev].copy(), ok[prev].copy()
        own[p] = m[t]; ownfp[p] = np.where(o[t], v[t], 0); ok[p] = o[t]
        last[o[t]] = m[t, o[t]]; lastfp[o[t]] = v[t, o[t]]; has |= o[t]
        anchor[t] = last; anchor_fp[t] = lastfp; has_trace[t]=has
        current_valid[t] = o[t] & oldok & (t > 0)
        current[t, current_valid[t]], _ = quantize_residual(m[t, current_valid[t]] - old[current_valid[t]] - 10*cq[(start_hour+t-1)%24])
        qvalid[t] = current_valid[t]
        ready[t] = ok.all(axis=0) & (t >= 5)
        for node in np.flatnonzero(ready[t]):
            js = np.arange(t-4, t+1); a = js % 6; b = (js-1) % 6
            residual = own[a, node] - own[b, node] - 10*cq[(start_hour+js-1)%24]
            q[t, node], _ = quantize_residual(residual)
            fp[t, node] = ownfp[a, node] - ownfp[b, node] - cf[(start_hour+js-1)%24]
    return dict(values=v, observed=o, route=r, curve=dict(float=cf.tolist(), codes=cq.tolist()),
                own5=q, FPown=fp, ready=ready, qvalid=qvalid, current_code=current,
                current_valid=current_valid, anchor=anchor, anchor_fp=anchor_fp, has=has_trace,
                start_hour=int(start_hour))


def _ridge(x, y, nodes):
    count = np.bincount(nodes, minlength=int(nodes.max()) + 1); w = 1.0 / (len(count) * count[nodes])
    d = np.column_stack((x, np.ones(len(x)))); lhs = d.T @ (d*w[:, None]); lhs += np.diag([.001]*5+[0])
    theta = np.linalg.solve(lhs, d.T @ (w*y)); return theta[:5], float(theta[5])


def training_mask(prepared):
    """Frozen equal-node common support; performs no fitted computation."""
    p = prepared; h, n = p["ready"].shape
    future = np.zeros((h, n), bool); future[:-1] = p["observed"][1:]
    current = p["current_valid"][:, p["route"]]
    lag = np.zeros_like(current); lag[1:] = current[:-1]
    return p["ready"] & future & current & lag


def _correction_head(alpha):
    # Difference has no clipping: two tied signed head weights carry a 9-bit range.
    return export_affine([float(alpha),-float(alpha),0.,0.,0.],0.)


def fit(values, observed, route, start_hour=0):
    """Fit exactly curve, b, mu and alpha on the common own-five mask."""
    curve = clock_curve(values, observed, start_hour)
    p = prepare(values, observed, route, curve, start_hour); v = p["values"]; h, n = v.shape
    common = training_mask(p)
    t, node = np.nonzero(common)
    counts = common.sum(0)
    if np.any(counts < 128): raise ValueError("insufficient common training support")
    y = v[t+1, node] - v[t, node] - np.asarray(curve["float"])[(t+start_hour)%24]
    bw, bb = _ridge(p["FPown"][t, node], y, node)
    peer = p["current_code"][t, p["route"][node]].astype(float) * .1
    mw, mb = _ridge(p["FPown"][t, node], peer, node)
    e = y - (p["FPown"][t, node] @ bw + bb); z = peer - (p["FPown"][t, node] @ mw + mb)
    w = 1.0/(n*counts[node]); den = float(np.sum(w*z*z)); alpha = 0.0 if den == 0 else float(np.sum(w*z*e)/den)
    b = dict(weights=bw.tolist(), bias=bb, integer=export_affine(bw, bb))
    mu = dict(weights=mw.tolist(), bias=mb, integer=export_affine(mw, mb))
    return dict(curve=curve, b=b, mu=mu, alpha=alpha, correction=_correction_head(alpha),
                counts=counts.tolist(), train_mask=common)


def _head(q, model):
    return int(forward_affine(np.asarray(q, dtype=np.int8)[None], model["integer"])[0])


def simulate(prepared, route, models):
    """Replay all paid/static/local arms, including state and typed work receipts."""
    p = prepared; v, o = p["values"], p["observed"]; h, n = v.shape; r = np.asarray(route, np.int64)
    if r.shape != (n,) or not np.array_equal(r, p["route"]): raise ValueError("route disagrees with prepared trace")
    a = len(ARMS); actions = np.zeros((h,n,a),bool); reverse = np.zeros((h,n,a,2),np.int8)
    revvalid = np.zeros((h,n,a),bool); pred = np.full((h,n,a),np.nan); shadow = pred.copy()
    correction_codes = np.zeros((h,n,a,5),np.int8)
    cache=np.zeros((h,n,a,6),np.uint8)
    shared_hints=np.zeros((h,n,2),np.int8); shared_cache=np.zeros((h,n,2),np.uint8)
    subscribers=[np.flatnonzero(r == i) for i in range(n)]; out=np.array([len(x)>0 for x in subscribers])
    maxdegree=max(map(len, subscribers)); state=np.zeros((h,n,a,44+6*maxdegree),np.uint8)
    # Indexed by subscriber/receiver: source ``r[subscriber]`` retains one
    # six-byte entry for each subscriber, never a collapsed last-writer hint.
    hint_code=np.zeros((n,a),np.int8); hint_valid=np.zeros((n,a),bool); hint_age=np.full((n,a),17,np.int64)
    previous=np.zeros((n,a),np.int8); previous_ok=np.zeros((n,a),bool); planned=np.zeros((n,a),bool)
    pending=np.zeros((n,a),bool);pending[:,:3]=True
    for t in range(h):
        q=p["own5"][t]; ready=p["ready"][t]; hour=(p["start_hour"]+t)%24
        bq=np.array([_head(q[i],models["b"]) if ready[i] else 0 for i in range(n)],np.int64)
        muq=np.array([_head(q[i],models["mu"]) if ready[i] else 0 for i in range(n)],np.int64)
        # mu milli-C -> peer code is nearest-even /100 then int8 clamped.
        mucode=np.array([min(127,max(-127,round_div_even(x,100))) for x in muq],np.int8)
        for ai,name in enumerate(ARMS):
            paid=name in ("ACTIVE_CONTEXT","IGNORED_CONTEXT","COMPILED_CONTEXT")
            local=name.startswith("LOCAL")
            static=name.startswith("STATIC")
            if paid and t%16 == 0:
                    # Two wire bytes; source retains code/valid/last_tick in six bytes.
                for receiver in range(n):
                    source=r[receiver]; hint_code[receiver,ai]=mucode[receiver]; hint_valid[receiver,ai]=bool(ready[receiver]); hint_age[receiver,ai]=0
                    reverse[t,receiver,ai]=[mucode[receiver],int(ready[receiver])]; revvalid[t,receiver,ai]=bool(ready[receiver])
                    if ai == 0: shared_hints[t,receiver]=[mucode[receiver],int(ready[receiver])]
            else: hint_age[:,ai]+=1
            usable=hint_valid[:,ai] & (hint_age[:,ai] < 16)
            score=np.zeros(n,np.int64)
            valid = p["current_valid"][t] & previous_ok[:,ai]
            for source, subs in enumerate(subscribers):
                if len(subs): valid[source] &= bool(usable[subs].all())
            if paid and t%4==1:
                for source, subs in enumerate(subscribers):
                    if len(subs):
                        context=(np.zeros(len(subs),np.int64) if name=="IGNORED_CONTEXT" else hint_code[subs,ai].astype(np.int64))
                        delta=int(p["current_code"][t,source])-context
                        old=int(previous[source,ai])-context
                        score[source]=int(np.sum(delta*delta-old*old))
                planned[out,ai] = valid[out] & (score[out] >= 0)
                send = out & planned[:,ai]
            elif paid:
                send=(out & ~planned[:,ai]) if t%4==3 else np.zeros(n,bool)
            elif static:
                # Five fixed reports per L16, with the frozen L8 tail schedule.
                rotation=int(name[6:])
                tail=(h-t <= 8 and (h % 16) == 8)
                period, count = (8, 3) if tail else (16, 5)
                slots={(rotation + (j*period)//count) % period for j in range(count)}
                send=out & ((t % period) in slots)
            elif name=="DENSE": send=out.copy()
            else: send=np.zeros(n,bool)
            if name=="COMPILED_CONTEXT" and t%4==1:
                # Deliberately separate expression and identical typed score costs.
                compiled_score=np.zeros(n,np.int64)
                for source, subs in enumerate(subscribers):
                    if len(subs):
                        compiled=int(p["current_code"][t,source])+(-hint_code[subs,ai].astype(np.int64))
                        prior=int(previous[source,ai])+(-hint_code[subs,ai].astype(np.int64))
                        compiled_score[source]=int(np.sum(compiled*compiled-prior*prior))
                planned[out,ai]=valid[out] & (compiled_score[out] >= 0); send=out & planned[:,ai]
            actions[t,:,ai]=send
            if paid:
                previous[out,ai]=p["current_code"][t,out];previous_ok[out,ai]=p["current_valid"][t,out]
            economical=name == "LOCAL_ECONOMICAL"
            delivered=send[r]
            if paid and t%4==1:pending[:,ai]=~delivered
            for node in np.flatnonzero(ready):
                use=bool(not local and delivered[node] and p["current_valid"][t,r[node]])
                peer=int(p["current_code"][t,r[node]]) if use else 0
                base=bq[node]; correction=0
                if use and not local:
                    # correction is signed difference of two tied head weights, no 9-bit clipping.
                    correction_codes[t,node,ai]=[peer,int(mucode[node]),0,0,0]
                    correction=int(forward_affine(correction_codes[t,node,ai][None],models['correction'])[0])
                pred[t,node,ai]=(p["anchor"][t,node]+10*np.asarray(p["curve"]["codes"])[hour]+base+correction)/1000
                fpbase=float(p["FPown"][t,node]@np.asarray(models["b"]["weights"])+models["b"]["bias"])
                fpcorr=(models["alpha"]*(peer*.1-(p["FPown"][t,node]@np.asarray(models["mu"]["weights"])+models["mu"]["bias"]))) if use and not local else 0.
                shadow[t,node,ai]=p["anchor_fp"][t,node]+np.asarray(p["curve"]["float"])[hour]+fpbase+fpcorr
            cache[t,:,ai,0]=hint_code[:,ai].view(np.uint8); cache[t,:,ai,1]=np.asarray(hint_valid[:,ai],np.uint8)
            ticks=np.maximum(0,t-hint_age[:,ai]).astype('<u4')
            cache[t,:,ai,2:6]=ticks.view(np.uint8).reshape(n,4)
            if ai == 0:
                shared_cache[t,:,0]=hint_code[:,ai].view(np.uint8); shared_cache[t,:,1]=np.asarray(hint_valid[:,ai],np.uint8)
            # Audit snapshot: own 40 B, previous-code/plan/mode 4 B, then
            # one 6 B (code, valid, last tick) cache for every subscriber.
            for node in range(n):
                own_bytes=b""
                for slot in range(6):
                    j=t-((t-slot)%6)
                    if j >= 0 and o[j,node]: own_bytes += struct.pack("<iB", int(np.rint(v[j,node]*1000)), 1)
                    else: own_bytes += struct.pack("<iB", 0, 0)
                own_bytes += struct.pack("<iBBI", int(p["anchor"][t,node]), int(p["has"][t,node]), t%6, t)
                assert len(own_bytes) == 40
                tail=bytes((int(previous[node,ai]) & 255, int(previous_ok[node,ai]), int(planned[node,ai]), int(pending[node,ai])))
                for receiver in subscribers[node]:
                    lasttick=max(0, t-int(hint_age[receiver,ai]))
                    tail += struct.pack("<bBI", int(hint_code[receiver,ai]), int(hint_valid[receiver,ai]), lasttick)
                state[t,node,ai,:40]=np.frombuffer(own_bytes,np.uint8)
                if not economical:
                    state[t,node,ai,40:40+len(tail)]=np.frombuffer(tail,np.uint8)
    reverse_publications=np.zeros((h,n,a),bool);reverse_publications[::16,:,:3]=True
    ledger=count_costs(p,r,actions,reverse_publications,44+6*np.bincount(r,minlength=n),arm_names=ARMS)
    return dict(actions=actions, actionforward=actions, hints=shared_hints, reverse_hints=shared_hints,
                reverse_hints_by_arm=reverse, reverse_valid=revvalid,
                reverse_publications=reverse_publications,
                predictions=pred, shadow=shadow, b_codes=p['own5'],mu_codes=p['own5'],correction_codes=correction_codes, ready=p["ready"], qvalid=p["qvalid"],
                owncodes=p["own5"], cached_hints=shared_cache, cache=cache, state=state, costs=ledger['costs'], arms=ARMS, mainbank_bytes=75,
                economical_bytes=41, provisions=ledger['provisions'])


__all__ = ["ARMS", "COSTS", "prepare", "training_mask", "fit", "simulate"]
