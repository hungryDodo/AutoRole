"""Scalar, independent receipt oracle for Freiburg paid-context costs.

This module deliberately does not import the producer.  It expands every
node/arm/tick event with ordinary Python control flow, for comparison against
the vectorized accounting implementation; counters remain logical protocol
operations, never physical energy or radio measurements.
"""
from __future__ import annotations

import numpy as np


def reference_costs(observed, ready, qvalid, route, actions, reverse_publications,
                    arm_names, cost_names):
    """Return exact ``int64[hour,node,arm,cost]`` scalar event receipts."""
    obs=np.asarray(observed,dtype=bool); rd=np.asarray(ready,dtype=bool)
    qv=np.asarray(qvalid,dtype=bool); r=np.asarray(route,dtype=np.int64)
    act=np.asarray(actions,dtype=bool); rev=np.asarray(reverse_publications,dtype=bool)
    names=tuple(arm_names); fields=tuple(cost_names)
    if obs.ndim != 2 or rd.shape != obs.shape or qv.shape != obs.shape:
        raise ValueError("hour/node masks required")
    h,n=obs.shape
    if r.shape != (n,) or np.any(r<0) or np.any(r>=n) or act.shape != (h,n,len(names)) or rev.shape != act.shape:
        raise ValueError("route or action shape invalid")
    ix={name:i for i,name in enumerate(fields)}
    required=("sensing_attempts","canonical_rounds","ownhistory_writes","anchor_writes",
              "clock_reads","clock_state_writes","previous_code_writes","source_encoder_subtractions",
              "source_encoder_round_divisions","source_encoder_clip_comparisons","own_feature_reads",
              "feature_subtractions","feature_round_divisions","feature_clip_comparisons","own_feature_writes",
              "b_inferences","mu_inferences","correction_inferences","integer_MACs","rescale_products",
              "rescale_round_divisions","quantizations","quantization_clip_comparisons","forward_listens",
              "prediction_writes","forward_publications","forward_edge_deliveries","packet_encodes",
              "forward_payload_published","forward_payload_delivered","reverse_publications",
              "reverse_edge_deliveries","reverse_payload_published","reverse_payload_delivered","reverse_listens",
              "cache_writes","validity_checks","score_refreshes","score_subscriber_reads","score_source_reads",
              "score_subtractions","score_squares","score_sums","score_comparisons","plan_writes",
              "plan_changes","cache_age_checks","plan_reads","hint_generations","mode_writes","mode_changes")
    missing=set(required)-set(ix)
    if missing: raise ValueError("missing cost fields: "+repr(sorted(missing)))
    out=np.zeros((h,n,len(names),len(fields)),np.int64)
    subscribers=[[] for _ in range(n)]
    for receiver,source in enumerate(r.tolist()): subscribers[source].append(receiver)
    positive=[bool(x) for x in subscribers]
    paid={"ACTIVE_CONTEXT","IGNORED_CONTEXT","COMPILED_CONTEXT"}
    local={"LOCAL_MATCHED","LOCAL_ECONOMICAL"}
    last_plan=[[False for _ in names] for _ in range(n)]
    last_mode=[[name in paid for name in names] for _ in range(n)]
    def add(t,node,arm,key,value=1): out[t,node,arm,ix[key]] += int(value)
    for t in range(h):
        for ai,name in enumerate(names):
            ispaid=name in paid; islocal=name in local; econ=name=="LOCAL_ECONOMICAL"
            for node in range(n):
                received=bool(act[t,r[node],ai])
                use=received and qv[t,r[node]] and rd[t,node] and not islocal
                add(t,node,ai,"sensing_attempts"); add(t,node,ai,"ownhistory_writes",2)
                add(t,node,ai,"clock_reads"); add(t,node,ai,"clock_state_writes",2)
                if obs[t,node]: add(t,node,ai,"canonical_rounds"); add(t,node,ai,"anchor_writes",2)
                if qv[t,node]:
                    add(t,node,ai,"source_encoder_subtractions",2); add(t,node,ai,"source_encoder_round_divisions")
                    add(t,node,ai,"source_encoder_clip_comparisons",2)
                if rd[t,node]:
                    add(t,node,ai,"own_feature_reads",15); add(t,node,ai,"feature_subtractions",10)
                    add(t,node,ai,"feature_round_divisions",5); add(t,node,ai,"feature_clip_comparisons",10)
                    add(t,node,ai,"own_feature_writes",5); add(t,node,ai,"b_inferences")
                    add(t,node,ai,"integer_MACs",5); add(t,node,ai,"rescale_products"); add(t,node,ai,"rescale_round_divisions")
                    add(t,node,ai,"prediction_writes")
                    if not econ:
                        add(t,node,ai,"mu_inferences"); add(t,node,ai,"integer_MACs",5)
                        add(t,node,ai,"rescale_products"); add(t,node,ai,"rescale_round_divisions")
                        add(t,node,ai,"quantizations"); add(t,node,ai,"quantization_clip_comparisons",2)
                if use:
                    add(t,node,ai,"correction_inferences"); add(t,node,ai,"integer_MACs",5)
                    add(t,node,ai,"rescale_products"); add(t,node,ai,"rescale_round_divisions")
                if ispaid:
                    listen=True if t%4==1 else (last_mode[node][ai] if t%4==3 else False)
                elif name=="DENSE": listen=True
                elif islocal: listen=False
                else: listen=received
                if listen: add(t,node,ai,"forward_listens")
                if ispaid and positive[node]: add(t,node,ai,"previous_code_writes",2)
                if act[t,node,ai]:
                    add(t,node,ai,"forward_publications"); add(t,node,ai,"packet_encodes")
                    add(t,node,ai,"forward_payload_published",2)
                if received:
                    add(t,node,ai,"forward_edge_deliveries"); add(t,node,ai,"forward_payload_delivered",2)
                add(t,node,ai,"validity_checks",6+int(received))
                if ispaid and t%16==0: add(t,node,ai,"reverse_listens",len(subscribers[node]))
                if ispaid and t%4==1:
                    if positive[node]:
                        degree=len(subscribers[node]); add(t,node,ai,"score_refreshes")
                        add(t,node,ai,"score_subscriber_reads",2*degree); add(t,node,ai,"score_source_reads",2)
                        add(t,node,ai,"score_subtractions",3*degree); add(t,node,ai,"score_squares",2*degree)
                        add(t,node,ai,"score_sums",max(degree-1,0)); add(t,node,ai,"score_comparisons")
                        add(t,node,ai,"plan_writes"); add(t,node,ai,"cache_age_checks",degree)
                        add(t,node,ai,"validity_checks",degree+2)
                        if bool(act[t,node,ai]) != last_plan[node][ai]: add(t,node,ai,"plan_changes")
                        last_plan[node][ai]=bool(act[t,node,ai])
                    newmode=not received; add(t,node,ai,"mode_writes")
                    if newmode != last_mode[node][ai]: add(t,node,ai,"mode_changes")
                    last_mode[node][ai]=newmode
                if ispaid and t%4==3 and positive[node]: add(t,node,ai,"plan_reads")
            # Reverse publications are emitted by receiver and delivered/cache
            # charged to its route-selected source (including invalid hints).
            for receiver in range(n):
                if rev[t,receiver,ai]:
                    source=int(r[receiver]); add(t,receiver,ai,"reverse_publications")
                    add(t,receiver,ai,"packet_encodes"); add(t,receiver,ai,"hint_generations")
                    add(t,receiver,ai,"reverse_payload_published",2)
                    add(t,source,ai,"reverse_edge_deliveries"); add(t,source,ai,"reverse_payload_delivered",2)
                    add(t,source,ai,"cache_writes",6)
    return out


__all__ = ["reference_costs"]
