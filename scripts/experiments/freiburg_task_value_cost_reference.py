"""Independent scalar logical-cost oracle for the task-value controller."""
from __future__ import annotations

import numpy as np


def reference_costs(observed, ready, qvalid, route, actions, listens, utility_used,
                    state, arm_names, cost_names):
    """Return scalar-event int64[H,N,A,K] receipts; no producer imports."""
    o=np.asarray(observed,bool); rd=np.asarray(ready,bool); q=np.asarray(qvalid,bool)
    r=np.asarray(route,np.int64); act=np.asarray(actions,bool); listen=np.asarray(listens,bool)
    used=np.asarray(utility_used,bool); st=np.asarray(state,np.uint8); names=tuple(arm_names); fields=tuple(cost_names)
    h,n=o.shape; a=len(names)
    if rd.shape!=(h,n) or q.shape!=(h,n) or r.shape!=(n,) or act.shape!=(h,n,a) or listen.shape!=act.shape or used.shape!=act.shape or st.shape[:3]!=act.shape:
        raise ValueError("inconsistent task-value receipt shapes")
    ci={x:i for i,x in enumerate(fields)}; out=np.zeros((h,n,a,len(fields)),np.int64)
    positive=[False]*n
    for x in r: positive[int(x)]=True
    source=np.zeros((h,n),bool); source[1:]=q[1:]&q[:-1]
    def add(t,i,j,k,v=1): out[t,i,j,ci[k]]+=int(v)
    for t in range(h):
        cycle=(t//16)*16; length=16 if h-cycle>=16 else 8; quota=5 if length==16 else 3; left=length-(t-cycle); reset=t==cycle
        for j,name in enumerate(names):
            direct=name in ("DIRECT_TASK_LOSS","COMPILED_DIRECT"); local=name.startswith("LOCAL")
            for i in range(n):
                sent=bool(act[t,i,j]); received=bool(act[t,r[i],j]); use=bool(rd[t,i] and q[t,r[i]] and received and not local)
                add(t,i,j,'sensing_attempts'); add(t,i,j,'ownhistory_writes',2); add(t,i,j,'clock_state_writes',2); add(t,i,j,'clock_reads')
                if o[t,i]: add(t,i,j,'canonical_rounds'); add(t,i,j,'anchor_writes',2)
                if q[t,i]:
                    add(t,i,j,'source_encoder_subtractions',2); add(t,i,j,'source_encoder_round_divisions'); add(t,i,j,'source_encoder_clip_comparisons',2)
                if rd[t,i]:
                    add(t,i,j,'own_feature_reads',15); add(t,i,j,'own_feature_writes',5); add(t,i,j,'feature_subtractions',10)
                    add(t,i,j,'feature_round_divisions',5); add(t,i,j,'feature_clip_comparisons',10); add(t,i,j,'b_inferences'); add(t,i,j,'prediction_writes')
                if use:
                    add(t,i,j,'mu_inferences'); add(t,i,j,'correction_inferences'); add(t,i,j,'mu_quantizations'); add(t,i,j,'mu_clip_comparisons',2)
                if direct:
                    beforetx=(quota if positive[i] else 0) if reset else int(st[t-1,i,j,42])
                    beforerx=quota if reset else int(st[t-1,i,j,43])
                    expected=beforerx>0
                    if bool(listen[t,i,j])!=expected: raise AssertionError('receiver quota listener mismatch')
                    infer=positive[i] and beforetx>0 and left!=beforetx and source[t,i]
                    if bool(used[t,i,j])!=infer: raise AssertionError('utility inference mask mismatch')
                    add(t,i,j,'TXquota_writes',int(sent)+int(positive[i] and reset)); add(t,i,j,'RXquota_writes',int(received)+int(reset))
                    add(t,i,j,'quota_resets',int(positive[i] and reset)+int(reset)); add(t,i,j,'previous_code_writes',2*int(positive[i]))
                    add(t,i,j,'source_validity_checks',2*int(positive[i] and beforetx>0 and left!=beforetx)); add(t,i,j,'quota_checks',int(positive[i])+int(positive[i] and beforetx>0))
                else:
                    expected=False if local else (True if name=='DENSE' else received)
                    if bool(listen[t,i,j])!=expected: raise AssertionError('control listener mismatch')
                    infer=False
                if infer:
                    add(t,i,j,'utility_inferences'); add(t,i,j,'utility_feature_reads',2); add(t,i,j,'utility_feature_products',3)
                    add(t,i,j,'utility_feature_round_divisions',3); add(t,i,j,'utility_feature_writes',5); add(t,i,j,'utility_comparisons')
                heads=int(rd[t,i])+2*int(use)+int(infer)
                add(t,i,j,'integer_MACs',5*heads); add(t,i,j,'rescale_products',heads); add(t,i,j,'rescale_round_divisions',heads)
                if bool(listen[t,i,j]): add(t,i,j,'listen_slots')
                if sent:
                    add(t,i,j,'publications'); add(t,i,j,'packet_encodes'); add(t,i,j,'payload_bytes_published',2)
                if received:
                    add(t,i,j,'edge_deliveries'); add(t,i,j,'payload_bytes_delivered',2); add(t,i,j,'packet_validity_checks')
    return out


__all__=['reference_costs']
