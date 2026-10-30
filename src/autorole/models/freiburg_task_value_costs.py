"""Logical resource receipts for the fixed forward-only value controller.

Each counter names a primitive count, slot or byte quantity. They are neither
host instruction counts nor measured radio energy/latency. Input encoding is
the fixed common703 frontend; decoder mu/correction are evaluated lazily only
on a valid paid current report. Reserved and economical storage are separate.
"""
import numpy as np

COSTS=('sensing_attempts','canonical_rounds','ownhistory_writes','clock_state_writes',
 'anchor_writes','source_encoder_subtractions','source_encoder_round_divisions',
 'source_encoder_clip_comparisons','own_feature_reads','own_feature_writes',
 'feature_subtractions','feature_round_divisions','feature_clip_comparisons',
 'b_inferences','mu_inferences','correction_inferences','utility_inferences',
 'integer_MACs','rescale_products','rescale_round_divisions','mu_quantizations',
 'mu_clip_comparisons','utility_feature_reads','utility_feature_products',
 'utility_feature_round_divisions','utility_feature_writes','utility_comparisons',
 'source_validity_checks','quota_checks','TXquota_writes','RXquota_writes',
 'quota_resets','previous_code_writes','listen_slots','publications',
 'edge_deliveries','packet_encodes','payload_bytes_published','payload_bytes_delivered',
 'clock_reads','packet_validity_checks','prediction_writes')
CI={name:i for i,name in enumerate(COSTS)}

def account(prepared,route,trace,arm_names):
    names=tuple(arm_names);actions=np.asarray(trace['actions'],bool)
    h,n,a=actions.shape;r=np.asarray(route,np.int64);o=prepared['observed'];ready=prepared['ready'];qv=prepared['current_valid']
    if a!=len(names)or r.shape!=(n,):raise ValueError('fixed arm/route shapes')
    positive=np.bincount(r,minlength=n)>0;costs=np.zeros((h,n,a,len(COSTS)),np.int64)
    sourcevalid=np.zeros((h,n),bool);sourcevalid[1:]=qv[1:]&qv[:-1]
    for t in range(h):
        cycle=t//16*16;length=16 if h-cycle>=16 else 8;slotsleft=length-(t-cycle);quota=5 if length==16 else 3
        reset=t==cycle
        for j,name in enumerate(names):
            c=costs[t,:,j];direct=name in('DIRECT_TASK_LOSS','COMPILED_DIRECT');local=name.startswith('LOCAL')
            sent=actions[t,:,j];delivered=sent[r];use=ready[t]&qv[t,r]&delivered&(not local)
            c[:,CI['sensing_attempts']]=1;c[:,CI['canonical_rounds']]=o[t]
            c[:,CI['ownhistory_writes']]=2;c[:,CI['clock_state_writes']]=2;c[:,CI['anchor_writes']]=2*o[t]
            c[:,CI['source_encoder_subtractions']]=2*qv[t];c[:,CI['source_encoder_round_divisions']]=qv[t];c[:,CI['source_encoder_clip_comparisons']]=2*qv[t]
            c[:,CI['own_feature_reads']]=15*ready[t];c[:,CI['own_feature_writes']]=5*ready[t]
            c[:,CI['feature_subtractions']]=10*ready[t];c[:,CI['feature_round_divisions']]=5*ready[t];c[:,CI['feature_clip_comparisons']]=10*ready[t]
            c[:,CI['b_inferences']]=ready[t];c[:,CI['mu_inferences']]=use;c[:,CI['correction_inferences']]=use
            c[:,CI['mu_quantizations']]=use;c[:,CI['mu_clip_comparisons']]=2*use
            if direct:
                before_tx=np.where(positive,quota,0) if reset else trace['state'][t-1,:,j,42].astype(np.int64)
                before_rx=np.full(n,quota) if reset else trace['state'][t-1,:,j,43].astype(np.int64)
                used=positive&(before_tx>0)&(slotsleft!=before_tx)&sourcevalid[t]
                expected_listen=before_rx>0
                np.testing.assert_array_equal(used,trace['utility_used'][t,:,j])
                np.testing.assert_array_equal(expected_listen,trace['listens'][t,:,j])
                c[:,CI['TXquota_writes']]=sent.astype(np.int64)+positive.astype(np.int64)*reset;c[:,CI['RXquota_writes']]=delivered+int(reset)
                c[:,CI['quota_resets']]=(positive.astype(np.int64)+1)*reset
                c[:,CI['previous_code_writes']]=2*positive
                c[:,CI['source_validity_checks']]=2*(positive&(before_tx>0)&(slotsleft!=before_tx))
                c[:,CI['quota_checks']]=positive.astype(np.int64)+(positive&(before_tx>0)).astype(np.int64)
            else:
                used=np.zeros(n,bool)
                expected_listen=np.zeros(n,bool)if local else (np.ones(n,bool)if name=='DENSE'else delivered)
                np.testing.assert_array_equal(expected_listen,trace['listens'][t,:,j])
            c[:,CI['utility_inferences']]=used;c[:,CI['utility_feature_reads']]=2*used
            c[:,CI['utility_feature_products']]=3*used;c[:,CI['utility_feature_round_divisions']]=3*used;c[:,CI['utility_feature_writes']]=5*used;c[:,CI['utility_comparisons']]=used
            heads=ready[t].astype(np.int64)+2*use.astype(np.int64)+used.astype(np.int64)
            c[:,CI['integer_MACs']]=5*heads;c[:,CI['rescale_products']]=heads;c[:,CI['rescale_round_divisions']]=heads
            c[:,CI['listen_slots']]=expected_listen;c[:,CI['publications']]=sent;c[:,CI['edge_deliveries']]=delivered;c[:,CI['packet_encodes']]=sent
            c[:,CI['payload_bytes_published']]=2*sent;c[:,CI['payload_bytes_delivered']]=2*delivered;c[:,CI['clock_reads']]=1
            c[:,CI['packet_validity_checks']]=delivered;c[:,CI['prediction_writes']]=ready[t]
    # Decoder75, utility17, thresholds2xint64=16. All main reservations
    # include108B; economical static compilation removes utility+cutoffs33B.
    profiles={}
    for name in names:
        if name=='LOCAL_ECONOMICAL':bank=41;prov=49;state=40
        elif name.startswith('LOCAL'):bank=108;prov=116;state=44
        elif name=='DENSE':bank=108;prov=119;state=44
        elif name in('DIRECT_TASK_LOSS','COMPILED_DIRECT'):bank=108;prov=121;state=44
        else:bank=108;prov=122;state=44
        profiles[name]=dict(reserved_model_and_cutoff_bytes_per_node=bank,provision_bytes_per_node=prov,reserved_dynamic_state_bytes_per_node=state,
            used_dynamic_state_bytes_per_node=44 if name in('DIRECT_TASK_LOSS','COMPILED_DIRECT') else 40,
            initialization_bytes_per_block=Nbytes(n,state),provision_once_bytes=Nbytes(n,prov))
        if name.startswith('STATIC')or name=='TRAIN_SELECTED_STATIC':profiles[name]['economical_static']=dict(model_bytes_per_node=75,provision_bytes_per_node=89,dynamic_bytes_per_node=40,identical_actions_and_predictions=True)
        if name=='DENSE':profiles[name]['economical_dense']=dict(model_bytes_per_node=75,provision_bytes_per_node=86,dynamic_bytes_per_node=40)
    return dict(costs=costs,profiles=profiles)

def Nbytes(nodes,each):return int(nodes)*int(each)
