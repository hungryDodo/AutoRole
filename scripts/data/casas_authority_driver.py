"""Persistent-authority trace driver with an explicit pre-source decision interface.

The frozen 619 runner is left unchanged. This driver keeps its wire/state rules
and exposes only a public local tick plus the already-paid receiver features to
the decision callback. Numerical source rows and private labels are never inputs.
"""
from __future__ import annotations

import gzip
import json
import numpy as np

import casas_lease_io as parent
from autorole.data.casas_context import receiver_features
from autorole.data.casas_lease_receiver import PaidReceiver
from autorole.data.casas_lease_sender import PendingSender
from autorole.data.casas_query_authority import TokenAuthority, lease_grants


def req(ok,message):
    if not ok:raise ValueError(message)


def simulate(out,on,off,y,scored,pair,offset,decision,*,utility_calls=False,clock_schedule=False):
    req(on.shape==off.shape and on.ndim==2 and on.shape[1]==31 and len(on)==len(y)==len(scored)
        and len(on)>0 and len(on)%30==0,'timeline arrays')
    req(isinstance(utility_calls,bool) and isinstance(clock_schedule,bool) and not(utility_calls and clock_schedule),'decision accounting')
    sender,receiver,authority=PendingSender(offset),PaidReceiver(offset),TokenAuthority()
    snapshots={k:[] for k in parent.FIELDS};costs={};features=[];ticks=[];boundaries=[];bticks=[];modes=[];jobs=[];grants=[]
    mode=0;lease_packets=()
    for local in range(len(on)):
        tick=offset+local;boundary=local%30==0
        if boundary:
            context=receiver_features(receiver.snapshot())[0];context.setflags(write=False)
            boundaries.append(context);bticks.append(tick)
            chosen=decision(local,context)
            req(not isinstance(chosen,(bool,np.bool_)) and isinstance(chosen,(int,np.integer)) and chosen in (0,1),'integer mode')
            mode=int(chosen);modes.append(mode)
            lease_packets=lease_grants('static' if mode else 'cyclic',pair,tick)
        phase=local%30;packets=lease_packets[2*phase:2*phase+2]
        received=authority.receive_batch(packets,tick);queries=authority.active_queries(tick)
        req(len(queries) in (0,2) and(not packets or not queries),'grant/data exclusivity')
        expected=tuple(pair) if mode else tuple(sorted(((2*tick)%31,(2*tick+1)%31)))
        req(not queries or queries==expected,'local token eligibility')
        # All decisions and addressed grants precede this first source access.
        sent=sender.step(on[local],off[local],queries);obs=receiver.step(sent['jobs'])
        for key in parent.FIELDS:snapshots[key].append(obs[key][0])
        if scored[local]:features.append(receiver_features(obs)[0]);ticks.append(tick)
        jobs.append([[*j[:9],bytes(j[9]).hex(),*j[10:]] for j in sent['jobs']])
        if packets:grants.append([local,[packet.hex() for packet in packets]])
        control=6*len(packets);raw=sent['tx_bytes'];calls=int(utility_calls and boundary);clock=int(clock_schedule and boundary)
        row={'raw_TX_bytes':raw,'raw_RX_bytes':raw,'control_TX_bytes':control,'control_RX_bytes':control,
             'TX_bytes':raw+control,'RX_bytes':raw+control,'data_queries':len(queries),
             'missed_public_query_opportunities':2-len(queries),'all_node_history_updates':31,
             'slot_tests':sent['slot_tests'],'expired_records':len(sent['expired']),
             'B12_overflows':int(raw+control>12),'aggregate_RX_cap_overflows':int(raw+control>12),
             'individual_recipient_B12_overflows':int(max(raw,6 if packets else 0)>12),
             'authority_eligibility_predicate_calls':31,'authority_expiry_slot_visits':31,
             'authority_token_slot_reads':62+len(packets),'authority_grant_validations':len(packets),
             'authority_grant_packet_bytes_read':control,'grant_activation_delay_ticks_sum':sum(g.valid_from-tick for g in received),
             'handover_first_data_delay_ticks':(1 if mode else 16) if boundary else 0,
             'controller_grant_words_generated':len(packets),'controller_mode_decisions':int(boundary),
             'logical_task_readout_MACs':806*11,'utility_decision_calls':calls,'utility_prediction_MACs':806*calls,
             'utility_scaler_subtractions':806*calls,'utility_scaler_divisions':806*calls,
             'utility_bias_adds':calls,'utility_comparisons':calls,
             'public_clock_schedule_evaluations':clock,'public_clock_integer_multiplications':2*clock,
             'public_clock_integer_divisions':3*clock,'public_clock_integer_additions':clock,'public_clock_integer_subtractions':clock}
        for key,value in row.items():costs.setdefault(key,[]).append(value)
    np.savez_compressed(out/'snapshot_fields.npz',**{k:np.asarray(v) for k,v in snapshots.items()})
    features=np.asarray(features,np.float64).reshape(-1,806);ticks=np.asarray(ticks,np.int64)
    np.savez_compressed(out/'rows.npz',features=features,scene_ticks=ticks,target_ids_private=y[ticks-offset])
    np.savez_compressed(out/'boundary.npz',features=np.asarray(boundaries),scene_ticks=np.asarray(bticks,np.int64),modes=np.asarray(modes,np.uint8))
    np.savez_compressed(out/'costs.npz',**{k:np.asarray(v,np.int64) for k,v in costs.items()})
    for name,value in (('trace_jobs',jobs),('grants',grants)):
        (out/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps(value,separators=(',',':')).encode(),mtime=0))
    (out/'final_state.bin').write_bytes(sender.snapshot()['final_bytes'])
    (out/'authority_state.bin').write_bytes(authority.snapshot(offset+len(on)-1))
    return {'ticks':len(on),'next_tick':sender.next_tick,'onsets':int(scored.sum()),'costs':{k:int(sum(v)) for k,v in costs.items()},
            'analytical_private_state_bytes':149,'analytical_host_state_bytes':150,
            'node_state_scope':'143B original logical sender including clock plus6B token; host150B analytical not measured RAM',
            'controller_authority_table_bytes':186,'task_model_scaler_bytes_float64':83912,
            'utility_model_scaler_bytes_float64':19352 if utility_calls else 0,
            'controller_clock_quota_bytes':2 if clock_schedule else 0,
            'information_guard':'pre-source decision from public tick and own paid receiver features; addressed tokens alone authorize queries',
            'cost_scope':'application bytes and logical operations; NN MAC allowance is not total CPU, physical energy or latency',
            'latency_scope':'grant/handover public10s ticks; full host stage time includes audit and I/O, not inference latency',
            'held_labels_used_for_policy':False}
