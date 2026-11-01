"""Independent binding of actual C-gate and canonical wire payload evidence.

This extends partial cost records. It does not close construction, raw parser,
validation internals or all caller-return/packet lifetimes.
"""
import hashlib
from numbers import Integral
import re
import struct

import numpy as np


def _int(value, low=0, high=(1<<64)-1):
    if isinstance(value, bool) or not isinstance(value, Integral) or not low <= value <= high:
        raise ValueError("host payload integer has invalid type/range")
    return int(value)


def _sha(raw): return hashlib.sha256(raw).hexdigest()


def _hex(value, size):
    if not isinstance(value, str) or len(value)!=2*size or re.fullmatch('[0-9a-f]*',value)is None:
        raise ValueError("canonical packet hex differs")
    return bytes.fromhex(value)


def _vector(values, length, low, high, dtype):
    if not isinstance(values,list) or len(values)!=length: raise ValueError("typed payload shape differs")
    return np.asarray([_int(v,low,high) for v in values],dtype=dtype)


def host_frame_schedule(rollout):
    rows=([rollout['initialization']]if'initialization'in rollout else[])+rollout['ticks']
    return [{'tick':r['tick'],'actions':[{k:a[k]for k in ('active','cheap','full','gain')}for a in r['actions']],
             'scores':[p.hex()for p in r['score_messages']],
             'feedback':None if r['feedback_message']is None else r['feedback_message'].hex(),
             'probability_codes':r['receiver_prediction']['probability_codes'].tolist()}for r in rows]


def _wire_call(op, packet, *, node=None, tick=None):
    score=len(packet)==46
    if score:
        generated,source,branch,*acc=struct.unpack('<IBB10i',packet)
        payload=np.asarray(acc,dtype=np.int32).tobytes()
    else:
        generated,kind,*codes=struct.unpack('<IB10B',packet)
        if kind!=2:raise ValueError("feedback type differs")
        source,branch=None,None;payload=bytes(codes)
    events=[];digests={}
    def e(kind,name,size):events.append(dict(op=kind,component=name,bytes=size))
    if op=='encode_score':
        digests={'score_acc_i32_borrowed':_sha(payload),'score_packet_u8':_sha(packet)}
        e('read','score_acc_i32_borrowed',40);e('allocate','score_packet_u8',46);e('write','score_packet_u8',46);e('transfer','score_packet_u8',46)
    elif op=='decode_score':
        digests={'score_packet_u8_borrowed':_sha(packet),'score_acc_i32':_sha(payload)}
        e('read','score_packet_u8_borrowed',46);e('allocate','score_acc_i32',40);e('write','score_acc_i32',40);e('transfer','score_acc_i32',40)
    elif op=='receiver_ingest':digests={'decoded_score_acc_i32':_sha(payload)};e('read','decoded_score_acc_i32',40)
    elif op=='encode_feedback':
        digests={'feedback_codes_u8_borrowed':_sha(payload),'feedback_packet_u8':_sha(packet)}
        e('read','feedback_codes_u8_borrowed',10);e('allocate','feedback_packet_u8',15);e('write','feedback_packet_u8',15);e('transfer','feedback_packet_u8',15)
    elif op=='decode_feedback':
        digests={'feedback_packet_u8_borrowed':_sha(packet),'feedback_codes_u8':_sha(payload)}
        e('read','feedback_packet_u8_borrowed',15);e('allocate','feedback_codes_u8',10);e('write','feedback_codes_u8',10);e('transfer','feedback_codes_u8',10)
    elif op=='belief_receive':digests={'decoded_feedback_codes_u8':_sha(payload)};e('read','decoded_feedback_codes_u8',10)
    else:raise ValueError("unexpected wire operation")
    return dict(op=op,tick=generated if tick is None else tick,node_id=source if node is None else node,branch=branch,
                packet_hex=packet.hex(),payload_sha256=digests,events=events,
                peak_payload_bytes=max((e['bytes']for e in events if e['op']=='allocate'),default=0),
                logical_read_bytes=sum(e['bytes']for e in events if e['op']=='read'),
                logical_write_bytes=sum(e['bytes']for e in events if e['op']=='write'),
                transferred_output_bytes=sum(e['bytes']for e in events if e['op']=='transfer'),end_observer_owned_bytes=0)


def _decoded_lifetimes(record,calls):
    if (not isinstance(record,dict)or set(record)!={'events','peak_live_payload_bytes','live_payload_bytes_at_record','scope'}
            or record['scope']!='weak-reference lifetime of decoder-allocated score_acc_i32 and feedback_codes_u8 ndarrays only; packet bytes and caller-return ownership remain outside this trace'):
        raise ValueError("decoded lifetime scope differs")
    live={};allocated={};next_token=0;peak=0;last_point=-1
    for event in record['events']:
        token=_int(event.get('token'));size=_int(event.get('bytes'));component=event.get('component')
        if event.get('op')=='allocate':
            if set(event)!={'op','token','component','bytes','at_call_ordinal'}or token!=next_token:raise ValueError("decoded allocation token differs")
            at=_int(event['at_call_ordinal'],0,len(calls)-1);call=calls[at]
            expected=('score_acc_i32',40)if call['op']=='decode_score'else('feedback_codes_u8',10)if call['op']=='decode_feedback'else None
            if (component,size)!=expected or at in allocated:raise ValueError("decoded allocation differs from actual decoder")
            allocated[at]=token;live[token]=(component,size,at);next_token+=1;point=2*at+1
        elif event.get('op')=='release':
            if set(event)!={'op','token','component','bytes','after_completed_calls'}or token not in live:raise ValueError("decoded release has no live allocation")
            name,n,at=live.pop(token)
            consumer=at+1
            expected_consumer='receiver_ingest'if calls[at]['op']=='decode_score'else'belief_receive'
            if (consumer>=len(calls)or calls[consumer]['op']!=expected_consumer
                    or calls[consumer]['packet_hex']!=calls[at]['packet_hex']):
                raise ValueError("decoded allocation has no matching consumer")
            after=_int(event['after_completed_calls'],consumer+1,len(calls))
            if(component,size)!=(name,n):raise ValueError("decoded release payload differs")
            point=2*after
        else:raise ValueError("unknown decoded lifetime operation")
        if point<last_point:raise ValueError("decoded lifetime order rewinds")
        last_point=point;peak=max(peak,sum(v[1]for v in live.values()))
    if set(allocated)!={i for i,c in enumerate(calls)if c['op']in{'decode_score','decode_feedback'}}:
        raise ValueError("decoder lifetime allocations are partial")
    if (live or _int(record['live_payload_bytes_at_record'])!=0 or _int(record['peak_live_payload_bytes'])!=peak):
        raise ValueError("completed actor retains decoded payloads or peak differs")
    return peak


def _frames(frames,raw,kernel,schedule,wire):
    if not isinstance(frames,list)or [r.get('tick')for r in frames]!=list(range(20 if raw['mode']=='PRESTIMULUS_FULL'else 21,81)):
        raise ValueError("wire frame clock differs")
    actual=[];outputs={};expected=[];pending=None;feedbacks=[];held_codes=None
    scales=np.asarray(wire.get('receiver_branch_scales_f64'),dtype=np.float64)
    if (scales.shape!=(2,)or not np.isfinite(scales).all()or np.any(scales<=0)
            or wire.get('receiver_branch_scales_sha256')!=_sha(scales.tobytes())):
        raise ValueError("wire receiver scale binding differs")
    cache=np.zeros((9,10),dtype=np.int32);branches=np.zeros(9,dtype=np.uint8);valid=np.zeros(9,dtype=bool)
    for action,call in zip(schedule,kernel['calls']):outputs[(action['tick'],action['node'],action['kind'])]=call['output_sha256']
    def add(op,p,**kw):expected.append(dict(call_ordinal=len(expected),**_wire_call(op,p,**kw)))
    for row in frames:
        if set(row)!={'tick','actions','scores','feedback','probability_codes'}or len(row['actions'])!=9:raise ValueError("wire frame shape differs")
        tick=_int(row['tick'])
        if pending is not None:
            for node in range(9):add('decode_feedback',pending);add('belief_receive',pending,node=node,tick=tick)
            pending=None
        for node,a in enumerate(row['actions']):
            if set(a)!={'active','cheap','full','gain'}or any(type(a[k])is not bool for k in ('active','cheap','full')):raise ValueError("wire action flags differ")
            if not a['active']and(a['cheap']or a['full']):raise ValueError("inactive wire action executes model")
            if a['gain']is not None:_int(a['gain'],-(1<<31),(1<<31)-1)
            for kind,key in [('affine','cheap'),('mlp','full')]:
                if a[key]:actual.append(dict(tick=tick,node=node,kind=kind))
        nodes=([n for n,a in enumerate(row['actions'])if a['full']]if raw['mode']=='LOCAL_CACHE'
               else[n for n,a in enumerate(row['actions'])if a['active']])
        if not isinstance(row['scores'],list)or len(row['scores'])!=len(nodes):raise ValueError("wire score count differs from actual actions")
        for node,hex_packet in zip(nodes,row['scores']):
            packet=_hex(hex_packet,46);t,n,branch,*values=struct.unpack('<IBB10i',packet);a=row['actions'][node]
            if (t,n,branch)!=(tick,node,int(a['full']))or _sha(np.asarray(values,dtype=np.int32).tobytes())!=outputs[(tick,node,'mlp'if a['full']else'affine')]:
                raise ValueError("wire score differs from actual C call")
            add('encode_score',packet);add('decode_score',packet);add('receiver_ingest',packet)
            cache[node]=values;branches[node]=branch;valid[node]=True
        if raw['mode']in{'CONTEXT_ONLY','CONTEXT_ONLY_FULL','PRESTIMULUS_FULL'}and held_codes is not None:
            codes=held_codes
        else:
            selected=[raw['selected_static_node']]if raw['mode']=='BEST_STATIC'else list(range(9))
            if not valid[selected].all():raise ValueError("wire fusion lacks paid cached scores")
            mean=(cache[selected].astype(np.float64)*scales[branches[selected],None]).mean(axis=0)
            exp=np.exp(mean-mean.max());codes=np.rint(255*(exp/exp.sum())).astype(np.uint8).tolist()
            if raw['mode']in{'CONTEXT_ONLY','CONTEXT_ONLY_FULL','PRESTIMULUS_FULL'}:held_codes=codes
        if _vector(row['probability_codes'],10,0,255,np.uint8).tolist()!=codes:raise ValueError("receiver codes do not replay from paid score cache/scales")
        sends=raw['mode']=='DIRECT_CONTEXT_H1'or raw['mode']=='HELD_CONTEXT_H8'and(tick-21)%8==0
        if (row['feedback']is not None)!=sends:raise ValueError("feedback schedule differs from frozen mode")
        if sends:
            pending=_hex(row['feedback'],15);generated,kind,*codes=struct.unpack('<IB10B',pending)
            if(generated,kind)!=(tick,2)or codes!=row['probability_codes']:raise ValueError("feedback generation/codes differ from receiver fusion")
            feedbacks.append((tick,codes));add('encode_feedback',pending)
    if pending is not None:
        if raw['mode']!='DIRECT_CONTEXT_H1':raise ValueError("unexpected terminal feedback")
        for node in range(9):add('decode_feedback',pending);add('belief_receive',pending,node=node,tick=81)
    if actual!=schedule:raise ValueError("wire actions differ from C call schedule")
    return expected,feedbacks


def _wire(record,raw,expected):
    if (not isinstance(record,dict)or set(record)!={'schema','mode','input_feature_sha256','calls','receiver_branch_scales_f64','receiver_branch_scales_sha256','decoded_lifetimes','totals','scope'}
            or record['schema']!='autorole.gas-wire-buffers.v1'or record['mode']!=raw['mode']or record['input_feature_sha256']!=raw['input_feature_sha256']):
        raise ValueError("wire execution binding differs")
    scope={'payload':'canonical score/feedback packets and decoded score/codes payloads',
           'operation_peak_payload_bytes':'maximum observer-owned payload within one operation, not a whole-wire-domain live peak; decoded_lifetimes supplies cross-operation decoded-array liveness',
           'borrowed_inputs':'caller arrays and packet bytes are reads, not observer-owned allocations',
           'excludes':'persistent cache/belief state traffic, Python objects/strings/struct internals, validation temporaries, allocator behavior, trace retention and physical RAM; packet/caller-return lifetimes remain unresolved',
           'complete_live_buffer_axis':False}
    if record['scope']!=scope or record['scope']['complete_live_buffer_axis']is not False:raise ValueError("wire scope differs")
    if record['calls']!=expected:raise ValueError("wire operations/packets/events do not replay")
    for call in record['calls']:
        for key in ('call_ordinal','tick','peak_payload_bytes','logical_read_bytes','logical_write_bytes','transferred_output_bytes','end_observer_owned_bytes'):_int(call[key])
        for e in call['events']:_int(e['bytes'])
    reads=sum(c['logical_read_bytes']for c in expected);writes=sum(c['logical_write_bytes']for c in expected)
    totals=dict(calls=len(expected),logical_read_bytes=reads,logical_write_bytes=writes,logical_highwater_bytes=max((c['peak_payload_bytes']for c in expected),default=0))
    if record['totals']!=totals:raise ValueError("wire totals differ")
    for v in record['totals'].values():_int(v)
    score=sum(c['op']=='encode_score'for c in expected);fback=sum(c['op']=='encode_feedback'for c in expected);deliveries=sum(c['op']=='belief_receive'for c in expected)
    if(score!=raw['policy_kernel']['score_messages']or score!=raw['receiver_counters']['score_rx_packets']
            or fback!=raw['receiver_counters']['feedback_tx_packets']or deliveries!=sum(c['feedback_rx_packets']for c in raw['node_feedback_counters'])):
        raise ValueError("wire operation counts differ from existing counters")
    decoded_peak=_decoded_lifetimes(record['decoded_lifetimes'],expected)
    return reads+writes,decoded_peak


def _even(n,d):
    q,r=divmod(abs(n),d)
    return(-1 if n<0 else 1)*(q+int(2*r>d or 2*r==d and q%2==1))


def _gate_bridge():
    events=[]
    def e(op,name,size):events.append(dict(op=op,component=name,bytes=size))
    for row in [('read','caller_cheap_accumulators_i32',40),('allocate','gate_cheap_accumulators_i32',40),('write','gate_cheap_accumulators_i32',40),('read','caller_probability_codes_u8',10),('allocate','gate_probability_codes_u8',10),('write','gate_probability_codes_u8',10),('allocate','gate_accumulator_i32',4),('allocate','gate_choice_u8',1),('read','gate_accumulator_i32',4),('read','gate_choice_u8',1),('release','gate_accumulator_i32',4),('release','gate_choice_u8',1),('release','gate_cheap_accumulators_i32',40),('release','gate_probability_codes_u8',10)]:e(*row)
    return dict(schema='autorole.gas-bridge-buffers.v1',events=events,peak_payload_bytes=55,logical_read_bytes=55,logical_write_bytes=50,transferred_output_bytes=0,end_bridge_owned_bytes=0,scope='named C gate input copies and scalar output buffers; excludes returned scalar values, constructor/validation internals, Python/NumPy mechanics and physical RAM')


def _gate(record,raw,kernel,schedule,frames,feedbacks):
    if (not isinstance(record,dict)or set(record)!={'schema','backend','mode','input_feature_sha256','library','model_threshold_binding','ctypes_abi_sizes','calls','reserved_workspace_bytes_total','scope','excludes'}
            or record['schema']!='autorole.gas-gate-execution.v1'or record['backend']!='c_gate30'or record['mode']!=raw['mode']or record['input_feature_sha256']!=raw['input_feature_sha256']or record['library']!=kernel['library']):
        raise ValueError("C gate binding differs")
    if(raw['mode']not in{'LOCAL_EXIT','DIRECT_CONTEXT_H1','HELD_CONTEXT_H8'}or record['scope']!='successful concrete C gate calls, explicit C source-value payload accesses, named bridge copies and nine caller workspaces'or record['excludes']!='constructor/Python model validation, scalar age/node/tick arguments, logical counters, telemetry, Python/NumPy/ctypes internals, compiler stack and physical RAM'):
        raise ValueError("C gate scope/mode differs")
    sizes={'gas_gate_model_sizeof':44,'gas_gate_workspace_sizeof':30,'gas_gate_traffic_sizeof':40,'gas_gate_accumulator_sizeof':4,'gas_gate_choice_sizeof':1}
    if record['ctypes_abi_sizes']!=sizes or _int(record['reserved_workspace_bytes_total'])!=270:raise ValueError("gate ABI/workspace differs")
    for v in record['ctypes_abi_sizes'].values():_int(v)
    m=record['model_threshold_binding']
    if not isinstance(m,dict)or set(m)!={'weights_i8','weights_sha256','bias','fit_max_abs_accumulator','threshold'}:raise ValueError("gate parameters missing")
    weights=_vector(m['weights_i8'],30,-127,127,np.int8);bias=_int(m['bias'],-(1<<31),(1<<31)-1);threshold=_int(m['threshold'],-(1<<31),(1<<31)-1);maximum=_int(m['fit_max_abs_accumulator'],1,(1<<31)-1)
    if m['weights_sha256']!=_sha(weights.tobytes())or abs(bias)+127*sum(abs(int(w))for w in weights)>(1<<31)-1:raise ValueError("gate model hash/bound differs")
    cheap={(a['tick'],a['node']):c['output_sha256']for a,c in zip(schedule,kernel['calls'])if a['kind']=='affine'}
    full={(a['tick'],a['node'])for a in schedule if a['kind']=='mlp'}
    frame={r['tick']:r for r in frames};last_full=[None]*9
    calls=record['calls']
    if not isinstance(calls,list)or len(calls)!=540:raise ValueError("gate calls do not cover60x9")
    keys={'ordinal','tick','node','cheap_accumulators_i32','probability_codes_u8','age_u32','cheap_accumulators_sha256','probability_codes_sha256','input_codes_sha256','feature_codes_i8','feature_codes_sha256','accumulator','choose_full','payload_traffic','bridge_buffers'}
    for i,c in enumerate(calls):
        tick,node=21+i//9,i%9
        if set(c)!=keys or(_int(c['ordinal']),_int(c['tick']),_int(c['node']))!=(i,tick,node):raise ValueError("gate clock/node order differs")
        scores=_vector(c['cheap_accumulators_i32'],10,-(1<<31),(1<<31)-1,np.int32);p=_vector(c['probability_codes_u8'],10,0,255,np.uint8);age=_int(c['age_u32'],0,(1<<32)-1)
        if c['cheap_accumulators_sha256']!=_sha(scores.tobytes())or c['cheap_accumulators_sha256']!=cheap[(tick,node)]or c['probability_codes_sha256']!=_sha(p.tobytes())or c['input_codes_sha256']!=_sha(scores.tobytes()+p.tobytes()):raise ValueError("gate inputs differ from actual cheap C call")
        if raw['mode']=='LOCAL_EXIT':expected_p=[128]*10;expected_age=8 if last_full[node]is None else min(8,tick-last_full[node])
        else:
            prior=[(t,codes)for t,codes in feedbacks if t<tick]
            generation,expected_p=prior[-1]if prior else(None,[26]*10);expected_age=8 if generation is None else min(8,tick-generation)
        if p.tolist()!=expected_p or age!=expected_age:raise ValueError("gate context is not the paid past context")
        features=[max(-127,min(127,_even(127*int(s),maximum)))for s in scores]+[_even(254*int(v),255)-127 for v in p]+[_even(127*min(8,age),8)]+[127 if n==node else 0 for n in range(9)]
        f=_vector(c['feature_codes_i8'],30,-127,127,np.int8);acc=bias+sum(a*int(w)for a,w in zip(features,weights))
        if f.tolist()!=features or c['feature_codes_sha256']!=_sha(f.tobytes())or _int(c['accumulator'],-(1<<31),(1<<31)-1)!=acc or type(c['choose_full'])is not bool or c['choose_full']!=(acc>threshold):raise ValueError("C gate numerical record does not replay")
        if c['choose_full']!=((tick,node)in full)or frame[tick]['actions'][node]['gain']!=acc:raise ValueError("gate choice/gain differs from actual policy action")
        if(tick,node)in full:last_full[node]=tick
        if c['payload_traffic']!={'model_read_bytes':116,'input_read_bytes':50,'workspace_read_bytes':30,'workspace_write_bytes':30,'output_write_bytes':5}or c['bridge_buffers']!=_gate_bridge():raise ValueError("gate payload or bridge events differ")
        for v in c['payload_traffic'].values():_int(v)
        for e in c['bridge_buffers']['events']:_int(e['bytes'])
    if raw['typed_policy_counters']['gate_macs']!=540*30:raise ValueError("gate C calls differ from legacy primitives")
    return 540*(116+50+30+30+5+55+50),270


def validate_host_payloads(records,raw,kernel,schedule):
    frames=records['host_frame_schedule'];expected,feedbacks=_frames(frames,raw,kernel,schedule,records['wire'])
    traffic,decoded_peak=_wire(records['wire'],raw,expected)
    gate_traffic,gate_workspace=_gate(records['gate'],raw,kernel,schedule,frames,feedbacks)if'gate'in records else(0,0)
    return {'gate_payload_traffic_bytes':gate_traffic,'wire_payload_traffic_bytes':traffic,
            'gate_workspace_reservations_bytes':gate_workspace,'gate_known_call_phase_bytes':383 if gate_workspace else 0,
            'wire_known_score_call_phase_bytes':374,'decoded_array_peak_bytes':decoded_peak,
            'scope':'C gate payloads, canonical codec operations and weakly observed decoder-array lifetimes; construction, caller packet/return ownership and raw parser remain incomplete'}
