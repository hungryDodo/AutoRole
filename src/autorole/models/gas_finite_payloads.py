"""Reconcile executed finite L1/nullable-clock payloads with legacy subsets."""
from copy import deepcopy

from autorole.data.gas_nullable_clock import validate_nullable_clock
from .gas_cache_l1 import validate_cache_l1


def _clock_calls(ticks):
    calls = [dict(op='set', value=None)]
    last = None
    for tick in ticks:
        # Successful wire transitions inspect last-decision presence, inspect
        # its value for the rewind guard when initialized, then presence again
        # for the existing work counter. Each transition finally writes tick.
        calls.extend(dict(op='read', result=last) for _ in range(2 if last is None else 3))
        calls.append(dict(op='set', value=tick)); last = tick
    return calls


def validate_finite_payloads(record, raw, execution, ownership, supplementary):
    keys = {'schema', 'mode', 'input_feature_sha256', 'receiver_clock', 'belief_clocks', 'cache_l1_calls'}
    if (not isinstance(record, dict) or set(record) != keys
            or record['schema'] != 'autorole.gas-finite-payloads.v1'
            or record['mode'] != raw['mode'] or record['input_feature_sha256'] != raw['input_feature_sha256']
            or execution is None or ownership is None):
        raise ValueError('finite payload source/binding or ownership differs')
    mode = raw['mode']; frames = execution['host_frame_schedule']
    fusions = {row['decision_tick'] for row in execution['receiver']['fusions']}
    receiver_ticks, belief_ticks, pending = [], [], None
    for frame in frames:
        tick = frame['tick']
        if pending is not None: belief_ticks.append(tick); pending = None
        if mode in {'DIRECT_CONTEXT_H1', 'HELD_CONTEXT_H8'}: belief_ticks.append(tick)
        receiver_ticks.extend([tick]*len(frame['scores']))
        if tick in fusions: receiver_ticks.append(tick)
        if frame['feedback'] is not None: pending = frame['feedback']
    if pending is not None: belief_ticks.append(81)
    _, receiver = validate_nullable_clock(record['receiver_clock'], _clock_calls(receiver_ticks))
    clocks = [receiver]; transitions = [len(receiver_ticks)]
    beliefs = record['belief_clocks']
    if not isinstance(beliefs, list) or len(beliefs) != (9 if mode in {'DIRECT_CONTEXT_H1','HELD_CONTEXT_H8'} else 0):
        raise ValueError('finite payload belief clock multiplicity differs')
    for node,row in enumerate(beliefs):
        if not isinstance(row,dict) or set(row) != {'node','record'} or type(row['node'])is not int or row['node']!=node:
            raise ValueError('finite payload belief node differs')
        _, clock = validate_nullable_clock(row['record'], _clock_calls(belief_ticks))
        clocks.append(clock); transitions.append(len(belief_ticks))
    actual_clock = sum(clock['read_bytes']+clock['write_bytes'] for clock in clocks)
    # The old accepted-transition counters paid one u32 clock write and one
    # conditional u32 read. Constructor nullable storage was explicitly absent.
    old_clock = sum(4*n+4*max(0,n-1) for n in transitions)
    calls = record['cache_l1_calls']
    if not isinstance(calls,list) or mode != 'LOCAL_CACHE' and calls:
        raise ValueError('finite payload L1 calls occur in an inactive mode')
    by_call = {(s['tick'],s['node'],s['kind']):call for s,call in
               zip(execution['kernel_action_schedule'],execution['kernel']['calls'])}
    last_cache, at, l1_traffic, peak = {}, 0, 0, 0
    if mode == 'LOCAL_CACHE':
        threshold = supplementary['configuration']['cache_l1_threshold_i32']
        for frame in frames:
            for node,action in enumerate(frame['actions']):
                key = (frame['tick'],node,'affine')
                current_sha = by_call[key]['input_sha256']
                if node in last_cache:
                    if at >= len(calls): raise ValueError('finite payload L1 call omitted')
                    call = calls[at]; at += 1
                    if (not isinstance(call,dict) or set(call) != {'tick','node','runtime_components','record'}
                            or type(call['tick']) is not int or type(call['node'])is not int
                            or (call['tick'],call['node']) != (frame['tick'],node)):
                        raise ValueError('finite payload L1 call schedule differs')
                    value = validate_cache_l1(call['record'],current_sha,last_cache[node])
                    if (value['result']>threshold) is not action['full']:
                        raise ValueError('finite payload L1 refresh decision differs')
                    expected_base = dict(current_q_row=288,receiver_prediction=0,pending_feedback_payload=0,retained_score_packets=0)
                    if (not isinstance(call['runtime_components'],dict)
                            or any(type(v)is not int for v in call['runtime_components'].values())
                            or call['runtime_components'] != expected_base):
                        raise ValueError('finite payload L1 coexisting runtime differs')
                    # Prior local_cache_state_read_bytes already contains the
                    # cached int8 source read. The current row read is new.
                    l1_traffic += value['logical_read_bytes']+value['logical_write_bytes']-32
                    peak = max(peak,288+value['peak_live_bytes'])
                if action['full']: last_cache[node] = current_sha
    if at != len(calls): raise ValueError('finite payload extra L1 calls')
    summary = dict(clock_instances=len(clocks),clock_transitions=sum(transitions),
        actual_clock_RW_bytes=actual_clock,previous_abstract_clock_RW_bytes=old_clock,
        clock_RW_adjustment_bytes=actual_clock-old_clock,
        actual_clock_capacity_bytes=sum(c['capacity_bytes'] for c in clocks),
        previous_clock_capacity_bytes=4*len(clocks),additional_persistent_capacity_bytes=len(clocks),
        L1_calls=at,L1_additional_RW_bytes=l1_traffic,known_L1_coexisting_peak_bytes=peak,
        additional_payload_RW_bytes=actual_clock-old_clock+l1_traffic,
        superseded_markers='ownership v1 nullable last_decision_tick marker is resolved for this explicitly typed path only; old reports and broad legacy API retained',
        component_closure=dict(LOCAL_CACHE_L1=True,typed_nullable_clock=True),
        missing=['finite audit-runtime boundary validation array evidence','deployed parser/interface qualification and source/audit reconciliation','constructor temporary ownership beyond the two resolved components'],
        complete_deployment_cost=False)
    return deepcopy(record), summary


__all__ = ['validate_finite_payloads']
