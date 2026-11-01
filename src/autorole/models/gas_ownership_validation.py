"""Independent schedule, value and lifetime replay of named caller payloads."""
from copy import deepcopy
import hashlib
import struct

import numpy as np

from .gas_caller_validation import _same
from .gas_initialization_validation import validate_initializations


def _identity(value):
    value = np.asarray(value)
    body = value.astype(value.dtype.newbyteorder('<'), copy=False).tobytes()
    return dict(dtype=value.dtype.name, shape=list(value.shape), bytes=len(body),
                sha256=hashlib.sha256(body).hexdigest())


def validate_ownership(record, raw, execution):
    required = {'schema', 'mode', 'input_feature_sha256', 'caller', 'receiver',
                'beliefs', 'gate', 'local_policy', 'frontends'}
    if (not isinstance(record, dict) or set(record) != required
            or record['schema'] != 'autorole.gas-constructor-caller.v1'
            or record['mode'] != raw['mode']
            or record['input_feature_sha256'] != raw['input_feature_sha256']
            or execution is None or not {'wire', 'host_frame_schedule', 'kernel_setup'} <= set(execution)):
        raise ValueError('ownership source/binding or actual execution is missing')
    initialization = validate_initializations(record, raw, execution)
    mode = raw['mode']; frames = execution['host_frame_schedule']
    context_mode = mode in {'HELD_CONTEXT_H8', 'DIRECT_CONTEXT_H1'}
    gate_mode = context_mode or mode == 'LOCAL_EXIT'
    if gate_mode and 'gate' not in execution:
        raise ValueError('ownership concrete gate record is missing')
    events, live, predicted, cache, cached_output = [], {}, None, {}, {}
    kernel_calls = iter(zip(execution['kernel']['calls'], execution['kernel_action_schedule']))
    fusions = {row['decision_tick']: row for row in execution['receiver']['fusions']}
    pending = None; last_codes = [26]*10; current_codes = last_codes
    held_mode = mode in {'CONTEXT_ONLY', 'CONTEXT_ONLY_FULL', 'PRESTIMULUS_FULL'}
    peak = extra_writes = copy_count = 0

    def event(event_name, **fields): events.append(dict(ordinal=len(events), event=event_name, **fields))

    def array(component, tick, node, identity):
        nonlocal extra_writes, copy_count
        token = f'{component}:{tick}:{node}'
        row = dict(token=token, component=component, tick=tick, node=node, **identity)
        live[token] = row; event('array', **row); copy_count += 1
        if component != 'belief_context': extra_writes += identity['bytes']
        return token

    def release(token): event('weak_release', **live.pop(token))

    def phase(name, tick, node=None, transient=0, *, q=False, score=False, prediction=False):
        nonlocal peak
        base = dict(current_q_row=288*int(q), receiver_prediction=170*int(prediction),
                    pending_feedback_payload=0, retained_score_packets=46*int(score))
        count = sum(row['bytes'] for row in live.values())
        total = sum(base.values())+count+transient; peak = max(peak, total)
        event('phase', phase=name, tick=tick, node=node, live_tokens=list(live),
              caller_array_bytes=count, runtime_components=base, transient_bytes=transient,
              known_coexisting_bytes=total)

    def packet(operation, payload, kind, tick, node=None):
        event('packet', operation=operation, kind=kind, tick=tick, node=node,
              bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())

    def prediction(operation, tick):
        event('prediction', operation=operation, tick=tick, payloads=predicted)

    def infer(kind, tick, node):
        entry = next(kernel_calls, None)
        if entry is None or entry[1] != dict(kind=kind, tick=tick, node=node):
            raise ValueError('ownership actual kernel order differs')
        call = entry[0]
        phase(kind, tick, node, call['bridge_buffers']['peak_payload_bytes'], q=True)
        return call

    for frame in frames:
        tick = frame['tick']
        if pending is not None:
            generation, _, *current_codes = struct.unpack('<IB10B', pending)
            packet('audit_transfer', pending, 'feedback', generation)
            pending = None
        context_tokens = []
        if context_mode:
            for node in range(9):
                context_tokens.append(array('belief_context', tick, node,
                                            _identity(np.asarray(current_codes, dtype=np.uint8))))
        sent = iter(frame['scores'])
        for node, action in enumerate(frame['actions']):
            if not action['active']: continue
            cheap = infer('affine', tick, node) if action['cheap'] else None
            if gate_mode:
                synthetic = (array('local_exit_context', tick, node,
                                   _identity(np.full(10, 128, dtype=np.uint8))) if mode == 'LOCAL_EXIT' else None)
                phase('gate', tick, node, 95, q=True)
                if synthetic is not None: release(synthetic)
            if action['full']:
                full = infer('mlp', tick, node)
                cached_output[node] = dict(dtype='int32', shape=[10], bytes=40, sha256=full['output_sha256'])
            elif mode == 'LOCAL_CACHE':
                token = array('cache_output_copy', tick, node, cached_output[node])
                phase('cache_hit', tick, node, q=True); release(token)
                continue
            payload_hex = next(sent, None)
            if payload_hex is None: raise ValueError('ownership score packet is missing')
            payload = bytes.fromhex(payload_hex)
            phase('encode_score', tick, node, 86, q=True)
            packet('acquire', payload, 'score', tick, node)
            phase('receiver_ingest', tick, node, 40, q=True, score=True)
            packet('audit_transfer', payload, 'score', tick, node)
            source_tick, source_node, branch, *scores = struct.unpack('<IBB10i', payload)
            if (source_tick, source_node) != (tick, node): raise ValueError('ownership source score differs')
            cache[node] = (scores, branch)
        if next(sent, None) is not None: raise ValueError('ownership has extra scores')
        if tick in fusions:
            phase('receiver_fuse', tick, transient=fusions[tick]['peak_payload_bytes'])
            active = fusions[tick]['active_nodes']
            scales = np.asarray(execution['wire']['receiver_branch_scales_f64'], dtype=np.float64)
            values = np.asarray([cache[n][0] for n in active], dtype=np.int32).astype(np.float64)
            branches = np.asarray([cache[n][1] for n in active], dtype=np.uint8)
            mean = (values*scales[branches, None]).mean(axis=0)
            exp = np.exp(mean-mean.max()); probabilities = exp/exp.sum()
            predicted = dict(mean_logits=_identity(mean), probabilities=_identity(probabilities),
                             probability_codes=_identity(np.asarray(frame['probability_codes'], dtype=np.uint8)))
            prediction('acquire', tick)
        if frame['feedback'] is not None:
            pending = bytes.fromhex(frame['feedback'])
            phase('encode_feedback', tick, transient=15, prediction=True)
            packet('acquire', pending, 'feedback', tick)
        for token in reversed(context_tokens): release(token)
        if not held_mode or tick == 80:
            prediction('audit_transfer', tick)
    if pending is not None:
        generation = struct.unpack('<I', pending[:4])[0]
        packet('audit_transfer', pending, 'feedback', generation)
    if next(kernel_calls, None) is not None or live:
        raise ValueError('ownership kernel/caller inventory differs')
    caller = dict(schema='autorole.gas-caller-ownership.v1', mode=mode,
                  input_feature_sha256=raw['input_feature_sha256'], events=events,
                  known_coexisting_payload_peak_bytes=peak, end_live_arrays=0,
                  end_production_packets=0, end_production_predictions=0,
                  scope='weak releases of named caller NumPy copies; explicit packet/prediction production-to-audit transfers; phase-local coexisting known payloads',
                  excludes='audit retention, caller L1 scratch, validation, parser, unobserved temporaries, allocator and physical RAM')
    if not _same(record['caller'], caller):
        raise ValueError('ownership caller copy/hash/phase/transfer/release record does not replay')
    return deepcopy(record), dict(initialization=initialization, caller_copy_count=copy_count,
        additional_caller_copy_write_bytes=extra_writes,
        additional_payload_traffic_bytes=initialization['additional_initialization_traffic_bytes']+extra_writes,
        known_coexisting_caller_payload_peak_bytes=peak,
        scope='named actual initialization and caller copies/transfers; legacy writes/capacity and receiver outputs not charged twice',
        missing=['nullable clock representation', 'host validation and scale-adapter scratch',
                 'caller L1 scratch', 'deployed parser representation and remaining source/audit reconciliation'])


__all__ = ['validate_ownership']
