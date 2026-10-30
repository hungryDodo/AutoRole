"""Causal hourly replay and train-only shared regression for a FIT pilot.

This is an ideal application-level receipt simulation. Source times do not
establish native arrival times. Cost counters describe typed logical work.
"""
from __future__ import annotations

import struct
import numpy as np

from autorole.models.int8_affine import export_affine, forward_affine

FITTED = ('OWN5', 'CURRENT_PEER', 'DELAYED_PEER')
ARMS = FITTED + ('PERSISTENCE', 'DIURNAL_ONLY', 'OWN5_NO_REPORT')
COSTS = ('sensing_attempts', 'canonical_rounds', 'own_ring_writes',
         'anchor_writes', 'encoder_subtractions', 'encoder_round_divisions',
         'encoder_clip_comparisons', 'curve_lookups', 'packet_sends',
         'packet_receipts', 'payload_bytes_sent', 'payload_bytes_received',
         'peer_cache_writes', 'feature_reads', 'integer_MACs', 'rescale_products',
         'rescale_round_divisions', 'output_additions', 'readiness_checks',
         'packet_validity_checks', 'state_serialized_bytes')


def quantize_residual(millic):
    """Integer signed ties-to-even division and clipping; return codes/counts."""
    x = np.asarray(millic, dtype=np.int64)
    q, r = np.divmod(np.abs(x), 100)
    q += (r > 50) | ((r == 50) & (q % 2 == 1))
    q *= np.sign(x)
    clipped = (q < -127) | (q > 127)
    return np.clip(q, -127, 127).astype(np.int8), clipped


def clock_curve(values, observed, start_hour=0):
    """Adjacent observed differences, equal weighting of supported node means."""
    delta = values[1:] - values[:-1]
    valid = observed[1:] & observed[:-1]
    hours = (np.arange(len(values)-1) + start_hour) % 24
    curve, support = [], []
    for hour in range(24):
        select = valid & (hours[:, None] == hour)
        count = select.sum(axis=0)
        means = np.divide(np.where(select, delta, 0).sum(axis=0), count,
                          out=np.zeros(values.shape[1]), where=count > 0)
        if not np.any(count):
            raise ValueError('unsupported training clock hour')
        curve.append(float(means[count > 0].mean()))
        support.append(count.tolist())
    curve = np.asarray(curve)
    raw_codes = np.rint(curve * 100).astype(np.int64)
    return dict(float=curve.tolist(), codes=np.clip(raw_codes, -127, 127).astype(int).tolist(),
                clipped=int(np.sum(np.abs(raw_codes) > 127)), support=support)


def replay(values, observed, route, curve, models=None, start_hour=0):
    """Use only each tick's own observations and the explicitly received packet.

    Future observations affect only the evaluator function below. All clocks,
    including cold starts, missing inputs and unscored rows, execute and pay.
    FP own inputs use raw reports; peers use the actual int8 payload.
    """
    values = np.asarray(values, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    if values.shape != observed.shape or values.ndim != 2:
        raise ValueError('expected hourly by node arrays')
    H, N = values.shape
    route = np.asarray(route, dtype=np.int64)
    if route.shape != (N,) or np.any(route < 0) or np.any(route >= N) or np.any(route == np.arange(N)):
        raise ValueError('invalid fixed route')
    if not np.all(np.isfinite(values[observed])):
        raise ValueError('observed values must be finite')
    curve_fp = np.asarray(curve['float'],dtype=np.float64)
    curve_codes = np.asarray(curve['codes'])
    if (curve_fp.shape != (24,) or curve_codes.shape != (24,)
            or not np.isfinite(curve_fp).all() or curve_codes.dtype.kind not in 'iu'
            or np.any(curve_codes < -127) or np.any(curve_codes > 127)):
        raise ValueError('24 finite clock increments and signed int8 codes required')
    curve_q = curve_codes.astype(np.int64)
    codes = np.zeros((H, N, 3, 5), dtype=np.int8)
    features = np.zeros((H, N, 3, 5), dtype=np.float64)
    ready = np.zeros((H, N), dtype=bool)
    peer_valid = np.zeros((H, N, 2), dtype=bool)
    packets = np.zeros((H, N, 8), dtype=np.uint8)
    pred = np.full((H, N, len(ARMS)), np.nan)
    shadow = pred.copy()
    accum = np.zeros((H, N, 3), dtype=np.int64)
    residual_predictions = accum.copy()
    cost = np.zeros((H, N, len(ARMS), len(COSTS)), dtype=np.int64)
    feature_clips = np.zeros((H, N, 3), dtype=np.int64)
    sender_clips = np.zeros((H, N), dtype=bool)
    state = np.zeros((H, N, 56), dtype=np.uint8)
    local_state = np.zeros((H, N, 40), dtype=np.uint8)
    history = np.zeros((6, N), dtype=np.int64)
    history_fp = np.zeros((6, N)); mask = np.zeros((6, N), dtype=bool)
    last = np.zeros(N, dtype=np.int64); last_fp = np.zeros(N); has = np.zeros(N, dtype=bool)
    cache = np.zeros((N, 2, 8), dtype=np.uint8)
    previous_valid = np.zeros(N, dtype=bool)
    previous_codes = np.zeros(N, dtype=np.int8)
    ledger_index = {name:i for i,name in enumerate(COSTS)}
    for t in range(H):
        pointer = t % 6; prev = (t-1) % 6
        valid = observed[t]
        previous = history[prev].copy(); previous_mask = mask[prev].copy()
        raw = np.where(valid, values[t], 0)
        milli_float = np.rint(raw * 1000)
        if np.any(np.abs(milli_float) > np.iinfo(np.int32).max):
            raise ValueError('canonical input exceeds int32')
        milli = milli_float.astype(np.int64)
        history[pointer] = milli; history_fp[pointer] = raw; mask[pointer] = valid
        last[valid] = milli[valid]; last_fp[valid] = raw[valid]; has |= valid
        origin_hour = (start_hour+t) % 24
        difference_hour = (origin_hour-1) % 24
        sender_valid = valid & previous_mask & (t > 0)
        send_codes = np.zeros(N, dtype=np.int8)
        send_codes[sender_valid], sender_clips[t, sender_valid] = quantize_residual(
            milli[sender_valid] - previous[sender_valid] - 10*curve_q[difference_hour])
        for n in range(N):
            packets[t,n] = np.frombuffer(struct.pack('<HIbB',n,t,int(send_codes[n]),int(sender_valid[n])),dtype=np.uint8)
        # All matched arms receive the same frame from the fixed sender.
        cache[:,1] = cache[:,0]; cache[:,0] = packets[t,route]
        received_valid = sender_valid[route]; received_code = send_codes[route]
        peer_valid[t,:,0] = received_valid; peer_valid[t,:,1] = previous_valid
        ready[t] = mask.all(axis=0) & (t >= 5)
        ids = np.flatnonzero(ready[t])
        if len(ids):
            positions = np.asarray([(t-5+i)%6 for i in range(6)])
            order = history[positions][:,ids]
            order_fp = history_fp[positions][:,ids]
            hours = (start_hour + np.arange(t-5,t)) % 24
            residual = np.diff(order,axis=0) - 10*curve_q[hours,None]
            own_codes, clipped = quantize_residual(residual)
            own_fp = np.diff(order_fp,axis=0)-curve_fp[hours,None]
            codes[t,ids,0] = own_codes.T
            codes[t,ids,1,:4] = own_codes[1:].T
            codes[t,ids,2,:4] = own_codes[1:].T
            codes[t,ids,1,4] = np.where(received_valid[ids],received_code[ids],0)
            codes[t,ids,2,4] = np.where(previous_valid[ids],previous_codes[ids],0)
            features[t,ids,0] = own_fp.T
            features[t,ids,1,:4] = own_fp[1:].T
            features[t,ids,2,:4] = own_fp[1:].T
            features[t,ids,1,4] = codes[t,ids,1,4]*0.1
            features[t,ids,2,4] = codes[t,ids,2,4]*0.1
            feature_clips[t,ids,0] = clipped.sum(axis=0)
            feature_clips[t,ids,1:] = clipped[1:].sum(axis=0)[:,None]
        # Prediction fallback is last observed anchor, including missing ticks.
        pred[t,has,:] = last[has,None]/1000
        shadow[t,has,:] = last_fp[has,None]
        pred[t,valid,4] = (milli[valid]+10*curve_q[origin_hour])/1000
        shadow[t,valid,4] = raw[valid]+curve_fp[origin_hour]
        if models is not None and len(ids):
            for a,name in enumerate(FITTED):
                model = models[name]; q = codes[t,ids,a]
                residual_predictions[t,ids,a] = forward_affine(q, model['integer'])
                accum[t,ids,a] = q.astype(np.int64)@np.asarray(model['integer']['weights'],dtype=np.int64)+int(model['integer']['bias'])
                pred[t,ids,a] = (milli[ids]+10*curve_q[origin_hour]+residual_predictions[t,ids,a])/1000
                shadow[t,ids,a] = raw[ids]+curve_fp[origin_hour]+features[t,ids,a]@np.asarray(model['weights'])+model['bias']
            pred[t,:,5] = pred[t,:,0]; shadow[t,:,5] = shadow[t,:,0]
        previous_valid = received_valid.copy(); previous_codes = received_code.copy()
        # Typed serialized logical state; no FP shadow memory is charged as deployment.
        for n in range(N):
            own = b''.join(struct.pack('<iB',int(history[j,n]),int(mask[j,n])) for j in range(6))
            own += struct.pack('<iBBI',int(last[n]),int(has[n]),pointer,t)
            assert len(own)==40
            local_state[t,n] = np.frombuffer(own,dtype=np.uint8)
            state[t,n] = np.frombuffer(own+cache[n].tobytes(),dtype=np.uint8)
        for a,name in enumerate(ARMS):
            c = cost[t,:,a]
            def add(key, amount):c[:,ledger_index[key]] += amount
            matched = name != 'OWN5_NO_REPORT'
            fitted = a < 3 or a == 5
            own_feature_count = 5 if a in (0,5) else 4
            add('sensing_attempts',1); add('canonical_rounds',valid.astype(int))
            add('own_ring_writes',2); add('anchor_writes',valid.astype(int)*2)
            add('readiness_checks',6); add('state_serialized_bytes',56 if matched else 40)
            if matched:
                add('packet_sends',1); add('packet_receipts',1)
                add('payload_bytes_sent',8); add('payload_bytes_received',8)
                add('peer_cache_writes',2); add('packet_validity_checks',2)
                add('encoder_subtractions',sender_valid.astype(int)*2)
                add('encoder_round_divisions',sender_valid.astype(int))
                add('encoder_clip_comparisons',sender_valid.astype(int)*2)
                add('curve_lookups',sender_valid.astype(int))
            if fitted and models is not None:
                add('encoder_subtractions',ready[t].astype(int)*own_feature_count*2)
                add('encoder_round_divisions',ready[t].astype(int)*own_feature_count)
                add('encoder_clip_comparisons',ready[t].astype(int)*own_feature_count*2)
                add('curve_lookups',ready[t].astype(int)*(own_feature_count+1))
                add('feature_reads',ready[t].astype(int)*5)
                add('integer_MACs',ready[t].astype(int)*5)
                add('rescale_products',ready[t].astype(int))
                add('rescale_round_divisions',ready[t].astype(int))
                add('output_additions',ready[t].astype(int)*2)
            elif name == 'DIURNAL_ONLY':
                add('curve_lookups',valid.astype(int));add('output_additions',valid.astype(int))
    return dict(codes=codes,features=features,ready=ready,peer_valid=peer_valid,
                packets=packets,predictions=pred,shadow=shadow,accumulators=accum,
                residual_predictions=residual_predictions,costs=cost,
                feature_clips=feature_clips,sender_clips=sender_clips,
                state=state,local_state=local_state)


def scoring_masks(observed, trace):
    """The exact t+1 evaluator is separate from causal prediction and cost paths."""
    future = np.zeros_like(observed,dtype=bool);future[:-1] = observed[1:]
    own = trace['ready'] & future
    common = own & trace['peer_valid'].all(axis=2)
    return own,common


def fit_models(values, observed, trace, curve, start_hour=0):
    _, common = scoring_masks(observed,trace)
    counts = common.sum(axis=0)
    if np.any(counts < 128):
        raise ValueError('insufficient common training support: '+repr(counts.tolist()))
    t,n = np.nonzero(common)
    y = values[t+1,n]-values[t,n]-np.asarray(curve['float'])[(t+start_hour)%24]
    weights = 1/(values.shape[1]*counts[n])
    result = {}
    for a,name in enumerate(FITTED):
        x = trace['features'][t,n,a]
        design = np.column_stack((x,np.ones(len(x))))
        lhs = design.T@(design*weights[:,None])
        lhs += np.diag([0.001]*5+[0])
        rhs = design.T@(weights*y)
        theta = np.linalg.solve(lhs,rhs)
        result[name] = dict(weights=theta[:5].tolist(),bias=float(theta[5]),
                            integer=export_affine(theta[:5],float(theta[5])),
                            normal_equation_max_abs_residual=float(np.max(np.abs(lhs@theta-rhs))))
    return result,counts.tolist()


def metrics(values, observed, trace):
    own, common = scoring_masks(observed,trace)
    target = np.full_like(values,np.nan);target[:-1] = values[1:]
    report = dict(common_support=common.sum(axis=0).tolist(),own_support=own.sum(axis=0).tolist(),
                  arms={},fidelity={})
    for a,name in enumerate(ARMS):
        error = trace['predictions'][:,:,a]-target
        node = []
        for n in range(values.shape[1]):
            e = error[common[:,n],n]
            node.append(dict(count=len(e),RMSE_degC=float(np.sqrt(np.mean(e*e))) if len(e) else None,
                             MAE_degC=float(np.mean(np.abs(e))) if len(e) else None,
                             bias_degC=float(np.mean(e)) if len(e) else None))
        own_error = error[own]
        report['arms'][name] = dict(nodes=node,equal_node_RMSE_degC=float(np.mean([x['RMSE_degC'] for x in node])) if all(x['count'] for x in node) else None,
                own_coverage_RMSE_degC=float(np.sqrt(np.mean(own_error**2))) if len(own_error) else None,
                costs={k:int(v) for k,v in zip(COSTS,trace['costs'][:,:,a].sum(axis=(0,1)))},
                state_capacity_bytes_per_node=40 if name=='OWN5_NO_REPORT' else 56,
                route_initialization_bytes=0 if name=='OWN5_NO_REPORT' else values.shape[1]*2,
                # Matched persistence also provisions the curve to encode its
                # paid residual reports, despite its zero-parameter predictor.
                model_provision_bytes_per_node=41 if name in FITTED+('OWN5_NO_REPORT',) else 24)
        if name in FITTED:
            delta = (trace['predictions'][:,:,a]-trace['shadow'][:,:,a])[trace['ready']]
            max_abs = float(np.max(np.abs(delta))) if len(delta) else None
            # RMSE on supported exact-hour targets; fidelity maximum covers every own-ready origin.
            fp_error = (trace['shadow'][:,:,a]-target)[own]
            q_error = error[own]
            increase = float(np.sqrt(np.mean(q_error**2))-np.sqrt(np.mean(fp_error**2))) if len(q_error) else None
            report['fidelity'][name] = dict(own_ready_origins=int(trace['ready'].sum()),max_abs_prediction_difference_degC=max_abs,
                RMSE_increase_degC=increase,pass_guard=bool(max_abs is not None and max_abs<=0.1 and increase is not None and increase<=0.01),
                feature_clips=int(trace['feature_clips'][:,:,a].sum()))
    report['sender_clips']=int(trace['sender_clips'].sum())
    return report
