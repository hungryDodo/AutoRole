"""Independent deterministic fork replay for paid-lease utility target stages."""
from __future__ import annotations
import gzip
import json
import numpy as np
import casas_lease_io as io
import replay_casas_paid_lease as source
import replay_casas_local_observations as projection
from autorole.utils.provenance import file_evidence

N, W, C = 31, 30, 11


def req(value, message):
    if not value:
        raise ValueError(message)


def _npz(path, bindings, purpose):
    bindings.append(file_evidence(path, purpose=purpose))
    with np.load(path, allow_pickle=False) as value:
        return {key: value[key].copy() for key in value.files}


def _manual_probability(model, features):
    mean, std, theta = (np.asarray(model[key], np.float64) for key in ('mean', 'std', 'theta'))
    design = np.c_[np.clip((features-mean)/std, -6., 6.)/6., np.ones(len(features))]
    return np.exp(source.logp(design @ theta))


def _jobs(ref, on, off, local, mode, paid):
    """RefState independently emits the complete C-compatible 13-field jobs."""
    raw, _, _ = ref.step(on[local], off[local], mode, paid)
    return [tuple(job) for job in raw]


def _wire_jobs(value):
    return [tuple([*job[:9], bytes.fromhex(job[9]), *job[10:]]) for job in value]


def replay_utility(a, bindings):
    """Replay one outer-training utility day from tick zero and retained source only."""
    req(a.fold in (0, 1) and a.day in io.days(a.fold), 'outer-training utility day')
    cfg, _ = io.cfgload(); producer = 'utility_f%d_d%d' % (a.fold, a.day)
    report = io.prior(producer, bindings); pair = io.pair(a.fold, bindings)
    io.prior('fit_task_f%d' % a.fold, bindings)
    on, off, y, scored = io.load_source(cfg, bindings); lo, hi = a.day*8640, (a.day+1)*8640
    on, off, y, scored = on[lo:hi], off[lo:hi], y[lo:hi], scored[lo:hi]
    target = _npz(io.BASE/producer/'targets.npz', bindings, 'retained utility targets')
    rows = _npz(io.BASE/producer/'branch_rows.npz', bindings, 'retained branch rows')
    wire_path = io.BASE/producer/'branch_wire.json.gz'; cost_path = io.BASE/producer/'branch_costs.json'
    bindings.extend((file_evidence(wire_path, purpose='retained fork jobs/control'), file_evidence(cost_path, purpose='retained fork costs')))
    wire = json.loads(gzip.decompress(wire_path.read_bytes())); costs = json.loads(cost_path.read_text())
    model_path = io.BASE/('fit_task_f%d' % a.fold)/'model.json'; bindings.append(file_evidence(model_path, purpose='frozen outer task decoder'))
    model = json.loads(model_path.read_text())
    anchor = source.RefState(lo, pair); features=[]; losses=[]; onset_counts=[]; branch_features=[]; branch_ticks=[]; cursor=0
    for boundary in range(0, 8640, 30):
        before = projection.receiver_features(anchor.snapshot())[0]; features.append(before)
        branches=[]; lease_losses=[]; onset_counts.append(int(scored[boundary:boundary+30].sum()))
        for mode in (0, 1):
            fork = anchor.clone(); observed=[]; ticks=[]; saved_wire=wire[cursor]; saved_cost=costs[cursor]; cursor += 1
            req(saved_wire['boundary'] == lo+boundary and saved_wire['mode'] == mode and saved_cost['boundary'] == lo+boundary and saved_cost['mode'] == mode, 'branch order')
            jobs_all=[]; controls=[]; cost_total={}
            for local in range(boundary, boundary+30):
                paid = local == boundary; expected = _jobs(fork, on, off, local, mode, True)
                control = fork.last_control; req(control == ((31 | ((lo+local) << 5) | (mode << 37)).to_bytes(6, 'little') if paid else b''), 'control bytes')
                jobs_all.extend(expected); controls.append(control)
                for key,value in fork.last_costs.items(): cost_total[key] = cost_total.get(key, 0) + value
                if scored[local]:
                    observed.append(projection.receiver_features(fork.snapshot())[0]); ticks.append(lo+local)
            req(jobs_all == _wire_jobs(saved_wire['jobs']) and [value.hex() for value in controls] == saved_wire['controls'], 'branch wire')
            req({'boundary': lo+boundary, 'mode': mode, **cost_total} == saved_cost, 'branch costs')
            feature = np.asarray(observed, np.float64).reshape(-1, 806); probability = _manual_probability(model, feature) if len(feature) else np.empty((0, C))
            labels = y[np.asarray(ticks, np.int64)-lo]; lease_losses.append(float(-np.log(probability[np.arange(len(labels)), labels]).sum()))
            branch_features.extend(feature); branch_ticks.extend((tick, mode) for tick in ticks); branches.append(fork)
        losses.append(lease_losses); anchor = branches[0]
    req(cursor == len(wire) == len(costs), 'all retained fork branches')
    losses = np.asarray(losses, np.float64); features = np.asarray(features, np.float64)
    for key, value in {'features':features, 'losses_cyclic':losses[:,0], 'losses_static':losses[:,1],
                       'target_cyclic_minus_static':losses[:,0]-losses[:,1],
                       'scene_ticks':np.arange(lo,hi,30,dtype=np.int64), 'onset_counts':np.asarray(onset_counts,np.int64)}.items():
        req(key in target and np.allclose(target[key], value, rtol=2e-12, atol=2e-13), 'target '+key)
    req(np.allclose(rows['features'], np.asarray(branch_features).reshape(-1,806), rtol=2e-12, atol=2e-13) and np.array_equal(rows['scene_ticks_and_mode'], np.asarray(branch_ticks,np.int64).reshape(-1,2)), 'branch rows')
    return {'all_actual_forks_inputs_targets_wire_costs_exact': True,
            'leases': len(features), 'onsets': int(sum(onset_counts)), 'empty_target_leases': int(np.count_nonzero(np.asarray(onset_counts)==0)),
            'source_scope': 'reconstructed tick-zero day-reset cyclic anchor; no retained anchor snapshot required'}


__all__ = ['replay_utility']
