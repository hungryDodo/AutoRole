#!/usr/bin/env python3
"""Frozen, train-only paid acquisition-value probe with held-block replay."""
from __future__ import annotations

import argparse
import gzip
import json
import resource
import time

import numpy as np

import audit_sensorscope_metadata as resources
import casas_lease_io as io
import run_casas_common_receiver as metrics
from autorole.data.casas_context import receiver_features
from autorole.data.casas_lease_learning import select_outer_pair, fit_utility, choose_modes
from autorole.data.casas_paid_lease import LeaseNetwork
from autorole.data.casas_wire import build_history
from autorole.models.soft_code import fit_soft, predict_proba
from autorole.utils.provenance import file_evidence, write_exclusive_json


def req(ok, message):
    if not ok:
        raise ValueError(message)


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def read_npz(name, filename):
    with np.load(io.BASE/name/filename, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def stage_name(stage, fold=None, day=None, policy=None):
    return stage + (f'_f{fold}' if fold is not None else '') + (f'_d{day}' if day is not None else '') + ('_'+policy if policy else '')


def model(fold, kind, bindings):
    name = stage_name('fit_'+kind, fold)
    report = io.prior(name, bindings)
    if kind == 'task':
        req(report['success'] and report['gap_upper_bound'] <= 1e-6, 'uncertified outer-training task decoder')
    else:
        req(report['normal_equation_relative_residual'] <= 1e-8, 'uncertified utility coefficients')
    return json.loads((io.BASE/name/'model.json').read_text())


def prepare(cfg, out, bindings, fold):
    on, off, y, scored = io.load_source(cfg, bindings)
    ticks = np.flatnonzero(scored)
    codes = np.zeros((len(ticks), 31), np.uint8)
    for day in io.days(fold):
        lo, hi = day*8640, (day+1)*8640
        h = build_history(on[lo:hi], off[lo:hi])
        rows = np.flatnonzero((ticks >= lo) & (ticks < hi))
        def bucket(a):
            return np.where(a == 0, 0, np.where(a <= 5, 1, np.where(a <= 29, 2, 3)))
        codes[rows] = (bucket(h['age_on'][ticks[rows]-lo]) | (bucket(h['age_off'][ticks[rows]-lo]) << 2)).astype(np.uint8)
    selected = select_outer_pair(codes, y[scored], ticks, fold)
    keep = {k: selected[k] for k in ('pairs', 'held_nll', 'pooled_NLL', 'train_masks', 'held_masks')}
    train = np.isin(ticks // 8640, io.days(fold))
    np.savez_compressed(out/'selection.npz', **keep, codes=codes[train], target_ids_private=y[scored][train], scene_ticks=ticks[train])
    return {'fold': fold, 'train_days': io.days(fold), 'held_days': io.days(fold, held=True),
            'selected_pair': selected['selected_pair'].tolist(), 'winner_index': selected['winner_index'],
            'selection_NLL_nats_per_onset': float(selected['pooled_NLL'][selected['winner_index']]),
            'training_onsets': int(train.sum()), 'pairs': 465, 'inner_day_folds': 5,
            'held_labels_used_for_choice': False, 'assessment_opened': False,
            'selection_scope': 'nested five-day selection score, not unbiased performance or best-static claim'}


def stream(cfg, out, bindings, fold, day, policy):
    req(day in io.days(fold) and policy in io.POLICIES, 'training stream roster')
    pair = io.pair(fold, bindings)
    on, off, y, scored = io.load_source(cfg, bindings)
    lo, hi = day*8640, (day+1)*8640
    return io.write_trace(out, io.network(pair, day, policy), on[lo:hi], off[lo:hi], y[lo:hi], scored[lo:hi], policy)


def fit_task(cfg, out, bindings, fold):
    io.pair(fold, bindings)
    xs, ys = [], []
    for policy in io.POLICIES:
        for day in io.days(fold):
            name = stage_name('stream', fold, day, policy)
            io.prior(name, bindings)
            rows = read_npz(name, 'rows.npz')
            req(np.all(rows['scene_ticks'] // 8640 == day) and rows['features'].shape[1] == 806, 'training feature roster')
            xs.append(rows['features']); ys.append(rows['target_ids_private'])
    x, y = np.concatenate(xs), np.concatenate(ys)
    counts = np.bincount(y, minlength=11)
    head = fit_soft(x, np.eye(11)[y], 1. / counts[y], **cfg['task_decoder']['optimizer'])
    write_exclusive_json(out/'model.json', plain(head))
    req(head['success'] and head['gap_upper_bound'] <= 1e-6, 'fixed task decoder fit failed; no polish')
    return {'fold': fold, 'success': head['success'], 'gap_upper_bound': head['gap_upper_bound'],
            'rows': len(x), 'class_counts': counts.tolist(), 'unique_onsets': len(y)//5,
            'rows_are_correlated_control_copies': True, 'held_labels_used': False, 'cost': head['cost']}


def utility(cfg, out, bindings, fold, day):
    req(day in io.days(fold), 'utility targets restricted to outer-training days')
    pair, head = io.pair(fold, bindings), model(fold, 'task', bindings)
    on, off, y, scored = io.load_source(cfg, bindings)
    lo, hi = day*8640, (day+1)*8640
    anchor = LeaseNetwork(pair, lo)
    x, losses, onset_counts, branch_features, branch_ticks, wires, work = [], [], [], [], [], [], []
    for boundary in range(lo, hi, 30):
        req(anchor.next_tick == boundary and anchor.boundary, 'anchor boundary before source')
        x.append(receiver_features(anchor.snapshot())[0])
        lease_losses, branches = [], []
        onset_counts.append(int(scored[boundary:boundary+30].sum()))
        for mode in (0, 1):
            fork = anchor.clone()
            features, ticks, jobs, controls, costs = [], [], [], [], []
            for t in range(boundary, boundary+30):
                result = fork.step(on[t], off[t], **({'mode': mode} if t == boundary else {}))
                jobs.extend([[*j[:9], j[9].hex(), *j[10:]] for j in result['jobs']])
                controls.append(result['control'].hex()); costs.append(result['costs'])
                if scored[t]:
                    features.append(receiver_features(result['observation'])[0]); ticks.append(t)
            feature = np.asarray(features, np.float64).reshape(-1, 806)
            probability = predict_proba(head, feature) if len(feature) else np.empty((0, 11))
            labels = y[np.asarray(ticks, np.int64)]
            lease_losses.append(float(-np.log(probability[np.arange(len(ticks)), labels]).sum()))
            branches.append(fork)
            branch_features.extend(feature); branch_ticks.extend((t, mode) for t in ticks)
            wires.append({'boundary': boundary, 'mode': mode, 'jobs': jobs, 'controls': controls})
            work.append({'boundary': boundary, 'mode': mode,
                         **{k: sum(c[k] for c in costs) for k in costs[0]}})
        losses.append(lease_losses)
        anchor = branches[0]  # continue the actual cyclic branch, not an edited feature vector
    losses = np.asarray(losses, np.float64)
    np.savez_compressed(out/'targets.npz', features=np.asarray(x), losses_cyclic=losses[:, 0],
                        losses_static=losses[:, 1], target_cyclic_minus_static=losses[:, 0]-losses[:, 1],
                        scene_ticks=np.arange(lo, hi, 30, dtype=np.int64), onset_counts=np.asarray(onset_counts, np.int64))
    np.savez_compressed(out/'branch_rows.npz', features=np.asarray(branch_features, np.float64).reshape(-1, 806),
                        scene_ticks_and_mode=np.asarray(branch_ticks, np.int64).reshape(-1, 2))
    (out/'branch_wire.json.gz').write_bytes(gzip.compress(json.dumps(wires, separators=(',', ':')).encode(), mtime=0))
    write_exclusive_json(out/'branch_costs.json', work)
    return {'fold': fold, 'day': day, 'leases': len(x), 'onsets': int(sum(onset_counts)),
            'empty_target_leases': int(np.count_nonzero(np.asarray(onset_counts) == 0)),
            'actual_fork_ticks': 2*8640, 'anchor_scope': 'cyclic paid-history conditional training targets only',
            'held_labels_used': False, 'task_model_outer_training_only': True}


def fit_predictor(cfg, out, bindings, fold):
    xs, ys = [], []
    for day in io.days(fold):
        name = stage_name('utility', fold, day)
        io.prior(name, bindings)
        data = read_npz(name, 'targets.npz')
        req(np.all(data['scene_ticks']//8640 == day), 'utility training-day roster')
        xs.append(data['features']); ys.append(data['target_cyclic_minus_static'])
    fitted = fit_utility(np.concatenate(xs), np.concatenate(ys))
    write_exclusive_json(out/'model.json', plain(fitted))
    return {'fold': fold, 'rows': sum(map(len, ys)), 'held_labels_used': False,
            'normal_equation_relative_residual': fitted['normal_residual_relative_inf'],
            'scope': 'fixed ridge1 loss-sum prediction; not in-sample task-value evidence'}


def evaluate(cfg, out, bindings, fold, day, policy):
    req(day in io.days(fold, held=True) and policy in (*io.POLICIES, 'learned'), 'held policy roster')
    pair, head = io.pair(fold, bindings), model(fold, 'task', bindings)
    utility_model = model(fold, 'utility', bindings) if policy == 'learned' else None
    on, off, y, scored = io.load_source(cfg, bindings)
    lo, hi = day*8640, (day+1)*8640
    network = LeaseNetwork(pair, lo) if policy == 'learned' else io.network(pair, day, policy)
    result = io.write_trace(out, network, on[lo:hi], off[lo:hi], y[lo:hi], scored[lo:hi], policy, utility_model)
    with np.load(out/'rows.npz', allow_pickle=False) as data:
        p = predict_proba(head, data['features'])
        labels = data['target_ids_private'].copy()
    np.savez_compressed(out/'probabilities.npz', probabilities=p, target_ids_private=labels)
    return {**result, 'fold': fold, 'day': day, 'policy': policy, 'metrics': metrics.metrics(labels, p),
            'closed_loop_own_paid_receiver_history': policy == 'learned',
            'all_tick_task_MACs_are_logical_proxy_not_executed_inference': True}


def summarize(cfg, out, bindings):
    table, by_policy = [], {}
    policies = (*io.POLICIES, 'learned')
    for policy in policies:
        rows, ps, ys = [], [], []
        for fold in (0, 1):
            for day in io.days(fold, held=True):
                name = stage_name('evaluate', fold, day, policy)
                report = io.prior(name, bindings); rows.append(report)
                p = read_npz(name, 'probabilities.npz')
                ps.append(p['probabilities']); ys.append(p['target_ids_private'])
        y, p = np.concatenate(ys), np.concatenate(ps)
        req(len(y) == 350, 'all held training onsets once per policy')
        cost = {k: sum(row['costs'][k] for row in rows) for k in rows[0]['costs']}
        quality = metrics.metrics(y, p)
        state_ok=all(row['analytical_host_state_bytes'] <= 247 for row in rows)
        by_policy[policy] = {'metrics': quality, 'costs': cost, 'state_ok': state_ok}
        table.append({'policy': policy, 'macroF1': quality['macroF1'], 'NLL_nats_per_onset': quality['NLL_nats_per_onset'],
                      **{k: cost[k] for k in ('TX_bytes', 'RX_bytes', 'control_TX_bytes', 'control_RX_bytes', 'slot_tests', 'B12_overflows')},
                      'source': 'corresponding evaluate_f*_d*_'+policy+'/result.json', 'source_fields': 'metrics.*,costs.*',
                      'units': 'unitless,nats/onset,bytes,slot-tests,ticks'})
    learned = by_policy['learned']
    contrasts = {policy: {'NLL_gain_nats_per_onset': row['metrics']['NLL_nats_per_onset']-learned['metrics']['NLL_nats_per_onset'],
                          'macroF1_change': learned['metrics']['macroF1']-row['metrics']['macroF1'],
                          'TX_change_bytes': learned['costs']['TX_bytes']-row['costs']['TX_bytes'],
                          'RX_change_bytes': learned['costs']['RX_bytes']-row['costs']['RX_bytes']}
                 for policy, row in by_policy.items() if policy != 'learned'}
    effect = min(contrasts[p]['NLL_gain_nats_per_onset'] for p in io.POLICIES[:3])
    cap_fields = ('B12_overflows', 'individual_recipient_B12_overflows', 'aggregate_RX_cap_overflows')
    caps = all(by_policy[p]['costs'][k] == 0 for p in (*io.POLICIES[:3], 'learned') for k in cap_fields)
    result = {'table': table, 'contrasts': contrasts, 'effect_nats_per_onset': effect,
              'resource_cap_gate': caps and all(v['state_ok'] for v in by_policy.values()),
              'numerical_predictability_gate': bool(caps and effect > 0 and all(v['state_ok'] for v in by_policy.values())),
              'primary_predictability_gate': None,
              'primary_gate_status': 'pending_independent_information_state_and_cost_replay',
              'controller_costs': {p: {'task_model_scaler_bytes_float64':83912,
                                      'utility_model_scaler_bytes_float64':19352 if p=='learned' else 0,
                                      **{k: by_policy[p]['costs'][k] for k in ('utility_decision_calls','utility_prediction_MACs','utility_scaler_subtractions','utility_scaler_divisions','utility_bias_adds','utility_comparisons','logical_task_readout_MACs')}} for p in policies},
              'independent_verification_pending': True,
              'resource_envelope': 'NEW aggregate RX186B control ticks; does not satisfy original aggregate RX12 cap',
              'interpretation': 'two consumed blocks; conditional scheduler probe, no role/int8/fresh-confirmation/fullGoal admission'}
    write_exclusive_json(out/'summary.json', plain(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'stream', 'fit_task', 'utility', 'fit_utility', 'evaluate', 'summarize'))
    parser.add_argument('--fold', type=int, choices=(0, 1))
    parser.add_argument('--day', type=int, choices=range(10))
    parser.add_argument('--policy', choices=(*io.POLICIES, 'learned'))
    args = parser.parse_args()
    req((args.stage != 'summarize') == (args.fold is not None), 'fold arguments')
    req((args.stage in ('stream', 'utility', 'evaluate')) == (args.day is not None), 'day arguments')
    req((args.stage in ('stream', 'evaluate')) == (args.policy is not None), 'policy arguments')
    resources.establish_resources(); gate = resources.resource_gate()
    cfg, provenance = io.cfgload()
    name = stage_name(args.stage, args.fold, args.day, args.policy)
    out = io.BASE/name
    req(not out.exists(), 'append-only stage already exists')
    out.mkdir(parents=True)
    bindings = []
    io.qualification(bindings)
    report = {'schema': 'autorole.casas.paid-lease-result.v1', 'stage': name, 'complete': False,
              'resources': gate, 'provenance': provenance, 'input_bindings': bindings}
    started = time.monotonic()
    try:
        if args.stage == 'prepare': result = prepare(cfg, out, bindings, args.fold)
        elif args.stage == 'stream': result = stream(cfg, out, bindings, args.fold, args.day, args.policy)
        elif args.stage == 'fit_task': result = fit_task(cfg, out, bindings, args.fold)
        elif args.stage == 'utility': result = utility(cfg, out, bindings, args.fold, args.day)
        elif args.stage == 'fit_utility': result = fit_predictor(cfg, out, bindings, args.fold)
        elif args.stage == 'evaluate': result = evaluate(cfg, out, bindings, args.fold, args.day, args.policy)
        else: result = summarize(cfg, out, bindings)
        report.update(result, complete=True)
    except Exception as error:
        report['terminal_error'] = type(error).__name__+': '+str(error)
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p, purpose='paid lease artifact') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds'] > 25:
        report.update(complete=False, terminal_error='StageBudgetExceeded')
    req(len(json.dumps(plain(report)))+sum(p.stat().st_size for p in out.iterdir()) <= 8 << 20, 'stage artifact cap')
    write_exclusive_json(out/'result.json', plain(report))
    print(json.dumps({k: report.get(k) for k in ('stage', 'complete', 'terminal_error', 'primary_predictability_gate')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
