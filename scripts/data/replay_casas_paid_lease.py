#!/usr/bin/env python3
"""Independent source-time, paid-wire, and closed-loop lease replay."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import resource
import re
import time
from pathlib import Path

import numpy as np

import audit_sensorscope_metadata as resources
import casas_lease_io as io
import replay_casas_local_observations as projection
import run_casas_queue_ring as packed
from autorole.data.casas_wire import decode_raw
from autorole.utils.provenance import (committed_bytes, file_evidence,
                                      repository_state, verify_file_evidence, write_exclusive_json)

ROOT, BASE, N, W, C = io.ROOT, io.BASE, 31, 30, 11
SELF = Path(__file__).relative_to(ROOT).as_posix()


def req(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    return value


def logp(logits):
    z = logits-logits.max(axis=1, keepdims=True)
    return z-np.log(np.exp(z).sum(axis=1, keepdims=True))


def metric(y, p):
    pred = p.argmax(axis=1)
    cm = np.zeros((11, 11), np.int64)
    for actual, predicted in zip(y, pred): cm[int(actual), int(predicted)] += 1
    denominator = cm.sum(0)+cm.sum(1)
    f1 = np.divide(2*np.diag(cm), denominator, out=np.zeros(11), where=denominator > 0)
    return {'macroF1': float(f1.mean()), 'NLL_nats_per_onset': float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()),
            'confusion': cm.tolist(), 'onsets': len(y)}


def pname(stage, fold=None, day=None, policy=None):
    return stage+(f'_f{fold}' if fold is not None else '')+(f'_d{day}' if day is not None else '')+('_'+policy if policy else '')


def rname(stage, fold=None, day=None, policy=None):
    return 'replay_'+pname(stage, fold, day, policy)


def npz(name, filename, bindings):
    path = BASE/name/filename
    bindings.append(file_evidence(path, purpose='retained paid lease array'))
    with np.load(path, allow_pickle=False) as z: return {k: z[k].copy() for k in z.files}


class RefState:
    """Timestamp dictionaries and pending sets; no production ring implementation."""

    def __init__(self, offset, pair):
        self.offset, self.pair, self.t, self.mode = offset, tuple(pair), 0, 0
        self.pending = [set() for _ in range(N)]
        self.values = [dict() for _ in range(N)]
        self.knowledge = [dict() for _ in range(N)]
        self.exp = []

    def clone(self):
        other = self.__class__.__new__(self.__class__)
        other.offset, other.pair, other.t, other.mode = self.offset, self.pair, self.t, self.mode
        other.pending = [set(v) for v in self.pending]
        other.values = [v.copy() for v in self.values]
        other.knowledge = [v.copy() for v in self.knowledge]
        other.exp = self.exp.copy()
        return other

    def snapshot(self):
        out = {k: np.zeros((1, N), dtype) for k, dtype in (
            ('observed_on', np.uint16), ('observed_off', np.uint16), ('current_known', bool),
            ('history_age_on', np.uint8), ('history_age_off', np.uint8),
            ('history_rolling_on', np.uint32), ('history_rolling_off', np.uint32),
            ('history_known_fraction', np.float32), ('history_source_age', np.uint8))}
        out['history_age_on'][:] = out['history_age_off'][:] = W
        out['context_cache'] = np.full((1, N), 255, np.uint8)
        out['context_source_age'] = np.full((1, N), W, np.uint8)
        t = self.t-1
        for node, seen in enumerate(self.knowledge):
            if t in seen:
                out['current_known'][0, node] = True
                out['observed_on'][0, node], out['observed_off'][0, node] = seen[t]
            if self.t:
                out['history_known_fraction'][0, node] = np.float32(len(seen))/min(self.t, W)
            for index, key in enumerate(('on', 'off')):
                out['history_rolling_'+key][0, node] = sum(v[index] for v in seen.values())
                positive = [source for source, value in seen.items() if value[index] > 0]
                out['history_age_'+key][0, node] = t-max(positive) if positive else W
        return out

    def step(self, on, off, mode, paid):
        t, delivery = self.t, self.offset+self.t
        boundary = paid and t % 30 == 0
        if paid and not boundary: req(mode == self.mode, 'unpaid reference mode change')
        self.mode = int(mode)
        exp_start = len(self.exp)
        for node in range(N):
            old = t-W
            if old in self.pending[node]:
                self.exp.append((node, self.offset+old, *self.values[node][old], delivery))
                self.pending[node].remove(old)
            self.values[node].pop(old, None); self.knowledge[node].pop(old, None)
            if on[node] or off[node]:
                self.values[node][t] = (int(on[node]), int(off[node])); self.pending[node].add(t)
        queries = () if boundary else self.pair if mode else tuple(sorted(((2*delivery) % N, (2*delivery+1) % N)))
        jobs, scans, tx = [], 0, 0
        for node in queries:
            blob, tests = b'', 0
            if self.pending[node]:
                source = max(self.pending[node]); a, b = self.values[node][source]
                blob = packed.raw(node, self.offset+source, a, b)
                self.pending[node].remove(source); tests = t-source+1
                packet_node, wire_source, a, b = decode_raw(blob)
                req(packet_node == node and max(self.offset, delivery-29) <= wire_source <= delivery, 'reference wire source')
                self.knowledge[node][wire_source-self.offset] = (a, b)
            else:
                for source in range(max(0, t-W+1), t+1): self.knowledge[node].setdefault(source, (0, 0))
            values = self.values[node]
            ages = [t-max(s for s, v in values.items() if v[k] > 0) if any(v[k] > 0 for v in values.values()) else W for k in (0, 1)]
            sums = [sum(v[k] for v in values.values()) for k in (0, 1)]
            mask = sum(1 << (s % W) for s in self.pending[node])
            jobs.append((node, delivery, int(on[node]), int(off[node]), *ages, *sums, mask, blob, tests, 0, 0))
            scans += tests; tx += len(blob)
        self.last_control = ((31 | (delivery << 5) | (mode << 37)).to_bytes(6, 'little') if boundary else b'')
        control = len(self.last_control)
        self.last_costs = {'raw_TX_bytes': tx, 'control_TX_bytes': control, 'TX_bytes': tx+control,
            'raw_RX_bytes': tx, 'control_RX_bytes': N*control, 'RX_bytes': tx+N*control,
            'data_queries': len(queries), 'all_node_history_updates': N, 'slot_tests': scans,
            'expired_records': len(self.exp)-exp_start, 'B12_overflows': int(tx+control > 12),
            'individual_recipient_B12_overflows': int(max(tx, control) > 12),
            'aggregate_RX_cap_overflows': int(tx+N*control > (186 if boundary else 12))}
        self.t += 1
        return jobs, tx, scans

    def final_bytes(self):
        result = []
        for node, values in enumerate(self.values):
            on, off = values.get(self.t-1, (0, 0)); rings = [[0]*W, [0]*W]
            for source, pair in values.items():
                for k in (0, 1): rings[k][source % W] = pair[k]
            ages = [self.t-1-max(s for s, v in values.items() if v[k] > 0) if any(v[k] > 0 for v in values.values()) else W for k in (0, 1)]
            result.append({'on': on, 'off': off, 'ron': rings[0], 'rof': rings[1],
                'so': sum(v[0] for v in values.values()), 'sf': sum(v[1] for v in values.values()),
                'ao': ages[0], 'af': ages[1], 'idx': self.t % W, 'pending': sum(1 << (s % W) for s in self.pending[node])})
        return packed.final_bytes(result)


def task(fold, bindings):
    io.prior(pname('fit_task', fold), bindings)
    path = BASE/pname('fit_task', fold)/'model.json'
    bindings.append(file_evidence(path, purpose='outer-training certified task head'))
    return json.loads(path.read_text())


def task_probabilities(head, features):
    x = np.asarray(features)
    design = np.c_[np.clip((x-np.asarray(head['mean']))/np.asarray(head['std']), -6, 6)/6, np.ones(len(x))]
    return np.exp(logp(design @ np.asarray(head['theta'])))


def trace(name, fold, day, policy, bindings):
    report = io.prior(name, bindings)
    fields, rows = npz(name, 'snapshot_fields.npz', bindings), npz(name, 'rows.npz', bindings)
    costs, boundary_rows = npz(name, 'costs.npz', bindings), npz(name, 'boundary.npz', bindings)
    jobs = json.loads(gzip.decompress((BASE/name/'trace_jobs.json.gz').read_bytes()))
    controls = json.loads(gzip.decompress((BASE/name/'controls.json.gz').read_bytes()))
    cfg, _ = io.cfgload(); on, off, y, scored = io.load_source(cfg, bindings)
    ref = RefState(day*8640, io.pair(fold, bindings)); lo = day*8640
    paid = policy not in ('cyclic_without_control_ticks', 'static_without_control_ticks')
    utility = None
    if policy == 'learned':
        io.prior(pname('fit_utility', fold), bindings)
        utility_path = BASE/pname('fit_utility', fold)/'model.json'
        bindings.append(file_evidence(utility_path, purpose='consumed frozen utility model'))
        utility = json.loads(utility_path.read_text())
    expected_boundaries, boundary_ticks, modes, expected_controls = [], [], [], []
    totals = {k: 0 for k in costs}
    mode = 0
    req(len(jobs) == 8640, 'all public job ticks')
    for t in range(8640):
        boundary = paid and t % 30 == 0
        if boundary:
            context = projection.receiver_features(ref.snapshot())[0]
            if policy == 'learned':
                u = utility['theta'][0] + ((context-np.asarray(utility['mean']))/np.asarray(utility['std'])) @ np.asarray(utility['theta'][1:])
                mode = int(u > 0)
            else: mode = 1 if policy == 'fixed_static' else (t//30) % 2 if policy == 'alternating_leases' else 0
            expected_boundaries.append(context); boundary_ticks.append(lo+t); modes.append(mode)
        elif not paid: mode = int(policy == 'static_without_control_ticks')
        got, _, _ = ref.step(on[lo+t], off[lo+t], mode, paid)
        saved = [tuple(j[:9]+[bytes.fromhex(j[9])]+j[10:]) for j in jobs[t]]
        req(got == saved, 'full source-set packet/state/work tuple')
        if ref.last_control: expected_controls.append([t, ref.last_control.hex()])
        snapshot = ref.snapshot()
        for key, expected in snapshot.items():
            req(fields[key].dtype == expected.dtype and np.array_equal(fields[key][t], expected[0]), 'paid receiver '+key)
        for key, value in ref.last_costs.items():
            req(int(costs[key][t]) == value, 'actual cost '+key); totals[key] += value
    req(controls == expected_controls, 'all canonical control bytes and public calendar')
    expected_ticks = lo+np.flatnonzero(scored[lo:lo+8640])
    req(np.array_equal(rows['scene_ticks'], expected_ticks) and np.array_equal(rows['target_ids_private'], y[expected_ticks]), 'all and only private onset rows')
    req(np.array_equal(rows['features'], projection.receiver_features(fields, expected_ticks-lo)), 'all onset features')
    req(np.array_equal(boundary_rows['features'], np.asarray(expected_boundaries).reshape(-1, 806)) and
        np.array_equal(boundary_rows['scene_ticks'], boundary_ticks) and np.array_equal(boundary_rows['modes'], modes), 'pre-source own-context decisions')
    req((BASE/name/'final_state.bin').read_bytes() == ref.final_bytes() and report['next_tick'] == lo+8640, 'all31 sender terminal fields')
    calls = len(modes) if policy == 'learned' else 0
    totals.update(logical_task_readout_MACs=8640*806*11, utility_decision_calls=calls, utility_prediction_MACs=806*calls,
                  utility_scaler_subtractions=806*calls, utility_scaler_divisions=806*calls, utility_bias_adds=calls, utility_comparisons=calls)
    req(totals == report['costs'] and report['utility_model_scaler_bytes_float64'] == (19352 if calls else 0), 'all controller costs')
    req(report['analytical_host_state_bytes'] == 147 and report['analytical_private_state_bytes'] == 146, 'analytical state accounting')
    return rows, totals, modes


def stream(args, bindings):
    name = pname('stream', args.fold, args.day, args.policy)
    req(args.day in io.days(args.fold), 'training replay roster')
    rows, costs, modes = trace(name, args.fold, args.day, args.policy, bindings)
    return {'all_source_state_wire_receiver_calendar_costs_exact': True, 'rows': len(rows['features']), 'costs': costs, 'boundary_modes': modes}


def evaluate(args, bindings):
    name = pname('evaluate', args.fold, args.day, args.policy)
    req(args.day in io.days(args.fold, held=True), 'held replay roster')
    rows, costs, modes = trace(name, args.fold, args.day, args.policy, bindings)
    p = task_probabilities(task(args.fold, bindings), rows['features'])
    saved = npz(name, 'probabilities.npz', bindings)
    req(np.allclose(saved['probabilities'], p, rtol=2e-12, atol=2e-13) and np.array_equal(saved['target_ids_private'], rows['target_ids_private']), 'all held probabilities')
    quality = metric(rows['target_ids_private'], p)
    report = io.prior(name, bindings)
    req(quality['confusion'] == report['metrics']['confusion'] and abs(quality['macroF1']-report['metrics']['macroF1']) <= 1e-14 and
        abs(quality['NLL_nats_per_onset']-report['metrics']['NLL_nats_per_onset']) <= 1e-12, 'manual fixed11 metrics')
    return {'all_source_state_wire_receiver_calendar_costs_exact': True, 'all_probabilities_and_metrics_exact': True,
            'metrics': quality, 'costs': costs, 'boundary_modes': modes}


def replay_report(name, bindings):
    io.prior(name.removeprefix('replay_'), bindings)
    path = BASE/name/'result.json'; report = json.loads(path.read_text())
    req(report.get('complete') is True and report['provenance']['config_sha256'] == sha(io.CONFIG) and
        report['provenance']['module_sha256'] == {p: sha(ROOT/p) for p in io.MODULES}, 'independent report missing or changed')
    req(report['elapsed_seconds'] <= 25 and report['resources']['address_space_limit_bytes'] <= 1 << 30, 'over-budget replay report')
    match = re.search(r'_f([01])(?:_|$)', name)
    fold = int(match.group(1)) if match else None
    learning = next((s for s in ('prepare','fit_task','fit_utility') if name.startswith('replay_'+s+'_f')), None)
    if learning:
        req(report['schema'] == 'autorole.casas.paid-lease-learning-replay.v1' and report['stage'] == learning and report['fold'] == fold, 'learning replay identity')
        flag = {'prepare':'all_465_pair_scores_and_masks_exact','fit_task':'full_gradient_gap_exact','fit_utility':'least_squares_refit_exact'}[learning]
        req(report.get(flag) is True, 'required learning proof '+flag)
    else:
        req(report['schema'] == 'autorole.casas.paid-lease-independent-replay.v1' and report['stage'] == name, 'runtime replay identity')
        flag = 'all_actual_forks_inputs_targets_wire_costs_exact' if name.startswith('replay_utility_') else 'all_source_state_wire_receiver_calendar_costs_exact'
        req(report.get(flag) is True, 'required runtime proof '+flag)
    for item in report['input_bindings']:
        p = verify_file_evidence(item); req(p.resolve().is_relative_to(ROOT), 'replay binding escapes root')
    bindings.append(file_evidence(path, purpose='complete independent proof '+name))
    return report


def summary(args, bindings):
    producer = io.prior('summarize', bindings)
    for fold in (0, 1):
        for stage in ('prepare', 'fit_task', 'fit_utility'): replay_report(rname(stage, fold), bindings)
        for day in io.days(fold):
            for policy in io.POLICIES: replay_report(rname('stream', fold, day, policy), bindings)
            proof = replay_report(rname('utility', fold, day), bindings)
            req(proof.get('all_actual_forks_inputs_targets_wire_costs_exact') is True, 'full fork proof required')
    by_policy = {}
    for policy in (*io.POLICIES, 'learned'):
        ps, ys, costs = [], [], {}
        for fold in (0, 1):
            for day in io.days(fold, held=True):
                proof = replay_report(rname('evaluate', fold, day, policy), bindings)
                req(proof.get('all_probabilities_and_metrics_exact') is True, 'held proof required')
                data = npz(pname('evaluate', fold, day, policy), 'probabilities.npz', bindings)
                ps.append(data['probabilities']); ys.append(data['target_ids_private'])
                for k, v in proof['costs'].items(): costs[k] = costs.get(k, 0)+v
        by_policy[policy] = {'metrics': metric(np.concatenate(ys), np.concatenate(ps)), 'costs': costs}
    learned = by_policy['learned']
    effect = min(by_policy[p]['metrics']['NLL_nats_per_onset']-learned['metrics']['NLL_nats_per_onset'] for p in io.POLICIES[:3])
    caps = all(by_policy[p]['costs'][k] == 0 for p in (*io.POLICIES[:3], 'learned') for k in
               ('B12_overflows', 'individual_recipient_B12_overflows', 'aggregate_RX_cap_overflows'))
    req(abs(effect-producer['effect_nats_per_onset']) <= 1e-12 and producer['primary_predictability_gate'] is None, 'frozen effect and pending gate')
    for row in producer['table']:
        actual = by_policy[row['policy']]
        req(abs(row['macroF1']-actual['metrics']['macroF1']) <= 1e-12 and
            abs(row['NLL_nats_per_onset']-actual['metrics']['NLL_nats_per_onset']) <= 1e-12, 'pooled table quality')
        for k in ('TX_bytes','RX_bytes','control_TX_bytes','control_RX_bytes','slot_tests','B12_overflows'):
            req(row[k] == actual['costs'][k], 'pooled cost table')
    return {'policies': by_policy, 'effect_nats_per_onset': effect, 'resource_cap_gate': caps,
            'primary_predictability_gate': bool(caps and effect > 0), 'all_required_proofs_complete': True,
            'interpretation': 'consumed training blocks and new broadcast envelope; no original RX12, role, int8, physical or fresh-confirmation claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('stream', 'evaluate', 'utility', 'summarize'))
    parser.add_argument('--fold', type=int, choices=(0, 1)); parser.add_argument('--day', type=int, choices=range(10))
    parser.add_argument('--policy', choices=(*io.POLICIES, 'learned'))
    args = parser.parse_args()
    req((args.stage != 'summarize') == (args.fold is not None) and (args.stage in ('stream', 'evaluate', 'utility')) == (args.day is not None) and
        (args.stage in ('stream', 'evaluate')) == (args.policy is not None), 'stage arguments')
    resources.establish_resources(); gate = resources.resource_gate()
    _, provenance = io.cfgload(); head, _ = repository_state(ROOT)
    from replay_casas_paid_lease_forks import replay_utility
    helpers = (SELF, 'scripts/data/replay_casas_paid_lease_forks.py', 'scripts/data/replay_casas_local_observations.py', 'scripts/data/run_casas_queue_ring.py')
    hashes = {p: hashlib.sha256(committed_bytes(ROOT/p, ROOT, head)).hexdigest() for p in helpers}
    name = rname(args.stage, args.fold, args.day, args.policy); out = BASE/name
    req(not out.exists(), 'append-only replay exists'); out.mkdir(parents=True)
    bindings = [file_evidence(ROOT/p, purpose='committed independent helper') for p in helpers]
    report = {'schema': 'autorole.casas.paid-lease-independent-replay.v1', 'stage': name, 'complete': False,
              'resources': gate, 'provenance': {**provenance, 'independent_modules_sha256': hashes}, 'input_bindings': bindings}
    started = time.monotonic()
    try:
        result = {'stream': stream, 'evaluate': evaluate, 'utility': replay_utility, 'summarize': summary}[args.stage](args, bindings)
        report.update(result, complete=True)
    except Exception as error: report['terminal_error'] = type(error).__name__+': '+str(error)
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, artifacts=[])
    if report['elapsed_seconds'] > 25: report.update(complete=False, terminal_error='StageBudgetExceeded')
    req(len(json.dumps(plain(report)))+sum(p.stat().st_size for p in out.iterdir() if p.is_file()) <= 8 << 20, 'replay output cap')
    write_exclusive_json(out/'result.json', plain(report))
    print(json.dumps({k: report.get(k) for k in ('stage', 'complete', 'terminal_error', 'primary_predictability_gate')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__': raise SystemExit(main())
