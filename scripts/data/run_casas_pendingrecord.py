#!/usr/bin/env python3
"""Frozen, bounded content-priority baseline experiment; all stages append-only."""
from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import json
import resource
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

import casas_pendingrecord_c as sender
import run_casas_common_receiver as common
import run_casas_local_history as pilot
from autorole.data.casas_context import receiver_features
from autorole.data.casas_pendingrecord import receive_jobs
from autorole.models.convex_activity import fit_convex, predict_proba
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json

ROOT = pilot.ROOT
BASE = ROOT/'outputs/p1r_activity/casas_pendingrecord_v1'
CONFIG = ROOT/'configs/tasks/casas_pendingrecord_v1.yaml'
POLICIES = sender.POLICIES
FIELDS = ('observed_on', 'observed_off', 'current_known', 'context_cache', 'context_source_age',
          'history_age_on', 'history_age_off', 'history_rolling_on', 'history_rolling_off',
          'history_known_fraction', 'history_source_age')
MODULES = ('scripts/data/run_casas_pendingrecord.py', 'scripts/data/casas_pendingrecord_c.py',
           'src/autorole/data/casas_pendingrecord.c', 'src/autorole/data/casas_pendingrecord.py',
           'scripts/data/run_casas_queue_ring.py', 'scripts/data/run_casas_common_receiver.py',
           *pilot.MODULES)


def req(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cfgload():
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(CONFIG, ROOT, head)
    cfg = yaml.safe_load(raw)
    req(cfg['schema'] == 'autorole.casas.pendingrecord.v1' and
        cfg['status'] == 'frozen_exploratory_raw_content_priority_baseline_probe' and
        cfg['source']['train_ticks'] == [0, 86400] and cfg['source']['assessment_ticks'] == [86400, 120960] and
        cfg['source']['nodes'] == 31 and cfg['source']['classes'] == 11 and cfg['source']['bin_seconds'] == 10 and
        cfg['policy']['order'] == list(POLICIES) and cfg['receiver']['optimizer'] ==
        dict(basis='linear', n_classes=11, ridge=.001, maxiter=300, maxfun=500, gtol=1e-8, ftol=1e-14), 'frozen protocol')
    hashes = {p: hashlib.sha256(committed_bytes(ROOT/p, ROOT, head)).hexdigest() for p in MODULES}
    return cfg, {'commit': head, 'git_status': dirty.splitlines(), 'config_sha256': sha(CONFIG),
                 'module_sha256': hashes, 'argv': sys.argv, 'python': sys.version, 'numpy': np.__version__}


def prior(name, bindings):
    path = BASE/name/'result.json'
    report = json.loads(path.read_text())
    req(report.get('complete') is True and report['stage'] == name and
        report['provenance']['config_sha256'] == sha(CONFIG) and
        report['provenance']['module_sha256'] == {p: sha(ROOT/p) for p in MODULES}, 'changed or incomplete prior '+name)
    for item in report['artifacts']:
        p = Path(item['path'])
        req(p.is_file() and p.stat().st_size == item['size_bytes'] and sha(p) == item['sha256'], 'changed prior artifact')
    bindings.append(file_evidence(path, purpose='completed content-priority stage '+name))
    return report


def counts(cfg, split, bindings):
    # Authenticating the source does not decode its later numeric intervals.
    path = ROOT/cfg['source']['path']
    req(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT) and
        sha(path) == cfg['source']['sha256'], 'source archive identity')
    start, end = cfg['source'][split+'_ticks']
    arrays = []
    with zipfile.ZipFile(path) as archive:
        for name in ('on_counts', 'off_counts'):
            with archive.open(name+'.npy') as stream:
                req(stream.read(6) == b'\x93NUMPY', 'NPY magic')
                version = tuple(stream.read(2))
                req(version in ((1, 0), (2, 0)), 'NPY version')
                length = int.from_bytes(stream.read(2 if version == (1, 0) else 4), 'little')
                req(0 < length < 65536, 'NPY header cap')
                header = ast.literal_eval(stream.read(length).decode('latin1'))
                dtype = np.dtype(header['descr'])
                req(header['shape'] == (120960, 31) and header['fortran_order'] is False and
                    not dtype.hasobject and dtype.kind in 'iu', 'count member shape/type')
                skip = start*31*dtype.itemsize
                while skip:
                    block = stream.read(min(skip, 65536))
                    req(bool(block), 'source interval skip truncated')
                    skip -= len(block)
                size = (end-start)*31*dtype.itemsize
                raw = stream.read(size)
                req(len(raw) == size, 'source interval truncated')
                values = np.frombuffer(raw, dtype=dtype).reshape(end-start, 31)
                req(np.all((values >= 0) & (values <= 65535)), 'full u16 counts')
                arrays.append(values.astype(np.uint16))
    bindings.append(file_evidence(path, purpose=split+' ON/OFF numeric interval only'))
    return *arrays, start


def load_trace(policy, split, bindings):
    report = prior('stream_'+policy+'_'+split, bindings)
    path = BASE/('stream_'+policy+'_'+split)/'trace.npz'
    with np.load(path, allow_pickle=False) as z:
        obs = {k: z[k].copy() for k in z.files}
    return obs, report


def lifo_reference(jobs, records, obs, split, bindings):
    # New LIFO must reproduce both old C state and every receiver field.
    q, edges = common.summary()
    bindings.extend(edges)
    case = q['cases']['lifo_'+split]['actual']
    path = ROOT/'outputs/p1r_activity/casas_queue_ring_v1'/('lifo_'+split)/'stdout.records.gz'
    old_jobs, old_expired, old_final, old_clock = sender.ring.parse(gzip.decompress(path.read_bytes()))
    _, expired, final, clock = sender.parse(records)
    req([j[:10] for j in jobs] == old_jobs and expired == old_expired and final == old_final and clock == old_clock,
        'new LIFO C stream does not reproduce qualified legacy sender')
    bindings.append(file_evidence(path, purpose='qualified old LIFO C byte records'))
    old_obs, edge, trace_edge = common.trace('lifo', split)
    bindings.extend((edge, trace_edge))
    for key in FIELDS:
        req(obs[key].dtype == old_obs[key].dtype and np.array_equal(obs[key], old_obs[key]), 'LIFO receiver parity '+key)
    req(common.digest(obs) == common.digest(old_obs), 'LIFO all-tick feature digest')
    return {'all_old_C_jobs_expiries_final_state_exact': True,
            'all_old_receiver_fields_and_features_exact': True,
            'old_qualified_layout': case['layout']}


def stream(cfg, out, bindings, policy, split):
    if split == 'assessment':
        fit_report = prior('fit', bindings)
        req(fit_report['success'] and fit_report['gap_upper_bound'] <= 1e-6, 'fit must certify before assessment')
    _, parent_edges = common.summary()
    bindings.extend(parent_edges)
    on, off, offset = counts(cfg, split, bindings)
    records, layout, compiler = sender.execute(on, off, policy, offset, out)
    jobs, proof = sender.verify(on, off, offset, policy, records)
    obs = receive_jobs(jobs, len(on), offset, policy=policy)
    tx = np.bincount(obs['coords'][:, 0], weights=np.diff(obs['offsets']), minlength=len(on)).astype(np.uint32)
    obs['tx_bytes_per_tick'] = tx
    compatibility = lifo_reference(jobs, records, obs, split, bindings) if policy == 'lifo' else None
    keep = {k: v for k, v in obs.items() if isinstance(v, np.ndarray) and k != 'observed_counts'}
    keep['wire'] = np.frombuffer(obs['streams'], np.uint8)
    np.savez_compressed(out/'trace.npz', **keep)
    costs = {'all_ticks': len(on), 'all_node_counter_updates': int(on.size), 'all_node_H30_updates': int(on.size),
             'history_scalar_proxy': int(20*on.size), 'fixed_query_grants': 2*len(on),
             'pending_expiry_tests': int(on.size), 'pending_slot_clears': int(on.size),
             'pending_slot_sets': int(np.count_nonzero((on > 0) | (off > 0))),
             'actual_slot_tests': proof['actual_slot_tests'], 'actual_content_checks': proof['actual_content_checks'],
             'preferred_selections': proof['preferred_selections'], 'reports': proof['reports'],
             'expired_records': proof['expiries'], 'terminal_pending_records': proof['remaining_records'],
             'TX_bytes': int(tx.sum()), 'RX_bytes': int(tx.sum()), 'B12_overflows': int(np.count_nonzero(tx > 12)),
             'max_bytes_per_tick': int(tx.max()), 'private_persistent_payload_bytes_per_node': 143,
             'private_persistent_host_bytes_per_node': layout['charged_host_bytes'], 'local_NN_calls': 0,
             'scope': 'actual logical queue inspections and wire; no physical energy, radio or latency measurement'}
    req(proof['actual_slot_tests'] <= 30*2*len(on) and proof['actual_content_checks'] <= 30*2*len(on), 'queue work bound')
    return {'policy': policy, 'split': split, 'C_parity': proof, 'layout': layout, 'compiler': compiler,
            'all_tick_feature_sha256': common.digest(obs), 'lifo_compatibility': compatibility, 'costs': costs,
            'labels_or_quality_read': False}


def fit(cfg, out, bindings):
    xs = []
    observations = []
    for policy in POLICIES:
        obs, report = load_trace(policy, 'train', bindings)
        req(report['C_parity']['all_C_jobs_exact'] and report['layout']['charged_host_bytes'] <= 247, 'unqualified stream')
        observations.append(obs)
    y, scored, edge = common.labels(cfg, 'train')
    bindings.append(edge)
    for obs in observations:
        xs.append(receiver_features(obs, np.flatnonzero(scored)))
    X, Y = np.vstack(xs), np.tile(y[scored], len(POLICIES))
    req(len(X) == 1050, 'fixed training row roster')
    model = fit_convex(X, Y, **cfg['receiver']['optimizer'])
    write_exclusive_json(out/'model.json', pilot.plain(model))
    req(model['success'] and model['gap_upper_bound'] <= 1e-6, 'common fit certificate')
    return {'rows': len(X), 'class_counts': np.bincount(Y, minlength=11).tolist(), 'success': model['success'],
            'gap_upper_bound': model['gap_upper_bound'], 'model_sha256': sha(out/'model.json'),
            'policy_order': list(POLICIES), 'assessment_opened': False}


def evaluate(cfg, out, bindings, policy):
    report = prior('fit', bindings)
    req(report['success'] and report['gap_upper_bound'] <= 1e-6 and report['model_sha256'] == sha(BASE/'fit/model.json'), 'model certificate')
    obs, source = load_trace(policy, 'assessment', bindings)
    model = pilot.model_read(BASE/'fit/model.json')
    probabilities, digest = common.predict(obs, model)
    req(digest == source['all_tick_feature_sha256'], 'evaluation feature digest')
    y, scored, edge = common.labels(cfg, 'assessment')
    bindings.append(edge)
    np.savez_compressed(out/'predictions.npz', probabilities=probabilities, target_ids_private=y[scored], scored_mask=scored)
    days = [common.metrics(y[i:i+8640][scored[i:i+8640]], probabilities[i:i+8640][scored[i:i+8640]]) for i in range(0, len(y), 8640)]
    costs = {**source['costs'], 'all_tick_readout_MACs': len(y)*806*11,
             'readout_model_scaler_bytes_float64': (807*11+2*806)*8}
    return {'policy': policy, 'metrics': common.metrics(y[scored], probabilities[scored]), 'days': days,
            'all_tick_feature_sha256': digest, 'model_sha256': sha(BASE/'fit/model.json'), 'costs': costs}


def strong_reference(cfg, bindings):
    report, edge = pilot.prior('assess_lifo')
    bindings.append(edge)
    path = pilot.BASE/'assess_lifo/predictions.npz'
    bindings.append(file_evidence(path, purpose='authenticated strong separate-head LIFO probabilities'))
    with np.load(path, allow_pickle=False) as z:
        p, mask = z['probabilities'], z['scored_mask']
    y, scored, edge = common.labels(cfg, 'assessment')
    bindings.append(edge)
    req(np.array_equal(mask, scored), 'same strong comparator private onsets')
    metrics = common.metrics(y[scored], p[scored])
    days = [common.metrics(y[i:i+8640][scored[i:i+8640]], p[i:i+8640][scored[i:i+8640]]) for i in range(0, len(y), 8640)]
    req(metrics == report['metrics'] and days == report['days'], 'strong comparator probability replay')
    return {'metrics': metrics, 'days': days, 'costs': report['costs']}


def contrast(candidate, baseline):
    days = [a['macroF1']-b['macroF1'] for a, b in zip(candidate['days'], baseline['days'])]
    f = candidate['metrics']['macroF1']-baseline['metrics']['macroF1']
    n = candidate['metrics']['NLL_nats_per_onset']-baseline['metrics']['NLL_nats_per_onset']
    return {'macroF1_change': f, 'NLL_change_nats_per_onset': n, 'daily_macroF1_changes': days,
            'positive_days': sum(d > 0 for d in days), 'quality_gate': bool(f >= .02 and n <= 0 and sum(d > 0 for d in days) >= 2)}


def summarize(cfg, out, bindings):
    rows = {policy: prior('evaluate_'+policy, bindings) for policy in POLICIES}
    strong = strong_reference(cfg, bindings)
    gates = {}
    for policy in POLICIES[1:]:
        own = contrast(rows[policy], rows['lifo'])
        guard = contrast(rows[policy], strong)
        resources = rows[policy]['costs']['B12_overflows'] == 0 and rows[policy]['costs']['private_persistent_host_bytes_per_node'] <= 247
        gates[policy] = {'vs_new_common_LIFO': own, 'vs_original_separate_LIFO': guard,
                         'resource_cap_gate': bool(resources), 'positive': bool(own['quality_gate'] and guard['quality_gate'] and resources)}
    table = [{'policy': policy, **{k: r['metrics'][k] for k in ('macroF1', 'NLL_nats_per_onset')},
              **{k: r['costs'][k] for k in ('TX_bytes', 'RX_bytes', 'B12_overflows', 'actual_slot_tests', 'actual_content_checks')},
              'source': 'evaluate_'+policy+'/result.json', 'source_fields': 'metrics.*,costs.*',
              'units': 'unitless,nats/onset,bytes,bytes,ticks,slot-tests,content-reads'} for policy, r in rows.items()]
    with (out/'quality_and_cost.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    paired = [{'candidate': p, 'baseline': b, 'day': i+1, 'macroF1_change': d,
               'source': 'evaluate_'+p+'/result.json:days and '+('evaluate_lifo/result.json:days' if b == 'vs_new_common_LIFO' else 'strong_comparator.days'),
               'units': 'unitless'} for p, row in gates.items() for b in ('vs_new_common_LIFO', 'vs_original_separate_LIFO')
              for i, d in enumerate(row[b]['daily_macroF1_changes'])]
    with (out/'paired_days.csv').open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    write_exclusive_json(out/'gates.json', gates)
    return {'table': table, 'gates': gates, 'strong_comparator': strong, 'any_positive': any(x['positive'] for x in gates.values()),
            'interpretation': 'two fixed cheap priority baselines; consumed single-home development only, no role/novelty/physical/full-resource-Pareto or confirmation claim'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('stream', 'fit', 'evaluate', 'summarize'))
    ap.add_argument('--policy', choices=POLICIES)
    ap.add_argument('--split', choices=('train', 'assessment'))
    args = ap.parse_args()
    req((args.stage in ('stream', 'evaluate')) == (args.policy is not None) and
        (args.stage == 'stream') == (args.split is not None), 'stage arguments')
    pilot.source.sources.headers.metadata.archive.establish_resources()
    resources = pilot.source.sources.headers.metadata.archive.resource_gate()
    cfg, prov = cfgload()
    name = args.stage+('_'+args.policy if args.policy else '')+('_'+args.split if args.split else '')
    out = BASE/name
    req(not out.exists(), 'append-only stage exists')
    out.mkdir(parents=True)
    bindings = []
    report = {'schema': 'autorole.casas.pendingrecord-result.v1', 'stage': name, 'complete': False,
              'resources': resources, 'provenance': prov, 'input_bindings': bindings}
    started = time.monotonic()
    try:
        result = (stream(cfg, out, bindings, args.policy, args.split) if args.stage == 'stream' else
                  fit(cfg, out, bindings) if args.stage == 'fit' else evaluate(cfg, out, bindings, args.policy)
                  if args.stage == 'evaluate' else summarize(cfg, out, bindings))
        report.update(result, complete=True)
    except Exception as error:
        report['terminal_error'] = type(error).__name__+': '+str(error)
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p, purpose='content-priority artifact') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds'] > 25:
        report.update(complete=False, terminal_error='StageBudgetExceeded')
    req(len(json.dumps(pilot.plain(report)))+sum(p.stat().st_size for p in out.iterdir()) <= 8 << 20, 'stage output cap')
    write_exclusive_json(out/'result.json', pilot.plain(report))
    print(json.dumps({k: report.get(k) for k in ('stage', 'complete', 'terminal_error', 'metrics', 'any_positive')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
