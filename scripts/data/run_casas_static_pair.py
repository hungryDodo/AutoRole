#!/usr/bin/env python3
"""Purged train-selected static allocation and matched readout baseline probe."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import casas_static_runtime as runtime
import run_casas_pendingrecord as previous
from autorole.data.casas_context import receiver_features
from autorole.data.casas_static_pair import select_pair
from autorole.data.casas_static_receiver import receive_jobs
from autorole.data.casas_wire import build_history
from autorole.models.convex_activity import fit_convex
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json

ROOT = previous.ROOT
BASE = ROOT/'outputs/p1r_activity/casas_static_pair_v1'
CONFIG = ROOT/'configs/tasks/casas_static_pair_v1.yaml'
READOUTS = ('common', 'static_separate')
EVALS = (('cyclic', 'common'), ('static', 'common'), ('static', 'static_separate'))
MODULES = ('scripts/data/run_casas_static_pair.py', 'scripts/data/casas_static_runtime.py',
           'src/autorole/data/casas_static_pair.py', 'src/autorole/data/casas_static_receiver.py',
           'scripts/data/replay_casas_local_observations.py', *previous.MODULES)


def req(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cfgload():
    head, dirty = repository_state(ROOT)
    raw = committed_bytes(CONFIG, ROOT, head)
    cfg = yaml.safe_load(raw)
    req(cfg['schema'] == 'autorole.casas.static-pair.v1' and
        cfg['status'] == 'frozen_exploratory_train_selected_static_allocation_control' and
        cfg['source']['train_ticks'] == [0, 86400] and cfg['source']['assessment_ticks'] == [86400, 120960] and
        cfg['source']['nodes'] == 31 and cfg['source']['classes'] == 11 and
        cfg['source']['history_ticks'] == 30 and cfg['source']['day_ticks'] == 8640 and
        cfg['readouts']['optimizer'] == dict(basis='linear', n_classes=11, ridge=.001, maxiter=300,
                                             maxfun=500, gtol=1e-8, ftol=1e-14), 'frozen static protocol')
    hashes = {p: hashlib.sha256(committed_bytes(ROOT/p, ROOT, head)).hexdigest() for p in MODULES}
    return cfg, {'commit': head, 'git_status': dirty.splitlines(), 'config_sha256': sha(CONFIG),
                 'module_sha256': hashes, 'argv': sys.argv, 'python': sys.version, 'numpy': np.__version__}


def prior(name, bindings):
    path = BASE/name/'result.json'
    report = json.loads(path.read_text())
    req(report.get('complete') is True and report['stage'] == name and
        report['provenance']['config_sha256'] == sha(CONFIG) and
        report['provenance']['module_sha256'] == {p: sha(ROOT/p) for p in MODULES}, 'incomplete or changed stage '+name)
    for item in report['artifacts']:
        p = Path(item['path'])
        req(p.is_file() and p.stat().st_size == item['size_bytes'] and sha(p) == item['sha256'], 'changed artifact '+str(p))
    bindings.append(file_evidence(path, purpose='completed static allocation stage '+name))
    return report


def csv_write(path, rows):
    req(bool(rows), 'empty derived table')
    with path.open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select(cfg, out, bindings):
    on, off, offset = previous.counts(cfg, 'train', bindings)
    req(offset == 0, 'training source origin')
    y, scored, edge = previous.common.labels(cfg, 'train')
    bindings.append(edge)
    ticks = np.flatnonzero(scored)
    req(len(ticks) == 350 and np.all(np.bincount(y[scored], minlength=11) > 0), 'fixed training support')
    h = build_history(on, off)
    def bucket(a):
        return np.where(a == 0, 0, np.where(a <= 5, 1, np.where(a <= 29, 2, 3)))
    codes = (bucket(h['age_on'][ticks]) | (bucket(h['age_off'][ticks]) << 2)).astype(np.uint8)
    result = select_pair(codes, y[scored], ticks)
    req(result['pairs'].shape == (465, 2) and len(result['fold_stats']) == 4650, 'all pair/fold roster')
    np.savez_compressed(out/'selection.npz', codes=codes, labels_private=y[scored], scene_ticks=ticks,
                        **{k: result[k] for k in ('pairs', 'held_nll', 'pooled_NLL', 'train_masks', 'held_masks')})
    pair = result['selected_pair'].tolist()
    winner = {'selected_pair': pair, 'ID_semantics': 'zero-based canonical M001..M031',
              'selected_sensor_ids': ['M%03d' % (n+1) for n in pair],
              'winner_index': result['winner_index'], 'pooled_selection_NLL_nats_per_onset': float(result['pooled_NLL'][result['winner_index']]),
              'class_vocabulary': 11, 'pairs': 465, 'folds': 10, 'purge_after_day_ticks': 29,
              'laplace_per_class': 1, 'selector_provisioned_bytes_per_node': 2,
              'selection_is_not_unbiased_performance_estimate': True}
    write_exclusive_json(out/'selected_pair.json', winner)
    rows = [{'pair_index': i, 'node0_zero_based': int(pair[0]), 'node1_zero_based': int(pair[1]),
             'pooled_NLL_nats_per_onset': float(result['pooled_NLL'][i]), 'winner': i == result['winner_index'],
             'source': 'selection.npz', 'source_fields': 'pairs,pooled_NLL', 'direction': 'lower_is_better', 'units': 'nats/onset'}
            for i, pair in enumerate(result['pairs'])]
    csv_write(out/'pair_scores.csv', rows)
    csv_write(out/'fold_scores.csv', [{**row, 'source': 'selection.npz', 'source_fields': 'held_nll,train_masks,held_masks',
                                      'units': 'rows,nats_sum,nats/onset'} for row in result['fold_stats']])
    return {**winner, 'train_onsets': len(ticks), 'assessment_opened': False,
            'costs': {'candidate_pairs': 465, 'fold_tables': 4650, 'held_onset_log_losses': int(result['held_nll'].size),
                      'training_rows_accumulated_across_pairs_folds': sum(row['train_rows'] for row in result['fold_stats'])}}


def selected(bindings):
    report = prior('select', bindings)
    path = BASE/'select/selected_pair.json'
    value = json.loads(path.read_text())
    req(value['selected_pair'] == report['selected_pair'] and len(value['selected_pair']) == 2 and
        0 <= value['selected_pair'][0] < value['selected_pair'][1] < 31, 'frozen pair identity')
    bindings.append(file_evidence(path, purpose='frozen train-selected pair'))
    return tuple(value['selected_pair'])


def cyclic_trace(split, bindings):
    obs, report = previous.load_trace('lifo', split, bindings)
    check = report.get('lifo_compatibility', {})
    req(check.get('all_old_C_jobs_expiries_final_state_exact') is True and
        check.get('all_old_receiver_fields_and_features_exact') is True, 'cyclic reference lacks original feature parity')
    proof_path = previous.BASE/('replay_stream_lifo_'+split)/'result.json'
    proof = json.loads(proof_path.read_text())
    req(proof.get('complete') and proof.get('all_tick_feature_sha256') == report['all_tick_feature_sha256'], 'missing cyclic independent wire proof')
    bindings.append(file_evidence(proof_path, purpose='completed independent archived cyclic receiver proof'))
    return obs, report


def both_fits(bindings):
    reports = {name: prior('fit_'+name, bindings) for name in READOUTS}
    req(all(r['success'] and r['gap_upper_bound'] <= 1e-6 and
            r['model_sha256'] == sha(BASE/('fit_'+name)/'model.json') for name, r in reports.items()), 'both fits must certify before assessment')
    return reports


def stream(cfg, out, bindings, split):
    pair = selected(bindings)
    if split == 'assessment':
        both_fits(bindings)
    on, off, offset = previous.counts(cfg, split, bindings)
    records, layout, compiler = runtime.execute(on, off, pair, offset, out)
    jobs, proof = runtime.verify(on, off, offset, pair, records)
    obs = receive_jobs(jobs, len(on), offset, pair)
    for node in range(31):
        if node not in pair:
            req(not obs['current_known'][:, node].any() and not obs['history_known_fraction'][:, node].any() and
                not obs['history_rolling_on'][:, node].any() and not obs['history_rolling_off'][:, node].any(), 'unqueried information leak')
    keep = {k: v for k, v in obs.items() if isinstance(v, np.ndarray) and k != 'observed_counts'}
    keep['wire'] = np.frombuffer(obs['streams'], np.uint8)
    np.savez_compressed(out/'trace.npz', **keep)
    tx = obs['tx_bytes_per_tick']
    costs = {'all_ticks': len(on), 'all_node_counter_updates': int(on.size), 'all_node_H30_updates': int(on.size),
             'history_scalar_proxy': int(20*on.size), 'fixed_query_grants': 2*len(on),
             'pending_expiry_tests': int(on.size), 'pending_slot_clears': int(on.size),
             'pending_slot_sets': int(np.count_nonzero((on > 0) | (off > 0))),
             'actual_slot_tests': proof['actual_slot_tests'], 'actual_content_checks': 0, 'preferred_selections': 0,
             'reports': proof['reports'], 'expired_records': proof['expiries'], 'terminal_pending_records': proof['remaining_records'],
             'TX_bytes': int(tx.sum()), 'RX_bytes': int(tx.sum()), 'B12_overflows': int(np.count_nonzero(tx > 12)),
             'max_bytes_per_tick': int(tx.max()), 'private_persistent_payload_bytes_per_node': 143,
             'immutable_pair_descriptor_bytes_per_node': 2, 'all31_immutable_pair_descriptor_bytes': 62,
             'charged_payload_plus_descriptor_bytes_per_node': 145, 'charged_host_plus_descriptor_bytes_per_node': layout['charged_host_bytes'],
             'local_NN_calls': 0, 'scope': 'logical all-node history, actual raw wire/queue work and provisioned descriptor; no physical measurement or sensing savings'}
    req(layout['charged_payload_bytes'] == 145 and layout['charged_host_bytes'] <= 247, 'charged descriptor capacity')
    return {'split': split, 'selected_pair': list(pair), 'C_parity': proof, 'layout': layout, 'compiler': compiler,
            'costs': costs, 'all_tick_feature_sha256': previous.common.digest(obs), 'labels_or_quality_read': False}


def static_trace(split, bindings):
    report = prior('stream_'+split, bindings)
    with np.load(BASE/('stream_'+split)/'trace.npz', allow_pickle=False) as archive:
        obs = {k: archive[k].copy() for k in archive.files}
    return obs, report


def fit(cfg, out, bindings, readout):
    pair = selected(bindings)
    own, report = static_trace('train', bindings)
    req(report['C_parity']['all_C_jobs_exact'] and report['selected_pair'] == list(pair), 'unqualified training static stream')
    y, scored, edge = previous.common.labels(cfg, 'train')
    bindings.append(edge)
    x = receiver_features(own, np.flatnonzero(scored))
    Y = y[scored]
    if readout == 'common':
        cyclic, _ = cyclic_trace('train', bindings)
        x = np.vstack((receiver_features(cyclic, np.flatnonzero(scored)), x))
        Y = np.tile(Y, 2)
    req(len(x) == (700 if readout == 'common' else 350), 'fixed fit row roster')
    model = fit_convex(x, Y, **cfg['readouts']['optimizer'])
    write_exclusive_json(out/'model.json', previous.pilot.plain(model))
    req(model['success'] and model['gap_upper_bound'] <= 1e-6, 'static readout certificate')
    return {'readout': readout, 'selected_pair': list(pair), 'rows': len(x), 'success': model['success'],
            'gap_upper_bound': model['gap_upper_bound'], 'class_counts': np.bincount(Y, minlength=11).tolist(),
            'model_sha256': sha(out/'model.json'), 'assessment_opened': False}


def evaluate(cfg, out, bindings, policy, readout):
    both_fits(bindings)
    pair = selected(bindings)
    obs, source = static_trace('assessment', bindings) if policy == 'static' else cyclic_trace('assessment', bindings)
    model = previous.pilot.model_read(BASE/('fit_'+readout)/'model.json')
    p, digest = previous.common.predict(obs, model)
    req(digest == source['all_tick_feature_sha256'], 'evaluation feature identity')
    y, scored, edge = previous.common.labels(cfg, 'assessment')
    bindings.append(edge)
    np.savez_compressed(out/'predictions.npz', probabilities=p, scored_mask=scored, target_ids_private=y[scored])
    days = [previous.common.metrics(y[i:i+8640][scored[i:i+8640]], p[i:i+8640][scored[i:i+8640]]) for i in range(0, len(y), 8640)]
    costs = {**source['costs'], 'all_tick_readout_MACs': len(y)*806*11, 'readout_model_scaler_bytes_float64': 83912}
    return {'policy': policy, 'readout': readout, 'selected_pair': list(pair), 'metrics': previous.common.metrics(y[scored], p[scored]),
            'days': days, 'costs': costs, 'all_tick_feature_sha256': digest, 'model_sha256': sha(BASE/('fit_'+readout)/'model.json')}


def summarize(cfg, out, bindings):
    rows = {(policy, readout): prior('evaluate_'+policy+'_'+readout, bindings) for policy, readout in EVALS}
    strong = previous.strong_reference(cfg, bindings)
    _, cyclic_source = cyclic_trace('assessment', bindings)
    # Reuse old predictions with the NEW qualified, proven-equivalent runtime only.
    strong['costs'] = {**cyclic_source['costs'], 'all_tick_readout_MACs': 34560*806*11, 'readout_model_scaler_bytes_float64': 83912}
    strong['cost_source'] = 'qualified614_cyclic_runtime_not_retroactive610_memory_assignment'
    contrasts = {'common': previous.contrast(rows['static', 'common'], rows['cyclic', 'common']),
                 'matched_separate': previous.contrast(rows['static', 'static_separate'], strong)}
    caps = all(rows['static', r]['costs']['B12_overflows'] == 0 and
               rows['static', r]['costs']['charged_host_plus_descriptor_bytes_per_node'] <= 247 for r in READOUTS)
    primary = bool(caps and all(x['quality_gate'] for x in contrasts.values()))
    adequate = bool(caps and all(x['macroF1_change'] >= -.01 and x['NLL_change_nats_per_onset'] <= .02 for x in contrasts.values()))
    table = []
    for (policy, readout), row in [*rows.items(), (('cyclic', 'separate_frozen610'), strong)]:
        cost = row['costs']
        table.append({'policy': policy, 'readout': readout, **{k: row['metrics'][k] for k in ('macroF1', 'NLL_nats_per_onset')},
                      'TX_bytes': cost['TX_bytes'], 'B12_overflows': cost['B12_overflows'], 'actual_slot_tests': cost['actual_slot_tests'],
                      'source': ('evaluate_'+policy+'_'+readout+'/result.json' if readout != 'separate_frozen610' else 'authenticated610_assess_lifo_and614_stream_lifo_assessment'),
                      'source_fields': 'metrics.*,costs.*', 'units': 'unitless,nats/onset,bytes,ticks,slot-tests'})
    csv_write(out/'quality_and_cost.csv', table)
    paired = [{'contrast': name, 'day': i+1, 'static_minus_cyclic_macroF1': delta, 'units': 'unitless',
               'source_fields': 'corresponding evaluate days and authenticated610 comparator days'}
              for name, row in contrasts.items() for i, delta in enumerate(row['daily_macroF1_changes'])]
    csv_write(out/'paired_days.csv', paired)
    gate = {'contrasts': contrasts, 'resource_cap_gate': bool(caps), 'primary_advantage_gate': primary,
            'secondary_empirical_tolerance_gate': adequate, 'secondary_scope': 'descriptive tolerance only; no population noninferiority or advantage'}
    write_exclusive_json(out/'gates.json', gate)
    return {**gate, 'table': table, 'strong_comparator': strong, 'selected_pair': list(selected(bindings)),
            'interpretation': 'one train-selected static pair/proxy with common and adapted readouts; no best-static, role, novelty, physical or fresh-confirmation claim'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('select', 'stream', 'fit', 'evaluate', 'summarize'))
    ap.add_argument('--split', choices=('train', 'assessment'))
    ap.add_argument('--readout', choices=READOUTS)
    ap.add_argument('--policy', choices=('static', 'cyclic'))
    args = ap.parse_args()
    req((args.stage == 'stream') == (args.split is not None) and
        (args.stage in ('fit', 'evaluate')) == (args.readout is not None) and
        (args.stage == 'evaluate') == (args.policy is not None) and
        (args.stage != 'evaluate' or (args.policy, args.readout) in EVALS), 'stage arguments')
    previous.pilot.source.sources.headers.metadata.archive.establish_resources()
    gate = previous.pilot.source.sources.headers.metadata.archive.resource_gate()
    cfg, provenance = cfgload()
    name = args.stage+('_'+args.policy if args.policy else '')+('_'+args.readout if args.readout else '')+('_'+args.split if args.split else '')
    out = BASE/name
    req(not out.exists(), 'append-only stage exists')
    out.mkdir(parents=True)
    bindings = []
    report = {'schema': 'autorole.casas.static-pair-result.v1', 'stage': name, 'complete': False,
              'resources': gate, 'provenance': provenance, 'input_bindings': bindings}
    started = time.monotonic()
    try:
        result = (select(cfg, out, bindings) if args.stage == 'select' else stream(cfg, out, bindings, args.split)
                  if args.stage == 'stream' else fit(cfg, out, bindings, args.readout) if args.stage == 'fit' else
                  evaluate(cfg, out, bindings, args.policy, args.readout) if args.stage == 'evaluate' else summarize(cfg, out, bindings))
        report.update(result, complete=True)
    except Exception as error:
        report['terminal_error'] = type(error).__name__+': '+str(error)
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p, purpose='static allocation artifact') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds'] > 25:
        report.update(complete=False, terminal_error='StageBudgetExceeded')
    req(len(json.dumps(previous.pilot.plain(report)))+sum(p.stat().st_size for p in out.iterdir()) <= 8 << 20, 'stage output cap')
    write_exclusive_json(out/'result.json', previous.pilot.plain(report))
    print(json.dumps({k: report.get(k) for k in ('stage', 'complete', 'terminal_error', 'selected_pair', 'primary_advantage_gate', 'secondary_empirical_tolerance_gate')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
