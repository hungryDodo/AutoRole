#!/usr/bin/env python3
"""Independent source-time replay of the frozen teacher-exposure evaluations."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

import audit_sensorscope_metadata as resources
import replay_casas_paid_lease as old
from replay_casas_teacher_exposure_learning import close
import run_casas_teacher_exposure as run
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json


ROOT, BASE, CONFIG = run.ROOT, run.BASE, run.CONFIG
ARMS, WIDTH, CLASSES = run.ARMS, 806, 11
MODULES = ('scripts/data/replay_casas_teacher_exposure.py', 'scripts/data/replay_casas_paid_lease.py',
           'scripts/data/replay_casas_teacher_exposure_learning.py',
           'scripts/data/replay_casas_local_observations.py', 'scripts/data/run_casas_queue_ring.py',
           'scripts/data/run_casas_teacher_exposure.py', 'scripts/data/casas_lease_io.py',
           'src/autorole/utils/provenance.py')


def req(ok, message):
    if not ok: raise ValueError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [plain(v) for v in value]
    return value


def name(stage, fold=None, day=None, arm=None):
    return 'replay_' + run.stage_name(stage, fold, day, arm)


def load_npz(path, bindings, purpose):
    bindings.append(file_evidence(path, purpose=purpose))
    with np.load(path, allow_pickle=False) as value: return {key: value[key].copy() for key in value.files}


def score(model, features):
    x = np.asarray(features, np.float64); theta = np.asarray(model['theta'], np.float64)
    mean, std = np.asarray(model['mean'], np.float64), np.asarray(model['std'], np.float64)
    req(x.ndim == 2 and x.shape[1] == WIDTH and theta.shape == (WIDTH + 1,) and mean.shape == std.shape == (WIDTH,) and
        np.isfinite(x).all() and np.isfinite(theta).all() and np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0), 'utility model')
    return theta[0] + ((x-mean)/std) @ theta[1:]


def task_model(source, fold, bindings):
    model = source.model(fold, 'task')
    return model


def producer(name_, bindings): return run.prior(name_, bindings)


def replay_prior(name_, bindings):
    producer(name_.removeprefix('replay_'),bindings)
    path = BASE / name_ / 'result.json'; value = json.loads(path.read_text())
    req(value.get('complete') is True and value.get('stage') == name_, 'replay identity')
    schema='autorole.casas.teacher-exposure-independent-replay.v1' if name_.startswith('replay_evaluate_') else 'autorole.casas.teacher-exposure-learning-replay.v1'
    req(value['schema']==schema,'replay schema')
    suffix=name_.split('_f',1)[1];fold=int(suffix[0]);req(value['fold']==fold,'replay fold')
    if '_d' in suffix: req(value['day']==int(suffix.split('_d',1)[1].split('_',1)[0]),'replay day')
    if not name_.startswith('replay_roster_'): req(value['arm']==name_.rsplit('_',1)[1],'replay arm')
    if name_.startswith('replay_teacher_'):
        req(value['success'] and value['gap_upper_bound']<=1e-6,'required teacher certificate')
    if name_.startswith('replay_fit_'):
        req(value['normal_equation_relative_residual']<=1e-8,'required utility certificate')
    req(value['provenance']['config_sha256'] == sha(CONFIG) and value['elapsed_seconds'] <= 25 and
        value['resources']['address_space_limit_bytes'] <= 1 << 30, 'replay provenance/resources')
    commit = value['provenance']['commit']; modules = value['provenance']['module_sha256']
    expected = {item: hashlib.sha256(committed_bytes(ROOT/item, ROOT, commit)).hexdigest() for item in modules}
    req(modules == expected, 'replay committed module bytes')
    for item in (*value.get('artifacts', ()), *value.get('input_bindings', ())):
        resolved = verify_file_evidence(item); req(resolved.resolve().is_relative_to(ROOT), 'replay binding escapes root')
    req(path.stat().st_size + sum(item['size_bytes'] for item in value.get('artifacts', ())) <= 8 << 20, 'replay output cap')
    bindings.append(file_evidence(path, purpose='complete independent replay ' + name_))
    return value


def same_jobs(ref_jobs, saved_jobs):
    rendered = [tuple(job[:9] + [bytes.fromhex(job[9])] + job[10:]) for job in saved_jobs]
    req(ref_jobs == rendered, 'full source-set jobs, expiry, packet, pending, and counters')


def eval_replay(cfg, out, bindings, fold, day, arm):
    req(day in run.parent.days(fold, held=True) and arm in ARMS, 'evaluation roster')
    produced = producer(run.stage_name('evaluate', fold, day, arm), bindings)
    source = run.inputs(cfg, bindings)
    utility_path = BASE / run.stage_name('fit', fold, arm=arm) / 'model.json'
    bindings.append(file_evidence(utility_path, purpose='saved new utility model'))
    utility = json.loads(utility_path.read_text()); head = task_model(source, fold, bindings)
    oldcfg, _ = run.parent.cfgload(); on, off, labels, scored = run.parent.load_source(oldcfg, bindings)
    pair = run.pair(source, fold); lo, hi = day*8640, (day+1)*8640
    trace_dir = BASE / run.stage_name('evaluate', fold, day, arm)
    fields = load_npz(trace_dir/'snapshot_fields.npz', bindings, 'producer receiver fields')
    rows = load_npz(trace_dir/'rows.npz', bindings, 'producer held onset rows')
    boundary = load_npz(trace_dir/'boundary.npz', bindings, 'producer pre-source boundaries')
    costs = load_npz(trace_dir/'costs.npz', bindings, 'producer all-tick costs')
    saved_p = load_npz(trace_dir/'probabilities.npz', bindings, 'producer held probabilities')
    jobs = json.loads(gzip.decompress((trace_dir/'trace_jobs.json.gz').read_bytes()))
    controls = json.loads(gzip.decompress((trace_dir/'controls.json.gz').read_bytes()))
    ref, modes, contexts, expected_controls = old.RefState(lo, pair), [], [], []
    totals = {key: 0 for key in costs}
    req(len(jobs) == 8640, 'all source ticks')
    for local in range(8640):
        if local % 30 == 0:
            context = old.projection.receiver_features(ref.snapshot())[0]
            mode = int(score(utility, context[None])[0] > 0)
            contexts.append(context); modes.append(mode)
        ref_jobs, _, _ = ref.step(on[lo+local], off[lo+local], modes[-1], True)
        same_jobs(ref_jobs, jobs[local])
        if ref.last_control: expected_controls.append([local, ref.last_control.hex()])
        snapshot = ref.snapshot()
        for key, expected in snapshot.items():
            req(fields[key].dtype == expected.dtype and np.array_equal(fields[key][local], expected[0]), 'all paid receiver field '+key)
        for key, value in ref.last_costs.items():
            req(int(costs[key][local]) == value, 'all cost fields '+key); totals[key] += value
    req(controls == expected_controls, 'canonical six-byte controls')
    expected_ticks = lo + np.flatnonzero(scored[lo:hi])
    req(np.array_equal(rows['scene_ticks'], expected_ticks) and np.array_equal(rows['target_ids_private'], labels[expected_ticks]), 'held private rows/labels')
    req(np.array_equal(rows['features'], old.projection.receiver_features(fields, expected_ticks-lo)), 'all 806 post-delivery features')
    req(np.array_equal(boundary['features'], np.asarray(contexts)) and np.array_equal(boundary['scene_ticks'], np.arange(lo, hi, 30)) and
        np.array_equal(boundary['modes'], np.asarray(modes, np.uint8)), 'own pre-source utility modes')
    req((trace_dir/'final_state.bin').read_bytes() == ref.final_bytes() and produced['next_tick'] == hi, 'all31 final serialized state')
    calls = len(modes)
    totals.update(logical_task_readout_MACs=8640*806*11, utility_decision_calls=calls, utility_prediction_MACs=806*calls,
                  utility_scaler_subtractions=806*calls, utility_scaler_divisions=806*calls, utility_bias_adds=calls, utility_comparisons=calls)
    req(totals == produced['costs'] and produced['analytical_private_state_bytes'] == 146 and produced['analytical_host_state_bytes'] == 147,
        'complete cost/state accounting')
    req(produced['task_model_scaler_bytes_float64'] == 83912 and produced['utility_model_scaler_bytes_float64'] == 19352, 'model storage accounting')
    probabilities = old.task_probabilities(head, rows['features'])
    req(np.allclose(saved_p['probabilities'], probabilities, rtol=2e-12, atol=2e-13) and
        np.array_equal(saved_p['target_ids_private'], rows['target_ids_private']), 'same frozen deployment task head probabilities')
    quality = old.metric(rows['target_ids_private'], probabilities)
    close(quality,produced['metrics'],'fixed eleven-class held metrics')
    caps = all(totals[key] == 0 for key in ('B12_overflows', 'individual_recipient_B12_overflows', 'aggregate_RX_cap_overflows'))
    return {'fold': fold, 'day': day, 'arm': arm, 'all_source_state_wire_receiver_calendar_costs_exact': True,
            'all_probabilities_and_metrics_exact': True, 'all_caps_exact': True, 'caps_satisfied': caps, 'metrics': quality, 'costs': totals,
            'boundary_modes': modes, 'source_time_model': 'independent RefState and projection; no production sender/receiver state'}


def manipulation(cfg, bindings, fold, day):
    values = {}
    for arm in ARMS:
        producer(run.stage_name('teacher', fold, day, arm), bindings)
        rows = load_npz(BASE/run.stage_name('teacher', fold, day, arm)/'teacher_rows.npz', bindings, 'teacher per-onset losses')
        zero, one = rows['mode'] == 0, rows['mode'] == 1
        req(np.array_equal(rows['scene_ticks'][zero], rows['scene_ticks'][one]) and
            np.array_equal(rows['target_selected_mask'][zero], rows['target_selected_mask'][one]), 'paired teacher branch rows')
        values[arm] = (rows['scene_ticks'][zero], rows['target_selected_mask'][zero], rows['nll'][zero]-rows['nll'][one])
    tick, mask, excluded = values['excluded']; other_tick, other_mask, included = values['included']
    req(np.array_equal(tick, other_tick) and np.array_equal(mask, other_mask), 'paired arm exposure groups')
    return [{'fold': fold, 'day': day, 'group': group, 'onsets': int(group_mask.sum()),
             'G_excluded_nats_per_onset': float(excluded[group_mask].mean()) if group_mask.any() else None,
             'G_included_nats_per_onset': float(included[group_mask].mean()) if group_mask.any() else None,
             'G_excluded_minus_included_nats_per_onset': float((excluded[group_mask]-included[group_mask]).mean()) if group_mask.any() else None}
            for group, group_mask in (('selected_target_ids', mask), ('other_target_ids', ~mask))]


def summary(cfg, out, bindings):
    # The 26 learning proofs use their dedicated independent implementation.
    for fold in (0, 1):
        replay_prior(name('roster', fold), bindings)
        for day in run.parent.days(fold):
            for arm in ARMS: replay_prior(name('teacher', fold, day, arm), bindings)
        for arm in ARMS: replay_prior(name('fit', fold, arm=arm), bindings)
    reports = {arm: [] for arm in ARMS}
    for arm in ARMS:
        for fold in (0, 1):
            for day in run.parent.days(fold, held=True):
                proof = replay_prior(name('evaluate', fold, day, arm), bindings)
                req(proof['all_source_state_wire_receiver_calendar_costs_exact'] and proof['all_probabilities_and_metrics_exact'] and proof['all_caps_exact'], 'required evaluation proof')
                reports[arm].append(proof)
    table = []
    for arm in ARMS:
        probs, ys, costs = [], [], {}
        for report in reports[arm]:
            path = BASE/run.stage_name('evaluate', report['fold'], report['day'], arm)/'probabilities.npz'
            value = load_npz(path, bindings, 'verified held probabilities'); probs.append(value['probabilities']); ys.append(value['target_ids_private'])
            for key, item in report['costs'].items(): costs[key] = costs.get(key, 0) + item
        y, probability = np.concatenate(ys), np.concatenate(probs); req(len(y) == 350, 'all held onsets once per arm')
        table.append({'arm': arm, 'metrics': old.metric(y, probability), 'costs': costs})
    by_arm = {row['arm']: row for row in table}; deltas = []
    for fold in (0, 1):
        means = {arm: sum(r['metrics']['NLL_nats_per_onset']*r['metrics']['onsets'] for r in reports[arm] if r['fold'] == fold) /
                 sum(r['metrics']['onsets'] for r in reports[arm] if r['fold'] == fold) for arm in ARMS}
        deltas.append(means['included'] - means['excluded'])
    caps = all(r['costs'][key] == 0 for rows in reports.values() for r in rows for key in
               ('B12_overflows', 'individual_recipient_B12_overflows', 'aggregate_RX_cap_overflows'))
    manip = [row for fold in (0, 1) for day in run.parent.days(fold) for row in manipulation(cfg, bindings, fold, day)]
    parent_summary = run.inputs(cfg, bindings).report('summarize')
    contrasts = {arm: {row['policy']: {'NLL_gain_control_minus_arm_nats_per_onset': row['NLL_nats_per_onset']-by_arm[arm]['metrics']['NLL_nats_per_onset'],
                                        'macroF1_arm_minus_control': by_arm[arm]['metrics']['macroF1']-row['macroF1'],
                                        'TX_arm_minus_control_bytes': by_arm[arm]['costs']['TX_bytes']-row['TX_bytes'],
                                        'RX_arm_minus_control_bytes': by_arm[arm]['costs']['RX_bytes']-row['RX_bytes']}
                       for row in parent_summary['table']} for arm in ARMS}
    result = {'table': table, 'pooled_NLL_included_minus_excluded': by_arm['included']['metrics']['NLL_nats_per_onset']-by_arm['excluded']['metrics']['NLL_nats_per_onset'],
              'fold_NLL_included_minus_excluded': deltas, 'both_fold_direction_strictly_positive': bool(all(value > 0 for value in deltas)),
              'resource_cap_gate': caps, 'primary_protocol_improvement_gate': bool(caps and all(value > 0 for value in deltas)),
              'all_required_proofs_complete': True, 'teacher_manipulation': manip,
              'retained616_controls_and_unforced_contrasts': contrasts, 'parent616_baseline_preserved_negative': True,
              'claim_boundary': 'independent replay of conditional size-matched teacher-data exposure; not pure label-reuse causality, role, int8, novelty, or confirmation'}
    producer_summary = producer('summarize', bindings)
    req(producer_summary['primary_protocol_improvement_gate'] is None, 'producer gate must await replay')
    close(deltas,producer_summary['fold_NLL_included_minus_excluded'],'fold NLL contrasts')
    req(producer_summary['resource_cap_gate']==caps and producer_summary['numerical_protocol_improvement_gate']==result['primary_protocol_improvement_gate'],'producer numerical gate')
    close(result['pooled_NLL_included_minus_excluded'],producer_summary['pooled_NLL_included_minus_excluded'],'pooled NLL contrast')
    close(manip,producer_summary['teacher_manipulation'],'paired teacher manipulation')
    close(contrasts,producer_summary['retained616_controls_and_unforced_contrasts'],'all six controls')
    for row in table:
        saved=next(v for v in producer_summary['table'] if v['arm']==row['arm'])
        close(row['metrics'],{k:saved[k] for k in row['metrics']},'pooled11class metrics')
        close(row['costs'],saved['costs'],'pooled all costs')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage', choices=('evaluate', 'summarize'))
    parser.add_argument('--fold', type=int, choices=(0, 1)); parser.add_argument('--day', type=int, choices=range(10)); parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args(); req(all((args.stage=='evaluate')==(v is not None) for v in (args.fold,args.day,args.arm)),'stage arguments')
    resources.establish_resources(); gate = resources.resource_gate(); cfg, _ = run.cfgload(); head, dirty = repository_state(ROOT)
    provenance = {'commit': head, 'git_status': dirty.splitlines(), 'argv': sys.argv, 'python': sys.version, 'numpy': np.__version__,
                  'config_sha256': sha(CONFIG), 'module_sha256': {item: hashlib.sha256(committed_bytes(ROOT/item, ROOT, head)).hexdigest() for item in MODULES}}
    out_name = name(args.stage, args.fold, args.day, args.arm); out = BASE/out_name; req(not out.exists(), 'append-only replay')
    out.mkdir(parents=True); bindings = [file_evidence(ROOT/item, purpose='committed independent verifier helper') for item in MODULES]
    report = {'schema': 'autorole.casas.teacher-exposure-independent-replay.v1', 'stage': out_name, 'complete': False, 'resources': gate, 'provenance': provenance, 'input_bindings': bindings}; started = time.monotonic()
    try: report.update(eval_replay(cfg, out, bindings, args.fold, args.day, args.arm) if args.stage == 'evaluate' else summary(cfg, out, bindings), complete=True)
    except Exception as error: report['terminal_error'] = type(error).__name__ + ': ' + str(error)
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(path, purpose='independent teacher exposure replay') for path in sorted(out.iterdir()) if path.is_file()])
    if report['elapsed_seconds'] > 25: report.update(complete=False, terminal_error='StageBudgetExceeded')
    req(len(json.dumps(plain(report))) + sum(path.stat().st_size for path in out.iterdir()) <= 8 << 20, 'output cap')
    write_exclusive_json(out/'result.json', plain(report)); print(json.dumps({key: report.get(key) for key in ('stage', 'complete', 'terminal_error')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__': raise SystemExit(main())
