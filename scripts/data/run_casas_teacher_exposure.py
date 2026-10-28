#!/usr/bin/env python3
"""Frozen size-matched comparison of teacher training data inclusion protocols."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import yaml

import audit_casas_paid_lease as audit
import audit_sensorscope_metadata as resources
import casas_lease_io as parent
import run_casas_common_receiver as metrics
from autorole.data.casas_lease_learning import fit_utility
from autorole.models.soft_code import fit_soft, predict_proba
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json
from casas_teacher_roster import select_rosters


ROOT = parent.ROOT
BASE = ROOT / 'outputs/p1r_activity/casas_teacher_exposure_v1'
CONFIG = ROOT / 'configs/tasks/casas_teacher_exposure_v1.yaml'
ARMS = ('excluded', 'included')
MODULES = ('scripts/data/run_casas_teacher_exposure.py', 'scripts/data/casas_teacher_roster.py',
           'scripts/data/audit_casas_paid_lease.py', 'scripts/data/casas_lease_audit_math.py', *parent.MODULES)


def req(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [plain(v) for v in value]
    return value


def cfgload():
    head, dirty = repository_state(ROOT)
    cfg = yaml.safe_load(committed_bytes(CONFIG, ROOT, head))
    req(cfg['schema'] == 'autorole.casas.teacher-exposure.v1' and
        cfg['status'] == 'frozen_exploratory_size_matched_teacher_data_inclusion', 'teacher exposure schema')
    req(cfg['parent_policy']['preserve_primary_gate_false'] is True and
        cfg['fixed']['lease_ticks'] == 30 and cfg['teacher']['arms'] == list(ARMS), 'frozen parent/control roster')
    req(cfg['teacher']['optimizer'] ==
        dict(ridge=.001, maxiter=300, maxfun=500, gtol=1e-8, ftol=1e-14), 'frozen decoder')
    return cfg, {'commit': head, 'git_status': dirty.splitlines(), 'argv': sys.argv, 'python': sys.version,
                 'numpy': np.__version__, 'config_sha256': sha(CONFIG),
                 'module_sha256': {p: hashlib.sha256(committed_bytes(ROOT / p, ROOT, head)).hexdigest() for p in MODULES}}


def stage_name(stage, fold=None, day=None, arm=None):
    return stage + (f'_f{fold}' if fold is not None else '') + (f'_d{day}' if day is not None else '') + (f'_{arm}' if arm else '')


def arrays(source, name, filename):
    return source.arrays(name, filename)


def inputs(cfg, bindings):
    path=ROOT/cfg['parent_audit']['result']
    req(sha(path)==cfg['parent_audit']['sha256'],'qualified617 audit identity')
    proof=json.loads(path.read_text())
    req(proof.get('complete') is True and proof.get('parent616_gate_unchanged_false') is True,'qualified617 audit required')
    bindings.append(file_evidence(path,purpose='independent617 audit motivating protocol'))
    oldcfg,oldprovenance=audit.cfgload()
    req(oldprovenance['config_sha256']==proof['provenance']['config_sha256'],'617 config differs from pinned proof')
    bindings.append(file_evidence(audit.CONFIG,purpose='617 config pinned by motivating audit'))
    return audit.Inputs(oldcfg, bindings)


def rows(source, fold, day, policy):
    value = arrays(source, f'stream_f{fold}_d{day}_{policy}', 'rows.npz')
    req(value['features'].shape[1] == 806 and np.all(value['scene_ticks'] // 8640 == day), 'parent training rows')
    return value


def pair(source, fold):
    report = source.report(f'prepare_f{fold}')
    result = report['selected_pair']
    req(isinstance(result, list) and len(result) == 2 and 0 <= result[0] < result[1] < 31, 'old selected pair')
    return tuple(result)


def prior(name, bindings):
    path = BASE / name / 'result.json'; result = json.loads(path.read_text())
    req(result.get('complete') is True and result.get('stage') == name and
        result['provenance']['config_sha256'] == sha(CONFIG) and
        result['provenance']['module_sha256'] == {p: sha(ROOT / p) for p in MODULES}, 'completed teacher stage')
    for item in (*result.get('artifacts', ()), *result.get('input_bindings', ())): verify_file_evidence(item)
    bindings.append(file_evidence(path, purpose='completed teacher exposure stage ' + name))
    return result


def selected_mask(ticks, selected):
    ticks, selected = np.asarray(ticks, np.int64), np.asarray(selected, np.int64)
    return np.isin(ticks, selected)


def lease_sums(ticks, losses, day):
    """Retain all 288 public leases, including exact zero-onset leases."""
    out = np.zeros(288, np.float64)
    ids = (np.asarray(ticks, np.int64) - int(day) * 8640) // 30
    req(np.all((ids >= 0) & (ids < 288)), 'target-day lease IDs')
    np.add.at(out, ids, np.asarray(losses, np.float64))
    return out


def require_certificate(model):
    req(bool(model['success']) and float(model['gap_upper_bound']) <= 1e-6, 'teacher certificate failed; no retry')


def roster(cfg, out, bindings, fold):
    source = inputs(cfg, bindings); train_days = parent.days(fold)
    reference = [rows(source, fold, day, 'fixed_cyclic') for day in train_days]
    ticks = np.concatenate([value['scene_ticks'] for value in reference])
    req(np.all(np.diff(ticks) > 0), 'five parent training days sorted')
    values = []
    for day in train_days:
        value = select_rosters(ticks, np.asarray(train_days, np.int64), day)
        values.append({'target_day': day, **{key: plain(value[key]) for key in value}})
    write_exclusive_json(out / 'rosters.json', values)
    return {'fold': fold, 'train_days': list(train_days), 'target_days': list(train_days), 'rosters': values,
            'labels_or_features_used_for_roster': False, 'held_labels_used': False}


def read_rosters(fold, bindings):
    report = prior(stage_name('roster', fold), bindings)
    path = BASE / stage_name('roster', fold) / 'rosters.json'; bindings.append(file_evidence(path, purpose='label-free SHA roster'))
    values = json.loads(path.read_text())
    req([item['target_day'] for item in values] == list(parent.days(fold)), 'five roster target days')
    return report, {item['target_day']: item for item in values}


def teacher(cfg, out, bindings, fold, day, arm):
    req(day in parent.days(fold) and arm in ARMS,'outer-training teacher roster')
    source = inputs(cfg, bindings); _, rosters = read_rosters(fold, bindings); roster_value = rosters[day]
    selected = np.asarray(roster_value['excluded_ids' if arm == 'excluded' else 'included_ids'], np.int64)
    xs, ys, selected_ticks = [], [], []
    for policy in parent.POLICIES:
        all_rows = [rows(source, fold, train_day, policy) for train_day in parent.days(fold)]
        merged = {key: np.concatenate([item[key] for item in all_rows]) for key in ('features', 'scene_ticks', 'target_ids_private')}
        mask = selected_mask(merged['scene_ticks'], selected)
        req(int(mask.sum()) == len(selected) and np.array_equal(merged['scene_ticks'][mask], selected), 'same selected IDs per policy')
        xs.append(merged['features'][mask]); ys.append(merged['target_ids_private'][mask]); selected_ticks.append(merged['scene_ticks'][mask])
    X, y = np.concatenate(xs), np.concatenate(ys)
    counts = np.bincount(y, minlength=11)
    req(np.all(counts[y] > 0), 'observed selected labels')
    model = fit_soft(X, np.eye(11)[y], 1. / counts[y], **cfg['teacher']['optimizer'])
    write_exclusive_json(out / 'model.json', plain(model)); require_certificate(model)
    target_rows = rows(source, fold, day, 'fixed_cyclic')
    label_at_tick = {int(tick): int(label) for tick, label in zip(target_rows['scene_ticks'], target_rows['target_ids_private'])}
    branch = arrays(source, f'utility_f{fold}_d{day}', 'branch_rows.npz')
    branch_ticks, branch_modes = branch['scene_ticks_and_mode'].T
    labels = np.asarray([label_at_tick[int(tick)] for tick in branch_ticks], np.int64)
    probabilities = predict_proba(model, branch['features'])
    truth=probabilities[np.arange(len(labels)),labels]
    req(np.isfinite(truth).all() and np.all(truth>0),'unclipped teacher target probability must be positive finite')
    losses = -np.log(truth)
    mode_losses = [lease_sums(branch_ticks[branch_modes == mode], losses[branch_modes == mode], day) for mode in (0, 1)]
    old = arrays(source, f'utility_f{fold}_d{day}', 'targets.npz')
    req(old['features'].shape == (288, 806) and np.array_equal(old['scene_ticks'], np.arange(day * 8640, (day + 1) * 8640, 30)), 'old anchor targets')
    target_mask = selected_mask(target_rows['scene_ticks'], roster_value['selected_target_ids'])
    np.savez_compressed(out / 'targets.npz', features=old['features'], scene_ticks=old['scene_ticks'], onset_counts=old['onset_counts'],
                        losses_cyclic=mode_losses[0], losses_static=mode_losses[1],
                        target_cyclic_minus_static=mode_losses[0] - mode_losses[1])
    np.savez_compressed(out / 'teacher_rows.npz', scene_ticks=branch_ticks, mode=branch_modes, nll=losses,
                        target_selected_mask=np.asarray([target_mask[np.flatnonzero(target_rows['scene_ticks'] == tick)[0]] for tick in branch_ticks], bool))
    return {'fold': fold, 'day': day, 'arm': arm, 'selected_ids': selected.tolist(), 'selected_rows_per_policy': len(selected),
            'rows': len(X), 'class_counts': counts.tolist(), 'success': model['success'], 'gap_upper_bound': model['gap_upper_bound'],
            'teacher_model_sha256': sha(out / 'model.json'), 'target_selected_onsets': int(target_mask.sum()),
            'target_exposed_onsets': int(target_mask.sum()) if arm=='included' else 0,
            'target_other_onsets': int((~target_mask).sum()), 'held_labels_used': False, 'no_class_rescue_or_fit_retry': True}


def fit(cfg, out, bindings, fold, arm):
    inputs(cfg, bindings); xs, targets = [], []
    for day in parent.days(fold):
        report = prior(stage_name('teacher', fold, day, arm), bindings)
        req(report['success'] and report['gap_upper_bound'] <= 1e-6, 'uncertified teacher')
        item = arrays_from_path(BASE / stage_name('teacher', fold, day, arm) / 'targets.npz', bindings, 'teacher lease targets')
        xs.append(item['features']); targets.append(item['target_cyclic_minus_static'])
    X, target = np.concatenate(xs), np.concatenate(targets)
    req(X.shape == (1440, 806) and target.shape == (1440,), 'five target-day lease roster')
    model = fit_utility(X, target)
    req(model['normal_residual_relative_inf'] <= 1e-8, 'utility certificate failed; no retry')
    write_exclusive_json(out / 'model.json', plain(model))
    return {'fold': fold, 'arm': arm, 'rows': len(target), 'normal_equation_relative_residual': model['normal_residual_relative_inf'],
            'objective': model['objective'], 'held_labels_used': False, 'no_retry': True}


def arrays_from_path(path, bindings, purpose):
    bindings.append(file_evidence(path, purpose=purpose))
    with np.load(path, allow_pickle=False) as value: return {key: value[key].copy() for key in value.files}


def all_fits(bindings):
    for fold in (0,1):
        for arm in ARMS:
            fitted=prior(stage_name('fit',fold,arm=arm),bindings)
            req(fitted['normal_equation_relative_residual']<=1e-8,'uncertified predictor')


def evaluate(cfg, out, bindings, fold, day, arm):
    req(day in parent.days(fold,held=True) and arm in ARMS,'outer-held evaluation roster')
    all_fits(bindings)
    source = inputs(cfg, bindings)
    model_path = BASE / stage_name('fit', fold, arm=arm) / 'model.json'; bindings.append(file_evidence(model_path, purpose='frozen new utility model'))
    utility = json.loads(model_path.read_text()); head = source.model(fold, 'task'); oldcfg, _ = parent.cfgload()
    on, off, y, scored = parent.load_source(oldcfg, bindings); net = parent.LeaseNetwork(pair(source, fold), day * 8640)
    trace = parent.write_trace(out, net, on[day*8640:(day+1)*8640], off[day*8640:(day+1)*8640], y[day*8640:(day+1)*8640], scored[day*8640:(day+1)*8640], 'learned', utility)
    data = arrays_from_path(out / 'rows.npz', bindings, 'new learned held rows')
    probabilities = predict_proba(head, data['features']); np.savez_compressed(out / 'probabilities.npz', probabilities=probabilities, target_ids_private=data['target_ids_private'])
    return {**trace, 'fold': fold, 'day': day, 'arm': arm, 'metrics': metrics.metrics(data['target_ids_private'], probabilities),
            'old616_task_head_and_pair': True, 'held_labels_used_for_policy': False}


def summarize(cfg, out, bindings):
    source=inputs(cfg,bindings);retained616=source.report('summarize')
    table,reports=[],{arm:[] for arm in ARMS}
    for arm in ARMS:
        probs,ys=[],[]
        for fold in (0,1):
            for day in parent.days(fold,held=True):
                name=stage_name('evaluate',fold,day,arm)
                report=prior(name,bindings);reports[arm].append(report)
                values=arrays_from_path(BASE/name/'probabilities.npz',bindings,'complete held probabilities')
                probs.append(values['probabilities']);ys.append(values['target_ids_private'])
        y,p=np.concatenate(ys),np.concatenate(probs)
        req(len(y)==350,'all350 private held onsets')
        quality=metrics.metrics(y,p)
        costs={key:sum(row['costs'][key] for row in reports[arm]) for key in reports[arm][0]['costs']}
        table.append({'arm':arm,**quality,'costs':costs,'units':'unitless,nats/onset,bytes,slot-tests'})
    by_arm={row['arm']:row for row in table};fold_deltas=[]
    for fold in (0,1):
        values={arm:sum(row['metrics']['NLL_nats_per_onset']*row['metrics']['onsets'] for row in reports[arm] if row['fold']==fold)/
                    sum(row['metrics']['onsets'] for row in reports[arm] if row['fold']==fold) for arm in ARMS}
        fold_deltas.append(values['included']-values['excluded'])
    caps=all(row['analytical_host_state_bytes']<=247 and all(row['costs'][key]==0 for key in
             ('B12_overflows','individual_recipient_B12_overflows','aggregate_RX_cap_overflows'))
             for rows_ in reports.values() for row in rows_)
    manipulation=[]
    for fold in (0,1):
        for day in parent.days(fold):
            records={}
            for arm in ARMS:
                name=stage_name('teacher',fold,day,arm);prior(name,bindings)
                a=arrays_from_path(BASE/name/'teacher_rows.npz',bindings,'paired teacher manipulation rows')
                m0,m1=a['mode']==0,a['mode']==1
                req(np.array_equal(a['scene_ticks'][m0],a['scene_ticks'][m1]) and
                    np.array_equal(a['target_selected_mask'][m0],a['target_selected_mask'][m1]),'same onset and exposure groups')
                records[arm]=(a['scene_ticks'][m0],a['target_selected_mask'][m0],a['nll'][m0]-a['nll'][m1])
            tick,selected,gex=records['excluded'];ti,si,gin=records['included']
            req(np.array_equal(tick,ti) and np.array_equal(selected,si),'same manipulation rows across arms')
            for group,mask in (('selected_target_ids',selected),('other_target_ids',~selected)):
                manipulation.append({'fold':fold,'day':day,'group':group,'onsets':int(mask.sum()),
                  'G_excluded_nats_per_onset':float(gex[mask].mean()) if mask.any() else None,
                  'G_included_nats_per_onset':float(gin[mask].mean()) if mask.any() else None,
                  'G_excluded_minus_included_nats_per_onset':float((gex[mask]-gin[mask]).mean()) if mask.any() else None})
    contrasts={arm:{row['policy']:{
        'NLL_gain_control_minus_arm_nats_per_onset':row['NLL_nats_per_onset']-by_arm[arm]['NLL_nats_per_onset'],
        'macroF1_arm_minus_control':by_arm[arm]['macroF1']-row['macroF1'],
        'TX_arm_minus_control_bytes':by_arm[arm]['costs']['TX_bytes']-row['TX_bytes'],
        'RX_arm_minus_control_bytes':by_arm[arm]['costs']['RX_bytes']-row['RX_bytes']} for row in retained616['table']} for arm in ARMS}
    result={'table':table,'pooled_NLL_included_minus_excluded':by_arm['included']['NLL_nats_per_onset']-by_arm['excluded']['NLL_nats_per_onset'],
            'fold_NLL_included_minus_excluded':fold_deltas,'both_fold_direction_strictly_positive':bool(all(v>0 for v in fold_deltas)),
            'resource_cap_gate':caps,'numerical_protocol_improvement_gate':bool(caps and all(v>0 for v in fold_deltas)),
            'primary_protocol_improvement_gate':None,'primary_gate_status':'pending_independent_replays',
            'teacher_manipulation':manipulation,'parent616_baseline_preserved_negative':True,
            'retained616_controls_and_unforced_contrasts':contrasts,
            'claim_boundary':'conditional teacher data-inclusion protocol; temporal/class/scaler differences remain; not pure label-reuse causality, role, int8, novelty or confirmation'}
    write_exclusive_json(out/'summary.json',plain(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('roster', 'teacher', 'fit', 'evaluate', 'summarize'))
    parser.add_argument('--fold', type=int, choices=(0, 1)); parser.add_argument('--day', type=int, choices=range(10)); parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args(); req((args.stage != 'summarize') == (args.fold is not None), 'fold arguments')
    req((args.stage == 'teacher' or args.stage == 'evaluate') == (args.day is not None), 'day arguments')
    req((args.stage in ('teacher', 'fit', 'evaluate')) == (args.arm is not None), 'arm arguments')
    resources.establish_resources(); gate = resources.resource_gate(); cfg, provenance = cfgload()
    name = stage_name(args.stage, args.fold, args.day, args.arm); out = BASE / name; req(not out.exists(), 'append-only stage')
    out.mkdir(parents=True); bindings = []; report = {'schema': 'autorole.casas.teacher-exposure-result.v1', 'stage': name, 'complete': False, 'resources': gate, 'provenance': provenance, 'input_bindings': bindings}; started = time.monotonic()
    try:
        if args.stage == 'roster': result = roster(cfg, out, bindings, args.fold)
        elif args.stage == 'teacher': result = teacher(cfg, out, bindings, args.fold, args.day, args.arm)
        elif args.stage == 'fit': result = fit(cfg, out, bindings, args.fold, args.arm)
        elif args.stage == 'evaluate': result = evaluate(cfg, out, bindings, args.fold, args.day, args.arm)
        else: result = summarize(cfg, out, bindings)
        report.update(result, complete=True)
    except Exception as error: report['terminal_error'] = type(error).__name__ + ': ' + str(error)
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(path, purpose='teacher exposure artifact') for path in sorted(out.iterdir()) if path.is_file()])
    if report['elapsed_seconds'] > 25: report.update(complete=False, terminal_error='StageBudgetExceeded')
    req(len(json.dumps(plain(report))) + sum(path.stat().st_size for path in out.iterdir()) <= 8 << 20, 'output cap')
    write_exclusive_json(out / 'result.json', plain(report)); print(json.dumps({key: report.get(key) for key in ('stage', 'complete', 'terminal_error')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
