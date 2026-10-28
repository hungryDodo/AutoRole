#!/usr/bin/env python3
"""Post-hoc frozen-artifact valuation, forecast, and anchor audit; no fitting."""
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

import audit_sensorscope_metadata as resources
import casas_lease_io as parent
import casas_lease_audit_math as maths
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json

ROOT = parent.ROOT
BASE = ROOT/'outputs/p1r_activity/casas_lease_audit_v1'
CONFIG = ROOT/'configs/tasks/casas_lease_audit_v1.yaml'
MODULES = ('scripts/data/audit_casas_paid_lease.py', 'scripts/data/casas_lease_audit_math.py',
           'scripts/data/casas_lease_io.py', 'src/autorole/models/soft_code.py',
           'src/autorole/data/casas_lease_learning.py', 'src/autorole/utils/provenance.py')


def req(ok, message):
    if not ok: raise ValueError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    return value


def cfgload():
    head, dirty = repository_state(ROOT)
    cfg = yaml.safe_load(committed_bytes(CONFIG, ROOT, head))
    req(cfg['schema'] == 'autorole.casas.lease-audit.v1' and cfg['status'] == 'frozen_posthoc_retained_artifact_audit_no_fits', 'audit protocol')
    req(cfg['readout']['train_policies'] == list(parent.POLICIES) and cfg['readout']['held_policies'] == [*parent.POLICIES, 'learned'], 'frozen policy roster')
    return cfg, {'commit': head, 'git_status': dirty.splitlines(), 'argv': sys.argv,
                 'python': sys.version, 'numpy': np.__version__, 'config_sha256': sha(CONFIG),
                 'module_sha256': {p: hashlib.sha256(committed_bytes(ROOT/p, ROOT, head)).hexdigest() for p in MODULES}}


class Inputs:
    """Authenticate the parent and exact consumed files before decoding arrays."""

    def __init__(self, cfg, bindings):
        self.bindings, self.seen, self.reports = bindings, set(), {}
        path = ROOT/cfg['parent']['result']
        req(path.is_file() and sha(path) == cfg['parent']['sha256'], 'parent final proof identity')
        proof = json.loads(path.read_text())
        req(proof.get('complete') is True and proof.get('all_required_proofs_complete') is True and
            proof.get('primary_predictability_gate') is False, 'qualified negative parent required')
        self.expected = {}
        for item in proof['input_bindings']:
            key = str(Path(item['path']).resolve())
            if key in self.expected:
                req((item['sha256'], item['size_bytes']) == (self.expected[key]['sha256'], self.expected[key]['size_bytes']), 'conflicting parent bindings')
            self.expected[key] = item
        self.bind(path, 'fully qualified frozen parent result')

    def bind(self, path, purpose):
        path = Path(path)
        req(path.resolve().is_relative_to(ROOT), 'input escapes repository')
        if str(path) not in self.seen:
            self.bindings.append(file_evidence(path, purpose=purpose)); self.seen.add(str(path))

    def report(self, name):
        if name not in self.reports:
            path = parent.BASE/name/'result.json'
            req(str(path.resolve()) in self.expected, 'consumed report absent from qualified parent')
            verify_file_evidence(self.expected[str(path.resolve())])
            self.reports[name] = parent.prior(name, self.bindings)
        return self.reports[name]

    def arrays(self, name, filename):
        self.report(name)
        path = parent.BASE/name/filename; self.bind(path, 'frozen parent arrays '+name+'/'+filename)
        with np.load(path, allow_pickle=False) as z: return {k: z[k].copy() for k in z.files}

    def model(self, fold, kind):
        name = f'fit_{kind}_f{fold}'; report = self.report(name)
        req((report.get('success') and report.get('gap_upper_bound', 1) <= 1e-6) if kind == 'task'
            else report['normal_equation_relative_residual'] <= 1e-8, 'parent model certificate')
        path = parent.BASE/name/'model.json'; self.bind(path, 'frozen '+kind+' model')
        return json.loads(path.read_text())


def collect(cfg, bindings, fold):
    source = Inputs(cfg, bindings)
    head, utility = source.model(fold, 'task'), source.model(fold, 'utility')
    groups = {}
    for split, policies in (('train', parent.POLICIES), ('held', (*parent.POLICIES, 'learned'))):
        groups[split] = {}
        for policy in policies:
            rows = [source.arrays(f'{"stream" if split == "train" else "evaluate"}_f{fold}_d{day}_{policy}', 'rows.npz')
                    for day in parent.days(fold, held=split == 'held')]
            groups[split][policy] = {key: np.concatenate([r[key] for r in rows]) for key in ('features', 'scene_ticks', 'target_ids_private')}
            req(np.all(np.diff(groups[split][policy]['scene_ticks']) > 0), 'sorted unique private onsets')
        reference = groups[split]['fixed_cyclic']
        for rows in groups[split].values():
            req(np.array_equal(rows['scene_ticks'], reference['scene_ticks']) and
                np.array_equal(rows['target_ids_private'], reference['target_ids_private']), 'same private onsets and labels')
    targets, branches = [], []
    for day in parent.days(fold):
        name = f'utility_f{fold}_d{day}'
        targets.append(source.arrays(name, 'targets.npz')); branches.append(source.arrays(name, 'branch_rows.npz'))
    target = {key: np.concatenate([r[key] for r in targets]) for key in targets[0]}
    branch = {key: np.concatenate([r[key] for r in branches]) for key in branches[0]}
    boundary = {}
    for policy in ('fixed_cyclic', 'learned'):
        rows = [source.arrays(f'evaluate_f{fold}_d{day}_{policy}', 'boundary.npz') for day in parent.days(fold, held=True)]
        boundary[policy] = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    req(np.array_equal(boundary['fixed_cyclic']['scene_ticks'], boundary['learned']['scene_ticks']), 'identical public boundaries')
    return {'groups': groups, 'head': head, 'utility': utility, 'target': target, 'branch': branch, 'boundary': boundary}


def csv_write(path, rows):
    req(bool(rows), 'nonempty table')
    with path.open('x', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def fold_audit(cfg, out, bindings, fold):
    data = collect(cfg, bindings, fold)
    arrays, quality, classes, means = {}, [], [], {}
    train_y = data['groups']['train']['fixed_cyclic']['target_ids_private']
    support = np.bincount(train_y, minlength=11)
    for split, policies in data['groups'].items():
        means[split] = {}
        for policy, rows in policies.items():
            y, x, ticks = (rows[k] for k in ('target_ids_private', 'features', 'scene_ticks'))
            losses = maths.nll(data['head'], x, y); prefix = split+'__'+policy
            arrays.update({prefix+'__nll': losses, prefix+'__y': y, prefix+'__ticks': ticks})
            means[split][policy] = float(losses.mean())
            quality.append({'fold': fold, 'split': split, 'policy': policy, 'onsets': len(y), 'NLL_nats_per_onset': float(losses.mean()),
                            'source': 'nll_rows.npz', 'source_fields': prefix+'__nll', 'direction': 'lower_is_better', 'units': 'nats/onset'})
            for c in range(11):
                mask = y == c
                classes.append({'fold': fold, 'split': split, 'policy': policy, 'class_id': c, 'training_unique_class_onsets': int(support[c]),
                                'scored_class_onsets': int(mask.sum()), 'NLL_nats_per_class_onset': float(losses[mask].mean()) if mask.any() else None,
                                'source_fields': prefix+'__y,'+prefix+'__nll', 'units': 'onsets,nats/class-onset'})
    np.savez_compressed(out/'nll_rows.npz', **arrays)
    csv_write(out/'readout.csv', quality); csv_write(out/'class_support.csv', classes)
    gtrain = means['train']['fixed_cyclic']-means['train']['fixed_static']
    gheld = means['held']['fixed_cyclic']-means['held']['fixed_static']
    target = data['target']
    forecast = maths.forecast(data['utility'], target['features'], target['target_cyclic_minus_static'],
                              target['losses_cyclic'], target['losses_static'], target['onset_counts'])
    np.savez_compressed(out/'forecast.npz', **forecast['arrays'], scene_ticks=target['scene_ticks'])
    boundary = data['boundary']
    anchor = maths.anchor(data['utility'], boundary['fixed_cyclic']['features'], boundary['learned']['features'], boundary['learned']['modes'])
    np.savez_compressed(out/'anchor.npz', **anchor['arrays'], scene_ticks=boundary['learned']['scene_ticks'])
    branch = data['branch']; branch_x, branch_nll = {}, {}
    for mode, policy in ((0, 'fixed_cyclic'), (1, 'fixed_static')):
        index = branch['scene_ticks_and_mode'][:, 1] == mode
        rows = data['groups']['train'][policy]
        req(np.array_equal(branch['scene_ticks_and_mode'][index, 0], rows['scene_ticks']), 'branch to training onset alignment')
        branch_x[mode] = branch['features'][index]
        branch_nll[mode] = maths.nll(data['head'], branch_x[mode], rows['target_ids_private'])
        req(abs(float(branch_nll[mode].sum())-float(target['losses_cyclic' if mode == 0 else 'losses_static'].sum())) <= 1e-9, 'task loss target sum consistency')
    state = maths.state_support(branch_x[0], branch_x[1], data['groups']['train']['fixed_cyclic']['features'], data['groups']['train']['fixed_static']['features'])
    np.savez_compressed(out/'state_support.npz', **state['arrays'], cyclic_branch_nll=branch_nll[0], static_branch_nll=branch_nll[1],
                        scene_ticks=data['groups']['train']['fixed_cyclic']['scene_ticks'])
    return {'fold': fold, 'readout': {'G_train_nats_per_onset': gtrain, 'G_held_nats_per_onset': gheld,
                                     'G_change_nats_per_onset': gheld-gtrain, 'relative_cyclic_optimism_pattern': bool(gheld > gtrain),
                                     'policy_means': means, 'training_unique_class_counts': support.tolist()},
            'forecast': forecast['stats'], 'anchor': anchor['stats'], 'state_support': state['stats'], 'readout_rows': quality, 'class_rows': classes,
            'alignment_scope': 'same-tick control trajectory only; not absence from all teacher training feature support',
            'branch_NLL_nats_per_onset': {'cyclic': float(branch_nll[0].mean()), 'static': float(branch_nll[1].mean())},
            'scope': 'post-hoc frozen artifact diagnostic; no new fit, causal identification, gate change or held conditional regret'}


def prior(name, bindings):
    path = BASE/name/'result.json'; r = json.loads(path.read_text())
    req(r.get('complete') is True and r['schema'] == 'autorole.casas.lease-audit-result.v1' and r['stage'] == name, 'audit report identity')
    if name.startswith('fold'):
        req(name in ('fold0','fold1') and r['fold'] == int(name[-1]), 'audit fold identity')
    req(r['provenance']['config_sha256'] == sha(CONFIG) and
        r['provenance']['module_sha256'] == {p: sha(ROOT/p) for p in MODULES}, 'changed audit stage')
    for item in (*r['artifacts'], *r['input_bindings']): verify_file_evidence(item)
    bindings.append(file_evidence(path, purpose='complete audit stage '+name))
    return r


def summarize(cfg, out, bindings):
    rows = [prior('fold'+str(f), bindings) for f in (0, 1)]
    req({r['fold'] for r in rows} == {0,1}, 'both distinct outer folds required')
    patterns = [r['readout']['relative_cyclic_optimism_pattern'] for r in rows]
    disagreements = sum(r['anchor']['disagreement_count'] for r in rows)
    result = {'folds': [{k: r[k] for k in ('fold','readout','forecast','anchor','state_support','branch_NLL_nats_per_onset')} for r in rows],
              'relative_cyclic_optimism_lacks_support_on_both_folds': not any(patterns),
              'anchor_action_sensitivity_rejected': disagreements == 0,
              'anchor_action_disagreements': disagreements, 'parent616_gate_unchanged_false': True,
              'claim_boundary': 'descriptive patterns do not identify self-fit causality, harmful distribution shift, held conditional regret or paper mechanism',
              'next_design_requires': 'cause-specific falsifier and size-matched control; no retuning of616'}
    csv_write(out/'readout.csv', [v for r in rows for v in r['readout_rows']])
    csv_write(out/'class_support.csv', [v for r in rows for v in r['class_rows']])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('stage', choices=('fold','summarize'))
    parser.add_argument('--fold', type=int, choices=(0,1)); args = parser.parse_args()
    req((args.stage == 'fold') == (args.fold is not None), 'fold arguments')
    resources.establish_resources(); gate = resources.resource_gate()
    cfg, provenance = cfgload(); name = 'fold'+str(args.fold) if args.stage == 'fold' else 'summarize'
    out = BASE/name; req(not out.exists(), 'append-only audit stage'); out.mkdir(parents=True)
    bindings = []; report = {'schema':'autorole.casas.lease-audit-result.v1','stage':name,'complete':False,
                             'resources':gate,'provenance':provenance,'input_bindings':bindings}
    started = time.monotonic()
    try:
        Inputs(cfg, bindings)
        report.update(fold_audit(cfg,out,bindings,args.fold) if args.stage == 'fold' else summarize(cfg,out,bindings), complete=True)
    except Exception as error: report['terminal_error'] = type(error).__name__+': '+str(error)
    report.update(elapsed_seconds=time.monotonic()-started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p,purpose='frozen-artifact audit') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds'] > 25: report.update(complete=False,terminal_error='StageBudgetExceeded')
    req(len(json.dumps(plain(report)))+sum(p.stat().st_size for p in out.iterdir()) <= 8 << 20, 'audit output cap')
    write_exclusive_json(out/'result.json', plain(report)); print(json.dumps({k:report.get(k) for k in ('stage','complete','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__ == '__main__': raise SystemExit(main())
