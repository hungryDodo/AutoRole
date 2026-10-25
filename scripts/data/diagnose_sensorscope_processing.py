#!/usr/bin/env python3
"""Post-hoc descriptive attribution on the unchanged consumed F0 evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import yaml
import prepare_sensorscope_processing as preparation
from autorole.utils.provenance import committed_bytes, repository_state, file_evidence

ROOT = preparation.ROOT
CONFIG = ROOT / 'configs/tasks/sensorscope_processing_diagnosis_v1.yaml'
BASE = ROOT / 'outputs/p1r_spatial/sensorscope_processing_diagnosis_v1'


def diagnose(means, station_ids, fit_bins, trace, hindsight_ids, tolerance=1e-12):
    """Observe existing trajectories without rerunning or changing any policy.

    A one-step cache alternative is an attribution, not a policy trajectory: its
    unselected current value is visible only to this evaluator and is unpaid.
    """
    ids = list(map(int, station_ids)); x = np.asarray(means, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(ids) or not 0 < fit_bins < len(x):
        raise ValueError('matrix/fit identity')
    n = len(x) - fit_bins
    if trace['actions'].shape != (n, 2) or trace['cache_before'].shape != (n, len(ids)) or trace['age_before'].shape != (n, len(ids)):
        raise ValueError('trace identity')
    positions = {node:i for i,node in enumerate(ids)}
    chosen_static = [positions[node] for node in hindsight_ids]
    owner = min(range(len(ids)), key=lambda j:(trace['cache_before'][0,j], ids[j]))
    partitions = {key:{'bins':0, 'missed_minimum_celsius_bin_sum':0.0} for key in ('no_minimizer_requeried_since_fit','minimizer_previously_requeried_in_development')}
    frequency = {key:{str(node):0 for node in ids} for key in ('fit','development')}
    pair_covers = {'fit':0,'development':0}; eligible_counts = {'fit':0,'development':0}
    transition_count = 0; runs = 0; previous = None; previous_t = None
    positive = []; loss_sum = 0.; age_values = []; displacement_bins = 0; displacement_gain = 0.
    missing_reports = 0; unscored_bins = 0; unscored_with_missing = 0; owner_changes = 0
    for t,row in enumerate(x):
        valid = bool(np.isfinite(row).all()); phase = 'fit' if t < fit_bins else 'development'
        if valid:
            low = float(row.min()); targets = np.flatnonzero(row <= low + tolerance)
            canonical = min(targets, key=lambda j:ids[j]); frequency[phase][str(ids[canonical])] += 1
            eligible_counts[phase] += 1; pair_covers[phase] += int(any(j in chosen_static for j in targets))
        if t < fit_bins: continue
        step = t - fit_bins; chosen = [positions[int(node)] for node in trace['actions'][step]]
        if len(set(chosen)) != 2 or owner not in chosen:
            raise ValueError('H2 paid owner/action identity')
        selected = row[chosen]; cached = trace['cache_before'][step]; age = trace['age_before'][step]
        if (age < 1).any(): raise ValueError('age must precede current report')
        if not valid:
            unscored_bins += 1; missing_reports += int((~np.isfinite(selected)).sum())
            unscored_with_missing += int(not np.isfinite(selected).all())
        else:
            if previous_t != t-1 or previous != int(ids[canonical]): runs += 1
            if previous_t == t-1: transition_count += int(previous != int(ids[canonical]))
            previous = int(ids[canonical]); previous_t = t
            loss = float(selected.min() - low)
            assert loss >= -tolerance
            loss = max(loss,0.); loss_sum += loss
            if loss > tolerance:
                latest_seen = max(int(t-age[j]) for j in targets)
                category = 'no_minimizer_requeried_since_fit' if latest_seen < fit_bins else 'minimizer_previously_requeried_in_development'
                partitions[category]['bins'] += 1; partitions[category]['missed_minimum_celsius_bin_sum'] += loss
                age_values.append(t-latest_seen); positive.append(step)
            alternative = min((j for j in range(len(ids)) if j != owner), key=lambda j:(cached[j],ids[j]))
            actual_probe = next(j for j in chosen if j != owner)
            gain = float(selected.min() - min(row[owner],row[alternative]))
            if alternative != actual_probe and gain > tolerance:
                displacement_bins += 1; displacement_gain += gain
        available = [(float(row[j]),ids[j],j) for j in chosen if np.isfinite(row[j])]
        if available:
            new_owner = min(available)[2]; owner_changes += int(owner != new_owner); owner = new_owner
    assert sum(p['bins'] for p in partitions.values()) == len(positive)
    assert abs(sum(p['missed_minimum_celsius_bin_sum'] for p in partitions.values())-loss_sum) <= max(tolerance,len(x)*tolerance)
    return {'status':'POSTHOC_DESCRIPTION_NOT_POLICY_OR_PHYSICAL_CAUSE','scored_bins':eligible_counts['development'],
            'executed_bins':n,'positive_loss_bins':len(positive),'mean_missed_minimum_celsius':loss_sum/eligible_counts['development'] if eligible_counts['development'] else None,
            'missed_minimum_celsius_bin_sum':loss_sum,'positive_loss_partition':partitions,
            'canonical_minimizer_frequency':frequency,'admissible_bins':eligible_counts,
            'hindsight_pair_ids':hindsight_ids,'hindsight_pair_contains_any_current_minimizer_bins':pair_covers,
            'adjacent_admissible_minimizer_changes':transition_count,'admissible_canonical_minimizer_runs':runs,
            'paid_H2_owner_changes':owner_changes,'unscored_bins':unscored_bins,'unscored_bins_with_selected_missing':unscored_with_missing,
            'selected_missing_report_events_on_unscored_bins':missing_reports,
            'most_recent_minimizer_paid_age_on_positive_loss_bins':{'count':len(age_values),'median_bins':float(np.median(age_values)) if age_values else None,'maximum_bins':max(age_values) if age_values else None},
            'same_cache_one_step_alternative':{'improving_bins':displacement_bins,'positive_improvement_celsius_bin_sum':displacement_gain,
              'scope':'Evaluator-only one-step attribution; unpaid alternative current values, no changed future cache/actions/costs, not deployable utility.'}}


def load_arrays(report, basename):
    binding = next(a for a in report['artifacts'] if Path(a['path']).name == basename)
    path = Path(binding['path']); path = path if path.is_absolute() else ROOT/path
    if path.stat().st_size != binding['size_bytes'] or preparation.sha(path.read_bytes()) != binding['sha256']:
        raise ValueError('input array SHA/size')
    with np.load(path, allow_pickle=False) as stored:
        return {k:stored[k].copy() for k in stored.files}, file_evidence(path, purpose='opened_F0_array')


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path)
    args = parser.parse_args(); head,dirty = repository_state(ROOT)
    raw = committed_bytes(CONFIG,ROOT,head); cfg = yaml.safe_load(raw)
    if cfg['status'] != 'frozen_posthoc_consumed_development_analysis': raise ValueError('unfrozen diagnosis')
    source = committed_bytes(Path(__file__),ROOT,head)
    out = (args.output or BASE/'analysis').absolute()
    if out.parent != BASE or out.name not in ('analysis','analysis_recovery1'): raise ValueError('fixed output stage')
    out = preparation.deployment.output_guard(out); out.mkdir(parents=True,exist_ok=False); started=time.monotonic()
    report = {'schema':'autorole.sensorscope.processing-diagnosis.v1','complete':False,
              'provenance':{'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),
                 'config_sha256':preparation.sha(raw),'source_sha256':preparation.sha(source),
                 'module_sha256':{name:preparation.sha(committed_bytes(ROOT/name,ROOT,head)) for name in preparation.SOURCES},
                 'argv':sys.argv,'runtime':{'python':sys.version,'numpy':np.__version__,'pyyaml':yaml.__version__}},
              'new_source_weather_values_read':False,'original_F0_scores_gates_or_protocol_changed':False}
    try:
        report['resources'] = preparation.resources()
        parent = {k:preparation.bound_json(v) for k,v in cfg['inputs'].items()}
        if not all(r['complete'] for r in parent.values()): raise ValueError('incomplete F0 evidence')
        original_cfg = yaml.safe_load(committed_bytes(preparation.CONFIG,ROOT,head))
        if preparation.sha(committed_bytes(preparation.CONFIG,ROOT,head)) != parent['evaluation']['provenance']['config_sha256']:
            raise ValueError('original F0 protocol changed')
        data,a = load_arrays(parent['prepared'],'prepared.npz'); stored,b = load_arrays(parent['evaluation'],'trajectories.npz')
        if data['station_ids'].tolist() != original_cfg['source']['station_ids'] or data['dates'].tolist() != original_cfg['source']['fit_dates']+original_cfg['source']['development_dates'] or int(data['fit_bins']) != 1008:
            raise ValueError('original matrix identity')
        if not (np.isfinite(data['means']).all(axis=1).reshape(14,144).sum(axis=1) >= 116).all():
            raise ValueError('original quality gate')
        trace = {k:stored['retain_colder_cyclic_probe___'+k] for k in ('actions','cache_before','age_before')}
        ref = next(r for r in parent['evaluation']['static_pairs'] if r['name']==parent['evaluation']['hindsight_best_development_static_pair'])
        result = diagnose(data['means'],data['station_ids'],int(data['fit_bins']),trace,ref['station_ids'],cfg['analysis']['tolerance_celsius'])
        expected = parent['evaluation']['profiles']['retain_colder_cyclic_probe']['metrics']
        if result['scored_bins'] != expected['scored_bins'] or abs(result['mean_missed_minimum_celsius']-expected['mean_missed_minimum_celsius']) > 1e-12:
            raise ValueError('unchanged F0 metric identity')
        report.update(complete=True,diagnosis=result,input_bindings=[*cfg['inputs'].values(),a,b],
                      interpretation='Post-hoc on consumed development; diagnoses recorded identities and paid trace, not sensor physical cause, new candidate success or independent confirmation.')
    except Exception as error: report['terminal_error']=f'{type(error).__name__}: {error}'
    result = preparation.report_finish(out,report,started)
    print(json.dumps({'complete':result['complete'],'error':result.get('terminal_error')})); return 0 if result['complete'] else 1


if __name__=='__main__': raise SystemExit(main())
