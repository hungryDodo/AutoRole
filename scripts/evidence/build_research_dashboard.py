#!/usr/bin/env python3
"""Build a local, derived review view of the single AutoRole evidence index.

No dataset access, experiment execution or new evidence registration. Headline
tables are extracted from indexed artifacts and checked against their hashes.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / 'dashboard'
MARKER = '<!-- AutoRole generated research dashboard -->'
IDS = {
    'semantic_curve': 'autorole-p1r-mini-semantic-coverage-curve-v1-20261020',
    'semantic_invariance': 'autorole-p1r-mini-semantic-matched-invariance-v1-20261020',
    'semantic_fresh': 'autorole-p1r-mini-semantic-fresh-speaker-validation-v1-20261020',
    'semantic_transfer': 'autorole-p1r-mini-measured-transfer-v1-20261020',
    'semantic_alignment': 'autorole-p1r-mini-measured-mean-alignment-v1-20261020',
    'semantic_paid': 'autorole-p1r-mini-paid-prefix-v1-20261020',
    'semantic_subset': 'autorole-p1r-mini-subset-accuracy-ceiling-v1-20261020',
    'p1': 'autorole-p1-data-semantics-headroom-20260901',
    'beijing': 'autorole-p1r-beijing-pm25-context-fresh-confirmation-v1-20260905',
    'lab': 'autorole-p1r-indoor-local-timing-validation-v1-20260912',
    'epa': 'autorole-p1r-epa-aqs-pm25-partial-history-v2-20260922',
    'frontier': 'autorole-p1r-epa-aqs-pm25-periodic-cost-frontier-v1-20260922',
    'threshold': 'autorole-p1r-epa-aqs-pm25-periodic-threshold-audit-v1-20260922',
    'estimator': 'autorole-p1r-epa-aqs-pm25-estimator-readout-control-v1-20261019',
    'covariance': 'autorole-p1r-epa-aqs-pm25-peer-covariance-control-v1-20261019',
    'risk': 'autorole-p1r-epa-aqs-pm25-covariance-risk-sanity-v1-20261019',
    'prequential': 'autorole-p1r-epa-aqs-pm25-prequential-control-v1-20261019',
    'history': 'autorole-p1r-epa-aqs-pm25-history-observability-v1-20261019',
    'actionvalue': 'autorole-p1r-epa-aqs-pm25-action-value-v1-20261019',
    'chronological_actionvalue': 'autorole-p1r-epa-aqs-pm25-chronological-action-value-v1-20261019',
    'chronological_dwell': 'autorole-p1r-epa-aqs-pm25-chronological-dwell-value-v1-20261019',
    'dwell_ceiling': 'autorole-p1r-epa-aqs-pm25-dwell-ceiling-v1-20261019',
    'dwell_fixed': 'autorole-p1r-epa-aqs-pm25-dwell-fixed-control-v1-20261019',
    'continuous': 'autorole-p1r-epa-aqs-pm25-continuous-control-v1-20261019',
    'tied_static': 'autorole-p1r-epa-aqs-pm25-tied-static-v1-20261019',
    'task_reporting': 'autorole-p1r-epa-aqs-pm25-task-reporting-v1-20261019',
    'reporting_refresh': 'autorole-p1r-epa-aqs-pm25-reporting-refresh-control-v1-20261019',
    'positive_refresh': 'autorole-p1r-epa-aqs-pm25-positive-refresh-control-v1-20261019',
    'rendezvous': 'autorole-p1r-epa-aqs-pm25-rendezvous-v1-20261020',
    'ack_clearing': 'autorole-p1r-epa-aqs-pm25-ack-leased-clearing-v1-20261020',
    'ack_promise': 'autorole-p1r-epa-aqs-pm25-ack-shared-promise-v1-20261020',
    'batadal': 'autorole-p1r-batadal-all-scada-temporal-accumulation-rootcause-v1-20260921',
    'runtime': 'autorole_s43_matched_s42_runtime_v2',
}


def family(identifier):
    for token in ('gas', 'locata', 'dipco', 'wear', 'casas', 'daphnet', 'fogstar', 'freiburg',
                  'intel', 'widar', 'sensorscope', 'opportunity', 'pamap2', 'mhealth', 'dsads',
                  'orebro', 'chirpbox', 'maintenance', 'batadal'):
        if token in identifier.lower().replace('_', '-').split('-'):
            return token.upper()
    for keyword, label in [('mini-semantic', '真实语义 / 泛化诊断'), ('speech-commands', '真实语义 / 数据准入'),
                           ('dechorate', '实测 RIR / 合成校准'), ('libriwasn', '空间音频 / 标注准入'), ('spatial-audio', '空间音频 / 标注准入'),
                           ('shared-input', '共享输入 / 因果边界'), ('sensor-affine-q7', '共享输入 / Q7 边界'),
                           ('p1-data-semantics', 'P1 数据语义'), ('beijing', '北京 PM2.5'),
                           ('battledim', 'BattLeDIM'), ('exathlon', '迁移 / Exathlon'),
                           ('indoor', '室内 LAB1'), ('epa', 'EPA AQS'), ('batadal', 'BATADAL'),
                           ('flocklab', 'FlockLab 通信'), ('runtime', 'Runtime / 硬件'),
                           ('hil', 'Runtime / 硬件'), ('ppk2', 'Runtime / 硬件')]:
        if keyword in identifier.lower():
            return label
    return '历史实现与其他实验'


def review_hint(identifier):
    """Navigation from experiment IDs only. Never infer success or failure."""
    name = identifier.lower().replace('_', '-')
    for tokens, hint in (
        (('archive', 'acquisition', 'source-', 'metadata', 'range-', 'catalog', 'access-v', 'owner-decision'),
         '来源与身份 · 请求、档案完整性、授权与封存'),
        (('runtime', 'profile', 'ppk2', 'hil', 'hardware', 'firmware', 'maintenance', 'node3'),
         '测量 · 触发、基线、计时范围与复现'),
        (('gas', 'int8', 'q7', 'quantiz', 'kernel', 'export', 'payload'),
         '整数执行 · 舍入、溢出、缓冲区与完整计费'),
        (('locata', 'libriwasn', 'dipco', 'spatial-audio', 'semantic', 'speech', 'dechorate'),
         '声学与迁移 · 时钟、录音独立性、对齐和强融合'),
        (('casas', 'wear', 'daphnet', 'fogstar', 'pamap', 'dsads', 'mhealth', 'widar', 'opportunity'),
         '活动任务 · 人员切分、时间泄漏、固定调度与缓存'),
        (('flocklab', 'chirpbox', 'mesh', 'radio', 'link', 'handover', 'rout', 'causal', 'ack-'),
         '网络 · 观测时点、实际送达、失败尝试与重传'),
        (('beijing', 'indoor', 'room', 'intel', 'freiburg', 'epa-', 'battledim', 'batadal', 'spatial', 'sensorscope'),
         '时空任务 · 支持量、静态上限、冷启动与时间外推'),
    ):
        if any(t in name for t in tokens):
            return hint
    return '逐项复核 · 原始状态、可用输入、对照与成本边界'


def load_records(root=ROOT):
    return [json.loads(line) for line in (root / 'EXPERIMENT_INDEX.jsonl').read_text().splitlines()
            if line.strip()]


def safe_path(relative, root=ROOT):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'unsafe repository path: {relative}')
    return root / path


def headline_tables(records, root=ROOT):
    by_id = {row['id']: row for row in records}
    checked = []

    def artifact(key, ending=None):
        row = by_id[IDS[key]]
        relative = row.get('raw_result') if ending is None else next(
            a['path'] for a in row['artifacts'] if a['path'].endswith(ending))
        item = next(a for a in row['artifacts'] if a['path'] == relative)
        raw = safe_path(relative, root).read_bytes()
        if len(raw) != item['size_bytes'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError(f'headline artifact differs from index: {relative}')
        checked.append({'id': row['id'], 'path': relative, 'sha256': item['sha256'],
                        'size_bytes': len(raw), 'verified': True})
        return raw

    curve = json.loads(artifact('semantic_curve'))
    curve_record = by_id[IDS['semantic_curve']]
    if checked[-1]['sha256'] != curve_record['raw_result_sha256']:
        raise ValueError('semantic curve raw result hash mismatch')
    boundaries = curve_record['boundaries']
    if not boundaries['same_consumed_dev'] or boundaries['fresh_confirmation'] or boundaries['feasibility_gate_passed']:
        raise ValueError('semantic curve boundary mismatch')
    curve_rows = []
    for size, groups in ((64, 21), (128, 51), (256, 88)):
        for model in ('cheap_linear', 'spectral_linear', 'spectral_mlp'):
            result = curve['results'][f'{size}_{model}']
            denominator = sum(map(sum, result['dev']['confusion']))
            if denominator != 32 or result['fit_unique_groups'] != groups:
                raise ValueError('semantic curve cohort mismatch')
            curve_rows.append({'fit_clips': size, 'model': model, 'fit_groups': result['fit_unique_groups'],
                               'fit_accuracy': result['fit']['accuracy'], 'dev_accuracy': result['dev']['accuracy'],
                               'dev_clips': denominator})
    interval = curve['paired_intervals']['256_minus_64_spectral_mlp']
    if interval['dev_groups'] != 10:
        raise ValueError('semantic curve dev group mismatch')
    semantic_curve = {'rows': curve_rows, 'dev_groups': interval['dev_groups'],
                      'shuffle_dev_accuracy': curve['results']['256_shuffle']['dev']['accuracy'],
                      'mlp_256_minus_64': interval, 'scope': curve['scope'],
                      'criterion': curve['criterion'], 'boundaries': boundaries,
                      'source_id': curve_record['id'], 'source_sha256': curve_record['raw_result_sha256'],
                      'accuracy_unit': 'fraction', 'difference_unit': 'fraction'}
    invariance = json.loads(artifact('semantic_invariance'))
    invariance_record = by_id[IDS['semantic_invariance']]
    if checked[-1]['sha256'] != invariance_record['raw_result_sha256'] or invariance['eval_views'][0] != [0, 1.0]:
        raise ValueError('semantic invariance source or identity view mismatch')
    invariant_rows = []
    for name, result in [(f'baseline_{name}', invariance['baseline_metrics'][name][0]) for name in ('linear', 'mlp')] + [
            (name, invariance['results'][name][0]) for name in ('A_linear', 'A_mlp', 'B_linear', 'B_mlp', 'AB_linear', 'AB_mlp', 'AB_shuffle')]:
        denominator = sum(map(sum, result['dev']['confusion']))
        if denominator != 32:
            raise ValueError('semantic invariance dev cohort mismatch')
        invariant_rows.append({'model': name, 'fit_accuracy': result.get('fit', result.get('fit_true'))['accuracy'],
                               'dev_accuracy': result['dev']['accuracy'], 'dev_clips': denominator})
    semantic_invariance = {'rows': invariant_rows, 'optimizer_budget': invariance['optimizer_budget'],
                           'scope': invariance['scope'], 'primary': invariance['primary'],
                           'source_id': invariance_record['id'], 'source_sha256': invariance_record['raw_result_sha256'],
                           'accuracy_unit': 'fraction'}
    fresh = json.loads(artifact('semantic_fresh'))
    fresh_record = by_id[IDS['semantic_fresh']]
    if (checked[-1]['sha256'] != fresh_record['raw_result_sha256'] or fresh['speaker_group_count'] != 25
            or fresh['primary']['preselected_model'] != 'AB_mlp'
            or not fresh_record['boundaries']['official_validation64_consumed']
            or not fresh_record['boundaries']['official_testing_unopened']):
        raise ValueError('fresh speaker source or group count mismatch')
    fresh_rows = []
    for name in ('cheap_linear', 'baseline_linear', 'baseline_mlp', 'A_linear', 'A_mlp',
                 'B_linear', 'B_mlp', 'AB_linear', 'AB_mlp', 'AB_shuffle'):
        model = fresh['models'][name]
        denominator = sum(map(sum, model['confusion']))
        if denominator != 64:
            raise ValueError('fresh speaker denominator mismatch')
        fresh_rows.append({'model': name, 'accuracy': model['accuracy'], 'clips': denominator,
                           'parameters': model['classifier_parameters'], 'classifier_macs_per_clip': model['classifier_macs_per_clip']})
    if any(fresh['paired_intervals'][name]['dev_groups'] != 25 for name in ('baseline_mlp', 'A_mlp', 'B_mlp')):
        raise ValueError('fresh speaker interval group mismatch')
    semantic_fresh = {'rows': fresh_rows, 'speaker_groups': fresh['speaker_group_count'],
                      'primary': fresh['primary'], 'paired_intervals': fresh['paired_intervals'],
                      'scope': fresh['scope'], 'frontend_cost_proxy': fresh['frontend_cost_proxy'],
                      'boundaries': fresh_record['boundaries'],
                      'source_id': fresh_record['id'], 'source_sha256': fresh_record['raw_result_sha256'],
                      'accuracy_unit': 'fraction', 'difference_unit': 'fraction'}
    transfer = json.loads(artifact('semantic_transfer'))
    transfer_record = by_id[IDS['semantic_transfer']]
    if (checked[-1]['sha256'] != transfer_record['raw_result_sha256'] or len(transfer['results']) != 56
            or transfer['primary']['interest_not_novelty'] or transfer_record['boundaries']['interest_gate_passed']):
        raise ValueError('measured transfer source or gate mismatch')
    transfer_rows = []
    for result in transfer['results']:
        if result['model'] != 'AB_mlp':
            continue
        if (sum(map(sum, result['dev']['confusion'])) != 64 or len(result['fit_by_source']) != 2 or len(result['dev_by_source']) != 2
                or any(sum(map(sum, s['confusion'])) != 32 for s in result['dev_by_source'])):
            raise ValueError('measured transfer cohort mismatch')
        transfer_rows.append({'view': result['view'], 'policy': result['policy'],
                              'fit_accuracy': result['fit']['accuracy'], 'dev_accuracy': result['dev']['accuracy'],
                              'fit_by_source': [s['accuracy'] for s in result['fit_by_source']],
                              'dev_by_source': [s['accuracy'] for s in result['dev_by_source']]})
    if len(transfer_rows) != 14 or any(v['dev_groups'] != 10 for v in transfer['paired_intervals'].values()):
        raise ValueError('measured transfer matrix mismatch')
    semantic_transfer = {'rows': transfer_rows, 'primary': transfer['primary'],
                         'paired_intervals': transfer['paired_intervals'], 'scope': transfer['scope'],
                         'source_id': transfer_record['id'], 'source_sha256': transfer_record['raw_result_sha256'],
                         'accuracy_unit': 'fraction', 'raw_row_count': len(transfer['results'])}
    alignment = json.loads(artifact('semantic_alignment'))
    alignment_record = by_id[IDS['semantic_alignment']]
    if (checked[-1]['sha256'] != alignment_record['raw_result_sha256']
            or alignment['parent_sha256'] != transfer_record['raw_result_sha256']
            or len(alignment['results']) != 84 or len(alignment['individual_nodes']) != 240
            or not alignment['primary']['interest_not_novelty']):
        raise ValueError('mean alignment source or primary mismatch')
    policies = ('global_K2', 'mean_K10', 'illegal_oracle_K2')
    aligned_rows = [{'correction': 'parent', 'policy': r['policy'], 'fit_accuracy': r['fit_accuracy'],
                     'dev_accuracy': r['dev_accuracy']} for r in transfer_rows
                    if r['view'] == 'unit_filter_l2' and r['policy'] in policies]
    for r in alignment['results']:
        if r['model'] == 'AB_mlp' and r['view'] == 'unit_filter_l2' and r['policy'] in policies:
            if sum(map(sum, r['dev']['confusion'])) != 64:
                raise ValueError('mean alignment dev denominator mismatch')
            aligned_rows.append({'correction': r['correction'], 'policy': r['policy'],
                                 'fit_accuracy': r['fit']['accuracy'], 'dev_accuracy': r['dev']['accuracy']})
    if len(aligned_rows) != 9 or any(v['dev_groups'] != 10 for v in alignment['paired_intervals'].values()):
        raise ValueError('mean alignment matrix mismatch')
    semantic_alignment = {'rows': aligned_rows, 'primary': alignment['primary'],
                          'paired_intervals': alignment['paired_intervals'], 'scope': alignment['scope'],
                          'boundaries': alignment_record['boundaries'], 'source_id': alignment_record['id'],
                          'source_sha256': alignment_record['raw_result_sha256'], 'accuracy_unit': 'fraction'}
    paid = json.loads(artifact('semantic_paid'))
    paid_record = by_id[IDS['semantic_paid']]
    if checked[-1]['sha256'] != paid_record['raw_result_sha256'] or len(paid['results']) != 40 or paid['primary']['interest_not_novelty']:
        raise ValueError('paid prefix source or gate mismatch')
    paid_audit = json.loads(artifact('semantic_paid', '/audit_v1.json'))
    if (paid_audit['summary_sha256'] != paid_record['raw_result_sha256'] or paid_audit['rows_verified'] != 40
            or len(paid_audit['paired_intervals']) != 14):
        raise ValueError('paid prefix audit mismatch')
    paid_rows = []
    for r in paid['results']:
        if r['view'] == 'stored_scale' and r['model'] == 'AB_mlp':
            fit_cm, dev_cm = r['fit']['confusion'], r['dev']['confusion']
            if sum(map(sum, fit_cm)) != 512 or sum(map(sum, dev_cm)) != 64:
                raise ValueError('paid prefix cohort mismatch')
            paid_rows.append({'policy': r['policy'], 'fit_correct': sum(fit_cm[i][i] for i in range(8)),
                              'dev_correct': sum(dev_cm[i][i] for i in range(8)),
                              'adc': r['dev_cost']['ADC_samples']['mean'], 'tx': r['dev_cost']['TX_bytes']['mean'],
                              'causal': r['causal_under_assumed_protocol']})
    if len(paid_rows) != 10: raise ValueError('paid prefix policy matrix mismatch')
    semantic_paid = {'rows': paid_rows, 'primary': paid['primary'], 'interval': paid['paired_intervals']['stored_scale:AB_mlp:pair_ridge_K2_minus_static_K3'],
                     'packet_counts': {k: paid_audit[k] for k in ('score_packets_verified','posterior_packets_verified','grant_packets_verified')},
                     'audit_rows': paid_audit['rows_verified'], 'interval_count': len(paid_audit['paired_intervals']),
                     'source_id': paid_record['id'], 'source_sha256': paid_record['raw_result_sha256']}
    subset = json.loads(artifact('semantic_subset'))
    subset_record = by_id[IDS['semantic_subset']]
    if (checked[-1]['sha256'] != subset_record['raw_result_sha256'] or subset['parent_summary_sha256'] != paid_record['raw_result_sha256']
            or len(subset['results']) != 16): raise ValueError('subset decomposition identity mismatch')
    subset_rows = [{'view': r['view'], 'model': r['model'], 'budget': r['budget'],
                    'fit_fixed': r['fit_only_static_dev_correct'], 'posthoc_fixed': r['posthoc_dev_best_fixed_correct'],
                    'source_fixed': r['posthoc_dev_source_fixed_correct'], 'exact': r['exact_accuracy_oracle_dev_correct'],
                    'pure_trueprob': r['trueprob_oracle_dev_correct']} for r in subset['results']]
    if any(not r['hindsight_controls_illegal_not_teacher'] or r['oracle_all10_adc_samples'] != 160000 for r in subset['results']):
        raise ValueError('subset hindsight boundary mismatch')
    semantic_subset = {'rows': subset_rows, 'primary': subset['primary'], 'source_id': subset_record['id'],
                       'source_sha256': subset_record['raw_result_sha256']}
    p1 = list(csv.DictReader(artifact('p1', '/headroom/summary.csv').decode().splitlines()))
    p1_rows = [{k: (float(v) if k in ('reference_test_mse', 'o2_lite_test_mse',
                                    'relative_improvement', 'paired_bootstrap_95_low',
                                    'paired_bootstrap_95_high') else v)
                for k, v in row.items()} for row in p1]
    beijing = json.loads(artifact('beijing'))
    beijing_rows = [{k: row[k] for k in ('arm', 'policy', 'decoder', 'transport_seed',
                    'full_field_mse', 'sensing_attempts', 'total_tx_bytes', 'total_rx_bytes',
                    'total_listener_slot_node_units')} for row in beijing['rows']]
    lab = json.loads(artifact('lab'))['result']
    lab_rows = []
    for roster_id, roster in lab['rosters'].items():
        for seed, comparison in roster['replication']['comparisons'].items():
            pooled = comparison['staggered_vs_static_pair']['paired']['pooled']['3']
            lab_rows.append({'roster': roster_id, 'seed': seed,
                'gain_percent': pooled['relative_mse_improvement_percent'],
                'absolute_gain': pooled['absolute_mse_improvement'],
                'interval95': pooled['absolute_95_interval']})
    epa = json.loads(artifact('epa'))
    epa_rows = [{k: row[k] for k in ('field', 'policy', 'attempts', 'false_alarm_fraction',
                'event_AP', 'episodes', 'node_error')} for row in epa['rows']]
    for row in epa_rows:
        row['episodes'] = {k: v for k, v in row['episodes'].items() if k not in ('rows', 'monthly')}
    history = json.loads(artifact('history'))
    history_rows, history_controls = [], []
    for field, group in history['fields'].items():
        rows, contrasts = group['rows'], group['contrasts']
        if len(rows) != 3 or len(contrasts) != 2:
            raise ValueError(f'incomplete history certificate rows: {field}')
        for row in rows:
            history_rows.append({
                'field': field, 'budget': row['budget'], 'policy': row['policy'],
                'hits': row['episodes']['detected_within6h'], 'episodes': row['episodes']['known_onsets'],
                'FPR': row['false_alarm_fraction'], 'attempts': row['attempts'],
                'exact_origin_hours': sum(row['complete_origin_counts']),
                'valid_origin_hours': sum(row['aggregate_known_sites']),
            })
        certificate = next(row for row in rows if row['policy'].startswith('fit_static_certificate_'))
        parent = {row['policy']: row for row in epa_rows if row['field'] == field}
        for policy in ('fit_static', 'public_periodic'):
            control = parent.get(policy)
            if control is None:
                raise ValueError(f'missing saved Gaussian history control: {field} {policy}')
            history_controls.append({
                'field': field, 'control': policy, 'certificate_hits': certificate['episodes']['detected_within6h'],
                'control_hits': control['episodes']['detected_within6h'],
                'known_onsets': certificate['episodes']['known_onsets'],
            })
    if (len(history_rows) != 12 or len(history_controls) != 8 or len(history['cost_bounds']) != 6
            or any(row['FPR'] != 0 for row in history_rows)):
        raise ValueError('history observability dashboard extraction failed its frozen matrix')
    history_order = {
        'philadelphia_selection_2022': 0, 'philadelphia_temporal_replication_2023': 1,
        'chicago_cross_geometry_replication_2023': 2, 'minneapolis_cross_geometry_replication_2023': 3,
    }
    history_rows.sort(key=lambda row: (history_order.get(row['field'], len(history_order)), row['budget']))
    history_controls.sort(key=lambda row: (history_order.get(row['field'], len(history_order)), row['control']))
    history_resources = {
        'wall_time_seconds': history['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in history['provenance']['stages']),
    }
    actionvalue = json.loads(artifact('actionvalue'))
    action_rows = []
    for cell, value in actionvalue['cells'].items():
        fit_id, budget = cell.split(':K')
        unique = actionvalue['decision_windows_with_any_nonbaseline_pareto'][cell]
        for arm, result in value['arms'].items():
            summary = result['summary']
            action_rows.append({
                'cell': cell, 'fit_id': fit_id, 'budget': int(budget), 'arm': arm,
                'FN': summary['fn'], 'FP': summary['fp'],
                'positive_valid': summary['positive_valid_count'],
                'negative_valid': summary['negative_valid_count'],
                'invalid_endpoints': 1152 - summary['positive_valid_count'] - summary['negative_valid_count'],
                'pareto_wins': summary['pareto_wins'], 'unique_improving_windows': unique,
            })
    action_order = {'philadelphia_2021': 0, 'chicago_2022': 1, 'minneapolis_2022': 2}
    action_rows.sort(key=lambda row: (action_order.get(row['fit_id'], len(action_order)), row['budget'], row['arm']))
    if (len(action_rows) != 18 or len(actionvalue['cells']) != 6
            or any(row['invalid_endpoints'] < 0 for row in action_rows)
            or any(value >= 2 for value in actionvalue['decision_windows_with_any_nonbaseline_pareto'].values())):
        raise ValueError('action-value dashboard extraction failed its frozen matrix')
    action_resources = {
        'wall_time_seconds': actionvalue['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in actionvalue['provenance']['stages']),
    }
    chronological = json.loads(artifact('chronological_actionvalue'))
    chronological_rows, chronological_statuses = [], []
    for cell, value in chronological['cells'].items():
        fit_id, budget = cell.split(':K')
        status = value['status']
        chronological_statuses.append({'cell': cell, 'fit_id': fit_id, 'budget': int(budget),
                                       'status': status, 'reason': value.get('reason'),
                                       'support': value.get('support')})
        if status == 'complete':
            unique = chronological['decision_windows_with_any_nonbaseline_pareto'][cell]
            for arm, result in value['arms'].items():
                summary = result['summary']
                chronological_rows.append({
                    'cell': cell, 'fit_id': fit_id, 'budget': int(budget), 'arm': arm,
                    'FN': summary['fn'], 'FP': summary['fp'],
                    'positive_valid': summary['positive_valid_count'],
                    'negative_valid': summary['negative_valid_count'],
                    'invalid_endpoints': 1152 - summary['positive_valid_count'] - summary['negative_valid_count'],
                    'pareto_wins': summary['pareto_wins'], 'unique_improving_windows': unique,
                    'parameters': {key: value['chronological']['parameters'][key] for key in (
                        'full_weight', 'threshold', 'fit_hours', 'calibration_hours', 'probe_hours')},
                })
    chronological_rows.sort(key=lambda row: (action_order.get(row['fit_id'], len(action_order)),
                                              row['budget'], row['arm']))
    chronological_statuses.sort(key=lambda row: (action_order.get(row['fit_id'], len(action_order)),
                                                  row['budget']))
    if (chronological['schema'] != 'autorole.epa_chronological_action_value.v1'
            or len(chronological_statuses) != 6 or len(chronological_rows) != 6
            or sum(row['status'] == 'complete' for row in chronological_statuses) != 2
            or sum(row['status'] == 'unsupported' for row in chronological_statuses) != 4
            or any(row['unique_improving_windows'] != 0 for row in chronological_rows)
            or any(row['invalid_endpoints'] != 0 for row in chronological_rows)):
        raise ValueError('chronological action-value dashboard extraction failed its frozen matrix')
    chronological_resources = {
        'wall_time_seconds': chronological['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in chronological['provenance']['stages']),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in chronological['provenance']['stages']
                                       if stage['stage'] == 'gate'),
    }
    dwell = json.loads(artifact('chronological_dwell'))
    dwell_rows = []
    for cell, value in dwell['cells'].items():
        fit_id, budget = cell.split(':K')
        if value['status'] != 'complete' or value['hold_hours'] != 24:
            raise ValueError('incomplete dwell action-value cell')
        for arm, result in value['arms'].items():
            summary = result['summary']
            dwell_rows.append({'cell': cell, 'fit_id': fit_id, 'budget': int(budget), 'arm': arm,
                'FN': summary['fn'], 'FP': summary['fp'],
                'positive_valid': summary['positive_valid_count'],
                'negative_valid': summary['negative_valid_count'],
                'invalid_endpoints': 1152 - summary['positive_valid_count'] - summary['negative_valid_count'],
                'pareto_wins': summary['pareto_wins'],
                'pareto_wins_both_controls': summary['pareto_wins_both_controls'],
                'unique_improving_windows': dwell['decision_windows_with_any_nonbaseline_pareto'][cell]})
    dwell_rows.sort(key=lambda row: (row['budget'], row['arm']))
    if (dwell['schema'] != 'autorole.epa_chronological_dwell_value.v1' or dwell['hold_hours'] != 24
            or set(dwell['cells']) != {'chicago_2022:K2', 'chicago_2022:K4'} or len(dwell_rows) != 8
            or any(row['positive_valid'] != 40 or row['negative_valid'] != 1112
                   or row['invalid_endpoints'] != 0 or row['unique_improving_windows'] != 1 for row in dwell_rows)
            or set(row['arm'] for row in dwell_rows) != {
                'public_periodic', 'compiled_periodic_hold', 'variance', 'threshold_brier'}):
        raise ValueError('dwell action-value dashboard extraction failed its frozen matrix')
    dwell_stages = dwell['provenance']['stages']
    dwell_resources = {'wall_time_seconds': dwell['provenance']['wall_time_seconds'],
                       'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in dwell_stages),
                       'max_stage_seconds': max(stage['wall_time_seconds'] for stage in dwell_stages),
                       'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in dwell_stages
                                                      if stage['stage'] == 'gate')}
    ceiling = json.loads(artifact('dwell_ceiling'))
    ceiling_cells, ceiling_windows = [], []
    for key, cell in sorted(ceiling['cells'].items()):
        budget = int(key.rsplit(':', 1)[1])
        ceiling_cells.append({'budget': budget, 'enumerated': cell['enumerated_windows'],
            'pruned': cell['pruned_windows'], 'subsets': cell['subsets_per_enumerated_window'],
            'improving_windows': cell['unique_improving_windows']})
        for window in cell['windows']:
            if window['status'] != 'enumerated':
                continue
            best = min(window['subsets'], key=lambda row: (row['fn'], row['fp']))
            ceiling_windows.append({'budget': budget, 'index': window['index'],
                'decision_hour': window['decision_hour'], 'public': window['controls']['public_periodic'],
                'compiled': window['controls']['compiled_periodic_hold'],
                'best_fn': best['fn'], 'best_fp': best['fp'],
                'winning_subsets': sum(row['win_both_controls'] for row in window['subsets'])})
    if (ceiling['schema'] != 'autorole.epa_dwell_ceiling.v1'
            or set(ceiling['cells']) != {'chicago_2022:2', 'chicago_2022:4'}
            or len(ceiling_windows) != 8 or any(c['enumerated'] != 4 or c['pruned'] != 44
                or c['improving_windows'] != 3 or c['subsets'] != (28 if c['budget'] == 2 else 70)
                for c in ceiling_cells)):
        raise ValueError('dwell ceiling dashboard extraction failed its frozen matrix')
    ceiling_stages = ceiling['provenance']['stages']
    ceiling_resources = {'wall_time_seconds': ceiling['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in ceiling_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in ceiling_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in ceiling_stages
                                       if stage['stage'] == 'gate')}
    fixed = json.loads(artifact('dwell_fixed'))
    fixed_cells, fixed_rows = [], []
    for key, cell in sorted(fixed['cells'].items()):
        budget = int(key.rsplit(':', 1)[1])
        fixed_cells.append({'budget': budget, 'controls': cell['controls'],
            'candidates': cell['candidate_count'],
            'pruned': sum(row['status'] == 'lower_bound_pruned' for row in cell['subsets']),
            'any_dominates_public': cell['any_constant_subset_dominates_public']})
        for row in cell['subsets']:
            if row['status'] != 'complete':
                continue
            fixed_rows.append({'budget': budget, 'subset': row['subset'], 'fn': row['fn'], 'fp': row['fp'],
                'dominates_public': row['dominates_public'],
                'wins_both_indices': [w['index'] for w in row['windows']
                    if all(c['strict_pareto_win'] for c in w['comparison'].values())],
                'public_harm_indices': [w['index'] for w in row['windows']
                    if w['comparison']['public_periodic']['harm']]})
    if (fixed['schema'] != 'autorole.epa_dwell_fixed_control.v1'
            or set(fixed['cells']) != {'chicago_2022:2', 'chicago_2022:4'}
            or len(fixed_rows) != 8 or any(c['candidates'] != 4 or not c['any_dominates_public']
                or c['pruned'] != (24 if c['budget'] == 2 else 66) for c in fixed_cells)
            or any(not r['dominates_public'] or r['fn'] != 0 for r in fixed_rows)):
        raise ValueError('fixed-control dashboard extraction failed its frozen matrix')
    fixed_stages = fixed['provenance']['stages']
    fixed_resources = {'wall_time_seconds': fixed['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in fixed_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in fixed_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in fixed_stages
                                       if stage['stage'] == 'gate')}
    continuous_raw = artifact('continuous')
    continuous = json.loads(continuous_raw)
    score_audit = json.loads(artifact('continuous', '.score_audit.json'))
    if (score_audit['schema'] != 'autorole.epa_continuous_score_audit.v1'
            or score_audit['parent']['sha256'] != hashlib.sha256(continuous_raw).hexdigest()
            or score_audit['native_replay'] is not False or score_audit['threshold_refit'] is not False
            or len(score_audit['crossings']) != 64
            or {row['budget']: len(row['tied_subsets']) for row in score_audit['static_ties']} != {2: 4, 4: 16}):
        raise ValueError('continuous saved-score audit integrity changed')
    continuous_rows, continuous_selection, continuous_contrasts = [], [], []
    for key, cell in sorted(continuous['cells'].items()):
        budget = int(key)
        selected = continuous['selections'][key]
        candidates = selected['candidates']
        rank = lambda row: (row['validation_fn'], row['validation_fp'], row['fit_fn'], row['fit_fp'])
        best = min(rank(row) for row in candidates)
        continuous_selection.append({'budget': budget, 'subset': selected['selected_subset'],
            'candidates': len(candidates), 'best_ties': sum(rank(row) == best for row in candidates)})
        for phase in ('calibration', 'probe'):
            for policy, row in cell[phase].items():
                continuous_rows.append({'budget': budget, 'phase': phase, 'policy': policy,
                    **{name: row[name] for name in ('fn', 'fp', 'mse', 'unselected_mse', 'positive_valid',
                        'negative_valid', 'invalid', 'evaluable_onsets', 'evaluable_detected_within6h',
                        'attempts', 'successes', 'threshold')}})
        for row in cell['contrasts']:
            continuous_contrasts.append({'budget': budget, **row})
    if (continuous['schema'] != 'autorole.epa_continuous_control.v1'
            or set(continuous['cells']) != {'2', '4'} or len(continuous_rows) != 16
            or len(continuous_contrasts) != 8 or any(row['best_ties'] != (4 if row['budget'] == 2 else 16)
                or row['candidates'] != (28 if row['budget'] == 2 else 70) for row in continuous_selection)):
        raise ValueError('continuous-control dashboard extraction failed its frozen matrix')
    stages = continuous['provenance']['stages']
    continuous_resources = {'wall_time_seconds': continuous['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in stages),
        'gate_select_seconds': next(stage['wall_time_seconds'] for stage in stages if stage['stage'] == 'gate-select'),
        'gate_rollout_seconds': next(stage['wall_time_seconds'] for stage in stages if stage['stage'] == 'gate-rollout')}
    tied = json.loads(artifact('tied_static'))
    tied_rows, tied_cells = [], []
    for key, cell in sorted(tied['cells'].items()):
        budget = int(key)
        tied_cells.append({'budget': budget, 'members': len(cell['members']),
                           'original_member_parity': cell['original_member_parity']})
        if [member['subset'] for member in cell['members']] != tied['membership'][key]:
            raise ValueError('tied-static membership changed')
        for member in cell['members']:
            row = {'budget': budget, 'subset': member['subset']}
            for phase in ('calibration', 'probe'):
                row[phase] = {name: member[phase][name] for name in (
                    'fn', 'fp', 'mse', 'unselected_mse', 'threshold', 'attempts', 'successes',
                    'evaluable_onsets', 'evaluable_detected_within6h', 'positive_valid', 'negative_valid', 'invalid')}
            tied_rows.append(row)
    if (tied['schema'] != 'autorole.epa_tied_static.v1' or set(tied['cells']) != {'2', '4'}
            or len(tied_rows) != 20 or any(not row['original_member_parity']
                or row['members'] != (4 if row['budget'] == 2 else 16) for row in tied_cells)):
        raise ValueError('tied-static dashboard extraction failed its frozen matrix')
    tied_stages = tied['provenance']['stages']
    tied_resources = {'wall_time_seconds': tied['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in tied_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in tied_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in tied_stages
                                       if stage['stage'] == 'gate-tied')}
    def reporting_table(result):
        return [{'phase': phase, **{key: row[key] for key in (
                'policy', 'seed', 'erasure_probability', 'fn', 'fp', 'evaluable_onsets',
                'evaluable_detected_within6h')}, **{key: row['cost'][key] for key in (
                'data_tx_bytes', 'ack_tx_bytes', 'source_ack_listen_slots',
                'sink_data_listen_slots', 'local_sensing_attempts', 'sink_listen_without_data_delivery')}}
                for phase, value in result['result']['phases'].items() for row in value['rows']]
    reporting = json.loads(artifact('task_reporting'))
    reporting_rows = reporting_table(reporting)
    expected = {(phase, policy, seed, probability) for phase in ('calibration', 'probe')
                for policy in ('periodic', 'transition', 'transition_heartbeat')
                for seed in (2026101904, 2026101905, 2026101906) for probability in (0., .2)}
    if (reporting['schema'] != 'autorole.epa_task_reporting_result.v1'
            or reporting['decision'] != 'PAID_TASK_STATE_REPORTING_ANALYTIC_FRONTIER_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
            or len(reporting_rows) != 36 or {(r['phase'], r['policy'], r['seed'], r['erasure_probability'])
                                             for r in reporting_rows} != expected):
        raise ValueError('task-reporting dashboard extraction failed its frozen matrix')
    reporting_stages = reporting['cost']['stages']
    reporting_resources = {'wall_time_seconds': reporting['cost']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in reporting_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in reporting_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in reporting_stages
                                       if stage['stage'] == 'gate')}
    refresh = json.loads(artifact('reporting_refresh'))
    refresh_rows = reporting_table(refresh)
    refresh_expected = {(phase, policy, seed, probability) for phase in ('calibration', 'probe')
                        for policy in ('age_refresh', 'public_refresh', 'transition_heartbeat')
                        for seed in (2026101904, 2026101905, 2026101906) for probability in (0., .2)}
    if (refresh['schema'] != 'autorole.epa_reporting_refresh_control_result.v1'
            or refresh['decision'] != 'REPORTING_REFRESH_ATTRIBUTION_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
            or len(refresh_rows) != 36 or {(r['phase'], r['policy'], r['seed'], r['erasure_probability'])
                                         for r in refresh_rows} != refresh_expected
            or refresh['result']['parity'] != {'retained_heartbeat_exact_rows': 12,
                                               'zero_loss_age_public_exact_pairs': 6}):
        raise ValueError('refresh-control dashboard extraction failed its frozen matrix or parity')
    refresh_stages = refresh['cost']['stages']
    refresh_resources = {'wall_time_seconds': refresh['cost']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in refresh_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in refresh_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in refresh_stages
                                       if stage['stage'] == 'gate')}
    positive = json.loads(artifact('positive_refresh'))
    positive_rows = reporting_table(positive)
    positive_expected = {(phase, policy, seed, probability) for phase in ('calibration', 'probe')
                         for policy in ('transition', 'transition_heartbeat', 'positive_heartbeat')
                         for seed in (2026101904, 2026101905, 2026101906) for probability in (0., .2)}
    if (positive['schema'] != 'autorole.epa_positive_refresh_control_result.v1'
            or positive['decision'] != 'POSITIVE_REFRESH_TASK_SUFFICIENCY_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
            or len(positive_rows) != 36 or {(r['phase'], r['policy'], r['seed'], r['erasure_probability'])
                                          for r in positive_rows} != positive_expected
            or positive['result']['parity'] != {'positive_path_exact_pairs': 12,
                'retained_control_exact_rows': 24, 'strict_tx_savings_pairs': 12}):
        raise ValueError('positive-refresh dashboard extraction failed its frozen matrix or parity')
    positive_stages = positive['cost']['stages']
    positive_resources = {'wall_time_seconds': positive['cost']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in positive_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in positive_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in positive_stages
                                       if stage['stage'] == 'gate')}
    def rendezvous_table(result):
        rows = reporting_table(result)
        raw_rows = [row for value in result['result']['phases'].values() for row in value['rows']]
        for row, raw in zip(rows, raw_rows):
            row.update({key: raw['rendezvous']['cost'][key] for key in (
                'beacon_tx_bytes', 'radio_tx_subslots', 'radio_rx_subslots', 'radio_wake_events',
                'radio_sleep_events', 'radio_tx_rx_switches', 'beacon_listen_attempts', 'deferred_opportunities')})
            row['onset_delays'] = raw['episodes']['rows']
            row['receiver_plan_updates'] = raw['rendezvous']['cost']['receiver_plan_updates']
            row['lease_grants'] = raw['rendezvous']['cost'].get('lease_grants', 0)
            row['lease_revocations'] = raw['rendezvous']['cost'].get('lease_revocations', 0)
            if row['policy'] == 'ack_promise2':
                row.update({key: raw['rendezvous']['cost'][key] for key in
                            ('promise_offers', 'promise_decodes', 'promise_extensions')})
                row['boundary'] = raw['rendezvous']['boundary']
        return rows
    rendezvous = json.loads(artifact('rendezvous'))
    rendezvous_rows = rendezvous_table(rendezvous)
    rendezvous_expected = {(phase, policy, seed, probability) for phase in ('calibration', 'probe')
                           for policy in ('fixed_dense', 'fixed_sparse2', 'fixed_sparse3', 'paid_watch')
                           for seed in (2026101904, 2026101905, 2026101906) for probability in (0., .2)}
    if (rendezvous['schema'] != 'autorole.epa_rendezvous_result.v1'
            or rendezvous['decision'] != 'PAID_RENDEZVOUS_FRONTIER_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
            or len(rendezvous_rows) != 48 or {(r['phase'], r['policy'], r['seed'], r['erasure_probability'])
                                              for r in rendezvous_rows} != rendezvous_expected):
        raise ValueError('rendezvous dashboard extraction failed its frozen matrix')
    rendezvous_stages = rendezvous['cost']['stages']
    rendezvous_resources = {'wall_time_seconds': rendezvous['cost']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in rendezvous_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in rendezvous_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in rendezvous_stages
                                       if stage['stage'] == 'gate')}
    rendezvous_decision = rendezvous['decision']
    del rendezvous
    ack_clearing = json.loads(artifact('ack_clearing'))
    ack_rows = rendezvous_table(ack_clearing)
    ack_expected = rendezvous_expected | {(phase, 'ack_clear2', seed, probability)
        for phase in ('calibration', 'probe') for seed in (2026101904, 2026101905, 2026101906)
        for probability in (0., .2)}
    if (ack_clearing['schema'] != 'autorole.epa_ack_leased_clearing_result.v1'
            or ack_clearing['decision'] != 'ACK_LEASED_CLEARING_CONTROL_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
            or ack_clearing['result']['parity'] != {'retained_rendezvous_exact_rows': 48}
            or len(ack_rows) != 60 or {(r['phase'], r['policy'], r['seed'], r['erasure_probability'])
                                       for r in ack_rows} != ack_expected):
        raise ValueError('ACK-clearing dashboard extraction failed its frozen matrix or parity')
    ack_stages = ack_clearing['cost']['stages']
    ack_resources = {'wall_time_seconds': ack_clearing['cost']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in ack_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in ack_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in ack_stages
                                       if stage['stage'] == 'gate')}
    ack_decision, ack_parity = ack_clearing['decision'], ack_clearing['result']['parity']
    del ack_clearing
    promise = json.loads(artifact('ack_promise'))
    promise_rows = rendezvous_table(promise)
    promise_expected = ack_expected | {(phase, 'ack_promise2', seed, probability)
        for phase in ('calibration', 'probe') for seed in (2026101904, 2026101905, 2026101906)
        for probability in (0., .2)}
    if (promise['schema'] != 'autorole.epa_ack_shared_promise_result.v1'
            or promise['decision'] != 'ACK_SHARED_AWAKE_PROMISE_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
            or promise['result']['parity'] != {'retained_rendezvous_exact_rows': 60}
            or len(promise_rows) != 72 or {(r['phase'], r['policy'], r['seed'], r['erasure_probability'])
                                           for r in promise_rows} != promise_expected):
        raise ValueError('ACK-promise dashboard extraction failed its frozen matrix or parity')
    promise_stages = promise['cost']['stages']
    promise_resources = {'wall_time_seconds': promise['cost']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in promise_stages),
        'max_stage_seconds': max(stage['wall_time_seconds'] for stage in promise_stages),
        'gate_wall_time_seconds': next(stage['wall_time_seconds'] for stage in promise_stages
                                       if stage['stage'] == 'gate')}
    promise_decision, promise_parity = promise['decision'], promise['result']['parity']
    promise_attribution = {'paired_rows': 0, 'extra_positive_reports': 0, 'exact_alarm_paths': 0}
    for phase in promise['result']['phases'].values():
        controls = {(r['seed'], r['erasure_probability']): r for r in phase['rows'] if r['policy'] == 'ack_clear2'}
        for row in phase['rows']:
            if row['policy'] != 'ack_promise2': continue
            control = controls[row['seed'], row['erasure_probability']]
            promise_attribution['paired_rows'] += 1
            promise_attribution['exact_alarm_paths'] += row['alarm'] == control['alarm']
            for new, old, flags in zip(row['send_node_bitmasks'], control['send_node_bitmasks'], phase['local_flags']):
                positive_mask = sum(1 << j for j, flag in enumerate(flags) if flag == 2)
                promise_attribution['extra_positive_reports'] += (new & ~old & positive_mask).bit_count()
    if promise_attribution != {'paired_rows': 12, 'extra_positive_reports': 0, 'exact_alarm_paths': 11}:
        raise ValueError('ACK-promise posthoc attribution differs from retained evidence')
    del promise
    frontier = json.loads(artifact('frontier'))
    frontier_rows = []
    for group in frontier['fields'].values():
        for row in group['rows']:
            frontier_rows.append({'field': row['field'], 'budget': row['budget'],
                'attempts': row['attempts'], 'successes': row['successes'],
                'hits': row['episodes']['detected_within6h'], 'episodes': row['episodes']['known_onsets'],
                'FPR': row['false_alarm_fraction'], 'AP': row['event_AP'],
                'MSE': row['node_error']['all_valid_nodes']['MSE_ug_m3_squared']})
    threshold = json.loads(artifact('threshold'))
    threshold_rows = [{k: v for k, v in row.items()
                       if k not in ('oracle_episodes', 'node_error_copied_unchanged')}
                      for row in threshold['rows']]
    estimator = json.loads(artifact('estimator'))
    estimator_rows = []
    for field, group in estimator['fields'].items():
        for row in group['rows']:
            estimator_rows.append({
                'field': field, 'arm': row['arm'], 'budget': row['budget'],
                'attempts': row['attempts'], 'successes': row['successes'],
                'hits': row['episodes']['detected_within6h'],
                'episodes': row['episodes']['known_onsets'],
                'FPR': row['false_alarm_fraction'], 'AP': row['event_AP'],
                'MSE': row['node_error']['all_valid_nodes']['MSE_ug_m3_squared'],
            })
    batadal = json.loads(artifact('batadal'))
    batadal_rows = []
    for arm, entry in batadal['arms'].items():
        scored = entry.get('prospective', entry)
        metrics, safe = scored['metrics'], scored['evaluable_metrics']
        batadal_rows.append({'arm': arm, 'hits': sum(metrics['operational_episode_hits']),
            'episodes': len(metrics['operational_episode_hits']), 'F1': metrics['F1'],
            'delays': metrics['operational_censored_delay_hours'],
            'mean_delay': metrics['operational_mean_censored_delay_hours'],
            'false_emissions': safe['emitted_false_alarms'],
            'false_per_1000': safe['emitted_false_alarms_per_1000_evaluable_safe_hours'],
            'safe_hours': safe['evaluable_safe_hours']})
    runtime = json.loads(artifact('runtime', '/s43_matched_s42_runtime_v2_terminal_20260821.json'))
    estimator_resources = {
        'wall_time_seconds': estimator['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in estimator['provenance']['stages']),
    }
    covariance = json.loads(artifact('covariance'))
    covariance_rows, covariance_contrasts = [], []
    for field, group in covariance['fields'].items():
        for row in group['rows']:
            covariance_rows.append({
                'field': field, 'arm': row['arm'], 'budget': row['budget'],
                'attempts': row['attempts'], 'successes': row['successes'],
                'hits': row['episodes']['detected_within6h'],
                'episodes': row['episodes']['known_onsets'],
                'FPR': row['false_alarm_fraction'], 'AP': row['event_AP'],
                'MSE': row['node_error']['all_valid_nodes']['MSE_ug_m3_squared'],
            })
        for contrast in group['contrasts']:
            covariance_contrasts.append({key: contrast[key] for key in (
                'field', 'candidate', 'control', 'absolute_MSE_change_ug_m3_squared',
                'relative_MSE_change', 'interval95', 'nonworse_false_alarm',
                'observed_primary_preservation', 'strict_superiority_pass')})
    covariance_resources = {
        'wall_time_seconds': covariance['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in covariance['provenance']['stages']),
    }
    risk = json.loads(artifact('risk'))
    risk_rows = [{key: row[key] for key in ('fit_id', 'budget', 'truth_world', 'phases',
                 'full_covariance_mean_node_risk', 'diagonal_covariance_mean_node_risk',
                 'mean_wrong_minus_correct_risk', 'all_dominance_pass')}
                 for row in risk['aggregates']]
    risk_resources = {'elapsed_seconds': risk['provenance']['elapsed_seconds'],
                      'peak_rss_bytes': risk['provenance']['peak_rss_bytes']}
    prequential = json.loads(artifact('prequential'))
    prequential_rows, prequential_contrasts, adaptation = [], [], []
    for field, combined in prequential['fields'].items():
        prequential_contrasts.extend(combined['contrasts'])
        for budget in (2, 4):
            rows = [row for row in combined['rows'] if row['budget'] == budget]
            by_arm = {row['arm']: row for row in rows}
            if len(rows) != 5 or len(by_arm) != 5:
                raise ValueError(f'incomplete prequential arm table: {field} K{budget}')
            for row in rows:
                prequential_rows.append({
                    'field': field, 'arm': row['arm'], 'budget': budget,
                    'attempts': row['attempts'], 'successes': row['successes'],
                    'hits': row['episodes']['detected_within6h'],
                    'episodes': row['episodes']['known_onsets'],
                    'FPR': row['false_alarm_fraction'], 'AP': row['event_AP'],
                    'MSE': row['node_error']['all_valid_nodes']['MSE_ug_m3_squared'],
                })
            feedback = combined['feedback'][str(budget)]
            counts = feedback['final_feedback_counts_per_node']
            losses = feedback['final_cumulative_losses_full_diagonal']
            if not sum(counts):
                raise ValueError(f'no paid prequential feedback: {field} K{budget}')
            mean_loss = lambda arm: sum(
                loss / max(1, count) for loss, count in zip(losses[arm], counts)) / len(counts)
            adaptation.append({
                'field': field, 'budget': budget,
                'static_MSE': by_arm['static_mixture']['node_error']['all_valid_nodes']['MSE_ug_m3_squared'],
                'feedback_MSE': by_arm['paid_feedback']['node_error']['all_valid_nodes']['MSE_ug_m3_squared'],
                'static_hits': by_arm['static_mixture']['episodes']['detected_within6h'],
                'feedback_hits': by_arm['paid_feedback']['episodes']['detected_within6h'],
                'mean_full_weight': feedback['mean_full_weight'],
                'mean_full_loss': mean_loss(0),
                'mean_diagonal_loss': mean_loss(1),
            })
    static_weights = []
    for fit_id, plan in prequential['fits'].items():
        for budget, calibration in plan['control_calibrations'].items():
            static_weights.append({'fit_id': fit_id, 'budget': int(budget),
                                   'full_weight': calibration['static_fit']['full_weight']})
    if (len(prequential_rows) != 40 or len(prequential_contrasts) != 32
            or len(adaptation) != 8 or len(static_weights) != 6
            or prequential['strict_superiority_count_of32'] != 0
            or prequential['strict_allcontrol_cells']):
        raise ValueError('prequential dashboard extraction does not match the frozen negative result')
    prequential_resources = {
        'wall_time_seconds': prequential['provenance']['wall_time_seconds'],
        'peak_rss_bytes': max(stage['peak_rss_bytes'] for stage in prequential['provenance']['stages']),
    }
    return {'semantic_curve': semantic_curve, 'semantic_invariance': semantic_invariance, 'semantic_fresh': semantic_fresh, 'semantic_transfer': semantic_transfer, 'semantic_alignment': semantic_alignment, 'semantic_paid': semantic_paid, 'semantic_subset': semantic_subset, 'p1': p1_rows, 'beijing': beijing_rows, 'beijing_comparisons': beijing['comparisons'],
            'lab': lab_rows, 'lab_geometry': lab['geometry'], 'epa': epa_rows,
            'frontier': frontier_rows, 'threshold': threshold_rows,
            'estimator': {'rows': estimator_rows, 'decision': estimator['decision'],
                          'resources': estimator_resources},
            'covariance': {'rows': covariance_rows, 'contrasts': covariance_contrasts,
                           'decision': covariance['decision'], 'resources': covariance_resources},
            'risk': {'rows': risk_rows, 'identity_pass_count': risk['identity_pass_count'],
                     'dominance_pass_count': risk['dominance_pass_count'],
                     'max_parity_error': risk['max_parity_error'], 'resources': risk_resources},
            'prequential': {'rows': prequential_rows, 'contrasts': prequential_contrasts,
                             'adaptation': adaptation, 'static_weights': static_weights,
                             'decision': prequential['decision'], 'resources': prequential_resources,
                             'strict_superiority_count_of32': prequential['strict_superiority_count_of32'],
                             'strict_allcontrol_cells': len(prequential['strict_allcontrol_cells'])},
            'history': {'rows': history_rows, 'controls': history_controls,
                        'cost_bounds': history['cost_bounds'], 'resources': history_resources,
                        'boundaries': history['boundaries']},
            'actionvalue': {'rows': action_rows,
                            'unique_improving_windows': actionvalue['decision_windows_with_any_nonbaseline_pareto'],
                            'resources': action_resources, 'scope_warnings': actionvalue['scope_warnings'],
                            'decision': actionvalue['decision'], 'parent': actionvalue['parent']},
            'chronological_actionvalue': {'rows': chronological_rows, 'statuses': chronological_statuses,
                                          'resources': chronological_resources,
                                          'decision': chronological['decision'],
                                          'scope_warnings': chronological['scope_warnings']},
            'chronological_dwell': {'rows': dwell_rows, 'resources': dwell_resources,
                                    'decision': dwell['decision'], 'hold_hours': dwell['hold_hours']},
            'dwell_ceiling': {'cells': ceiling_cells, 'windows': ceiling_windows,
                              'resources': ceiling_resources, 'decision': ceiling['decision']},
            'dwell_fixed': {'cells': fixed_cells, 'rows': fixed_rows,
                            'resources': fixed_resources, 'decision': fixed['decision']},
            'continuous': {'rows': continuous_rows, 'selections': continuous_selection,
                           'contrasts': continuous_contrasts, 'resources': continuous_resources,
                           'decision': continuous['decision'],
                           'score_audit': {'crossings': score_audit['crossings'],
                               'static_ties': score_audit['static_ties'],
                               'native_replay': score_audit['native_replay'],
                               'threshold_refit': score_audit['threshold_refit']}},
            'tied_static': {'rows': tied_rows, 'cells': tied_cells, 'resources': tied_resources,
                            'decision': tied['decision']},
            'task_reporting': {'rows': reporting_rows, 'resources': reporting_resources,
                               'decision': reporting['decision']},
            'reporting_refresh': {'rows': refresh_rows, 'resources': refresh_resources,
                                  'parity': refresh['result']['parity'], 'decision': refresh['decision']},
            'positive_refresh': {'rows': positive_rows, 'resources': positive_resources,
                                 'parity': positive['result']['parity'], 'decision': positive['decision']},
            'rendezvous': {'rows': rendezvous_rows, 'resources': rendezvous_resources,
                           'decision': rendezvous_decision},
            'ack_clearing': {'rows': ack_rows, 'resources': ack_resources,
                             'parity': ack_parity, 'decision': ack_decision},
            'ack_promise': {'rows': promise_rows, 'resources': promise_resources,
                            'parity': promise_parity, 'decision': promise_decision, 'posthoc_attribution': promise_attribution},
            'batadal': batadal_rows, 'batadal_gate': batadal['gate'],
            'runtime': {'measurements': runtime['measurements'],
                        'resources': runtime['build_resource_acceptance'],
                        'boundary': runtime['claim_boundary']}, 'checked_artifacts': checked}


def build_data(as_of, root=ROOT):
    records = load_records(root)
    state = yaml.safe_load((root / 'ACTIVE_RESEARCH_STATE.yaml').read_text())
    sources = yaml.safe_load((root / 'configs/datasets/sources.yaml').read_text())['research_sources']
    artifacts = {a['path']: a for r in records for a in r['artifacts']}
    git = lambda *args: subprocess.check_output(['git', *args], cwd=root, text=True).strip()
    ledger = []
    for row in records:
        ledger.append({key: row.get(key) for key in ('id', 'date', 'status', 'lifecycle',
            'evidence_class', 'summary', 'config', 'commit', 'raw_result')} |
            {'family': family(row['id']), 'review': review_hint(row['id']),
             'config_exists': bool(row.get('config') and
                safe_path(row['config'], root).is_file()), 'artifacts': [
                    {'path': a['path'], 'size_bytes': a['size_bytes'],
                     'exists': safe_path(a['path'], root).is_file()} for a in row['artifacts']]})
    dates = sorted({r['date'] for r in records})
    return {'schema': 'autorole.research_dashboard.derived.v1', 'as_of': as_of,
        'evidence_until': dates[-1], 'commit': git('rev-parse', 'HEAD'),
        'branch': git('branch', '--show-current'), 'dirty_paths': git('status', '--short').splitlines(),
        'counts': {'records': len(records), 'contracts': len({r['contract_id'] for r in records
                if r.get('contract_id')}), 'artifacts': len(artifacts),
                'artifact_bytes': sum(a['size_bytes'] for a in artifacts.values()),
                'missing_artifacts': sum(not safe_path(p, root).is_file() for p in artifacts)},
        'timeline': [{'date': day, 'records': sum(r['date'] == day for r in records)} for day in dates],
        'state': {key: state.get(key) for key in ('status', 'phase', 'updated_at', 'active_goal',
            'latest_decision', 'ranked_hypotheses', 'current_experiment', 'hard_blockers', 'next_action')},
        'ledger': ledger, 'tables': headline_tables(records, root), 'featured_ids': IDS,
        'references': {key: {field: sources[key][field] for field in ('title', 'url', 'method', 'verified')}
                       for key in ('kang_yun_casa_2026', 'chi_cst_2026', 'cats_ijcai_2026',
                           'dennler_drift_2022', 'mariotte_channel_combination_vad_osd_2024',
                           'rahou_bredin_multilatency_segmentation_2024',
                           'li_kontar_negative_transfer_structure_2022', 'wang_li_yue_wu_dynamic_sparse_mgp_2025',
                           'ngo_durisi_popovski_information_correctness_2025',
                           'chiariotti_saggese_munari_badia_popovski_push_pull_2025',
                           'sivan_gabel_schuster_automon_2022',
                           'tang_sun_gurewitz_johnson_pwmac_2011',
                           'chawande_deshpande_event_rx_window_2026',
                           'ruiz_guirola_correlated_activity_duty_cycling_2024')},
        'boundaries': {'derived_view_only': True, 'index': 'EXPERIMENT_INDEX.jsonl',
            'held_dataset_values_opened': False, 'experiments_rerun': False,
            'headline_hashes_checked_only': True, 'all_artifact_hashes_rechecked': False}}


def render_standalone(data, root=ROOT):
    ui = root / 'dashboard'
    html = (ui / 'index.html').read_text()
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    html = html.replace('data-repo-base="../"', 'data-repo-base="./"')
    html = html.replace('<link rel="stylesheet" href="styles.css">',
                        '<style>'+(ui / 'styles.css').read_text()+'</style>')
    for name, contents in [('evidence-data.js', 'window.AUTOROLE_EVIDENCE='+encoded+';'),
                           ('review-content.js', (ui / 'review-content.js').read_text()),
                           ('app.js', (ui / 'app.js').read_text())]:
        html = html.replace(f'<script src="{name}"></script>', '<script>'+contents+'</script>')
    return MARKER+'\n'+html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--as-of', default=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat())
    parser.add_argument('--check', action='store_true', help='check derived files without rewriting')
    args = parser.parse_args()
    datetime.strptime(args.as_of, '%Y-%m-%d')
    data = build_data(args.as_of)
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
    generated = UI / 'evidence-data.js'
    standalone = ROOT / 'AutoRole_research_dashboard.html'
    contents = '// Derived from EXPERIMENT_INDEX.jsonl; regenerate, do not use as a second ledger.\nwindow.AUTOROLE_EVIDENCE='+encoded+';\n'
    html = render_standalone(data)
    if args.check:
        # Git/dirty provenance can change after generation; verify tables and source identity.
        previous = generated.read_text().split('window.AUTOROLE_EVIDENCE=', 1)[1].rstrip(';\n')
        old = json.loads(previous)
        for key in ('counts', 'tables', 'ledger', 'state', 'references', 'evidence_until', 'as_of'):
            if old[key] != data[key]:
                raise ValueError(f'dashboard snapshot is stale: {key}')
        if standalone.read_text() != render_standalone(old):
            raise ValueError('standalone page differs from current assets or saved snapshot')
    else:
        if standalone.exists() and MARKER not in standalone.read_text():
            raise FileExistsError('preserve unrelated existing HTML')
        generated.write_text(contents)
        standalone.write_text(html)
    print(json.dumps({'output': str(standalone), 'size_bytes': standalone.stat().st_size,
        'counts': data['counts'], 'headline_artifacts_verified': len(data['tables']['checked_artifacts']),
        'check': args.check}, ensure_ascii=False))


if __name__ == '__main__':
    main()
