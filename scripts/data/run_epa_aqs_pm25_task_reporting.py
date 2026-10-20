#!/usr/bin/env python3
"""Serial paid task-state reporting control frontier, not role or radio evidence."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(Path(__file__).resolve().parent)]
import run_epa_aqs_pm25_estimator_control as estimator
import run_epa_aqs_pm25_periodic_frontier as frontier
import run_epa_aqs_pm25_task_loss_factorial as guard
from audit_epa_aqs_pm25_native_windows import _desktop_ready
from autorole.data.epa_aqs_pm25_action_value import chronological_blocks
from autorole.data.epa_aqs_pm25_estimator_control import calibration_slice
from autorole.data.epa_aqs_pm25_task_reporting import (
    POLICIES, POSITIVE_POLICIES, REFRESH_POLICIES, RENDEZVOUS_POLICIES,
    evaluate_flag_reporting, evaluate_reporting,
)
from autorole.data.epa_aqs_pm25_rendezvous import LEASE_POLICIES, PROMISE_POLICIES

CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_task_reporting.yaml'
CONFIG_SHA = '5cd411eb73021062687f63c485902c50844c747f0182d383d939fa7d684d9726'
REFRESH_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_reporting_refresh_control.yaml'
REFRESH_CONFIG_SHA = '1e426e4087e1ade639ecc0185beabb03d68eb73c7259e14093cbfea839aa4d9e'
POSITIVE_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_positive_refresh_control.yaml'
POSITIVE_CONFIG_SHA = 'e0127c6c29497a3098dba377b4ff6c6951b8774fc3325a79ef45e1a2737d5962'
RENDEZVOUS_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_rendezvous.yaml'
RENDEZVOUS_CONFIG_SHA = 'dd24ed41172265763897e55190b1e996feaa7ed78347b9592284912296838f15'
LEASE_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_ack_leased_clearing.yaml'
LEASE_CONFIG_SHA = '8fdacf5aed9098045be34ead4926d851730bee7aeda0904bee4f429dbbf636af'
PROMISE_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_ack_shared_promise.yaml'
PROMISE_CONFIG_SHA = '531f800e78edbcde71d1e2d4ddfa1bc66c833ca20998fa3a7f485ff50bdcc766'
STAGE_SECONDS, TOTAL_SECONDS, BYTES = 25, 120, 1024 ** 3
SEEDS = (2026101904, 2026101905, 2026101906)
PROBABILITIES = (0., .2)


def _config(refresh_control=False, positive_control=False, rendezvous_control=False, lease_control=False,
            promise_control=False):
    if sum((refresh_control, positive_control, rendezvous_control, lease_control, promise_control)) > 1:
        raise ValueError('reporting control modes are mutually exclusive')
    path, expected = (REFRESH_CONFIG, REFRESH_CONFIG_SHA) if refresh_control else (CONFIG, CONFIG_SHA)
    if positive_control:
        path, expected = POSITIVE_CONFIG, POSITIVE_CONFIG_SHA
    if rendezvous_control:
        path, expected = RENDEZVOUS_CONFIG, RENDEZVOUS_CONFIG_SHA
    if lease_control:
        path, expected = LEASE_CONFIG, LEASE_CONFIG_SHA
    if promise_control:
        path, expected = PROMISE_CONFIG, PROMISE_CONFIG_SHA
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('frozen task-reporting design changed')
    design = yaml.safe_load(raw)
    parent = design['parent']
    if hashlib.sha256((ROOT / parent['config']).read_bytes()).hexdigest() != parent['config_sha256']:
        raise ValueError('task-reporting parent design changed')
    return design


def _reference(design):
    """Transport only identity and calendar cuts, never model, labels or old thresholds."""
    raw = (ROOT / design['parent']['artifact']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != design['parent']['sha256']:
        raise ValueError('task-reporting identity parent changed')
    parent = json.loads(raw)
    parameters = parent['cells']['chicago_2022:K4']['chronological']['parameters']
    if parameters['raw_cut_indices'] != [0, 2916, 4374, 5832]:
        raise ValueError('task-reporting parent cuts changed')
    plan = parent['frozen_parameters']['chicago_2022']['4']
    return {key: plan[key] for key in ('node_ids', 'coordinates_lat_lon', 'fit_id', 'offset',
        'training_hours', 'calibration_hours', 'calibration_start_month')}


def _native_blocks(directory, reference_sha):
    raw = (directory / 'reference.json').read_bytes()
    if not reference_sha or hashlib.sha256(raw).hexdigest() != reference_sha:
        raise ValueError('task-reporting private identity transport changed')
    plan = json.loads(raw)
    trace = frontier.load_trace(directory / 'chicago_2022.npz')
    if (len(trace.values) != 8760 or trace.values.shape[1] != 8
            or trace.deployment != 'chicago' or trace.year != 2022
            or trace.node_ids != tuple(plan['node_ids'])
            or not np.array_equal(trace.coordinates_lat_lon, plan['coordinates_lat_lon'])
            or plan['fit_id'] != 'chicago_2022' or plan['training_hours'] != 5832
            or plan['offset'] != -6):
        raise ValueError('task-reporting native identity changed')
    calibration_slice(trace, plan)
    prefix = replace(trace, timestamps_gmt=trace.timestamps_gmt[:5832],
        values=trace.values[:5832], observed=trace.observed[:5832], qualifiers=trace.qualifiers[:5832])
    _, calibration, probe, cuts = chronological_blocks(prefix)
    if cuts != (0, 2916, 4374, 5832):
        raise ValueError('task-reporting fixed cuts changed')
    return calibration, probe, plan


def _packet_accounting(row):
    wire, cost = row['wire'], row['cost']
    ack = 7 if row['policy'] == 'ack_promise2' else 3
    if (wire['synthetic_header_bytes'] != 8 or wire['data_payload_bytes'] != 8
            or wire['data_frame_bytes'] != 16 or wire['ack_payload_bytes'] != ack
            or wire['ack_frame_bytes'] != ack + 8):
        raise ValueError('task-reporting packet accounting wire changed')
    for name, count, payload in (('data_tx', cost['data_tx_attempts'], 8),
            ('data_rx', cost['data_rx_successes'], 8), ('ack_tx', cost['ack_tx_attempts'], ack),
            ('ack_rx', cost['ack_rx_successes'], ack)):
        if any(cost[name + suffix] != count * size for suffix, size in
               (('_bytes', payload + 8), ('_payload_bytes', payload), ('_header_bytes', 8))):
            raise ValueError('task-reporting packet accounting bytes changed')


def _rendezvous_accounting(row, sent, delivered):
    """Independently reconstruct paid radio modes from transaction and beacon traces."""
    detail, hours, nodes = row['rendezvous'], *sent.shape
    sink, budget = 1 << nodes, row['budget']
    tx, rx = (np.asarray(detail[key]) for key in ('radio_tx_masks', 'radio_rx_masks'))
    if (tx.shape != (hours, 2 * budget) or rx.shape != tx.shape
            or tx.dtype.kind not in 'iu' or rx.dtype.kind not in 'iu'
            or np.any(tx < 0) or np.any(rx < 0) or np.any(tx >= 2 * sink)
            or np.any(rx >= 2 * sink) or np.any(tx & rx)):
        raise ValueError('rendezvous radio masks invalid')
    expected_tx, expected_rx = np.zeros_like(tx), np.zeros_like(rx)
    controls = listens = 0
    for hour in range(hours):
        control = row['policy'] == 'paid_watch' and hour % 6 == 0
        plan = detail['plan_masks'][hour]
        awake = bool(plan & (1 << (hour % 6)))
        known = detail['known_plan_masks'][hour]
        if (detail['control_hours'][hour] != control or detail['awake_hours'][hour] != awake
                or plan not in ((3, 63) if row['policy'] in ('ack_clear2', 'ack_promise2') else
                    (7, 63) if row['policy'] == 'paid_watch' else
                    ({'fixed_dense': 63, 'fixed_sparse2': 3, 'fixed_sparse3': 7}[row['policy']],))
                or len(known) != nodes or any(mask & ~plan for mask in known)):
            raise ValueError('rendezvous awake or source knowledge invalid')
        listen, decode = detail['beacon_listen_masks'][hour], detail['beacon_decode_masks'][hour]
        if listen < 0 or listen >= sink or decode & ~listen or (not control and (listen or decode)):
            raise ValueError('rendezvous beacon masks invalid')
        for slot in range(budget):
            node, first = (budget * hour + slot + hour // 6) % nodes, 2 * slot
            if control and slot == 0:
                expected_tx[hour, first], expected_rx[hour, first] = sink, listen
                expected_rx[hour, first + 1] = sink
                controls += 1
            else:
                if awake:
                    expected_rx[hour, first] = sink
                    listens += 1
                if sent[hour, node]:
                    expected_tx[hour, first] = 1 << node
                    expected_rx[hour, first + 1] = 1 << node
                if delivered[hour, node]:
                    if not awake: raise ValueError('rendezvous delivered to sleeping receiver')
                    expected_tx[hour, first + 1] |= sink
                elif awake: expected_rx[hour, first + 1] |= sink
    recount = {'beacon_tx_attempts': controls, 'beacon_tx_bytes': 13 * controls,
        'sink_data_listen_slots': listens, 'radio_tx_subslots': sum(int(x).bit_count() for x in tx.flat),
        'radio_rx_subslots': sum(int(x).bit_count() for x in rx.flat),
        'beacon_listen_attempts': sum(int(x).bit_count() for x in detail['beacon_listen_masks']),
        'beacon_rx_successes': sum(int(x).bit_count() for x in detail['beacon_decode_masks']),
        'deferred_opportunities': sum(int(x).bit_count() for x in detail['deferred_masks']),
        'radio_wake_events': 0, 'radio_sleep_events': 0, 'radio_tx_rx_switches': 0}
    for node in range(nodes + 1):
        mode = np.where(tx & (1 << node), 1, np.where(rx & (1 << node), 2, 0))
        previous = np.column_stack((np.zeros(hours, dtype=int), mode[:, :-1]))
        recount['radio_wake_events'] += int(((previous == 0) & (mode != 0)).sum())
        recount['radio_sleep_events'] += int(((previous != 0) & (mode == 0)).sum() + (mode[:, -1] != 0).sum())
        recount['radio_tx_rx_switches'] += int(((previous != 0) & (mode != 0) & (previous != mode)).sum())
    if (not np.array_equal(tx, expected_tx) or not np.array_equal(rx, expected_rx)
            or any(detail['cost'][key] != value for key, value in recount.items())
            or row['cost']['sink_data_listen_slots'] != listens
            or recount['radio_tx_subslots'] != int(sent.sum() + delivered.sum()) + controls):
        raise ValueError('rendezvous radio accounting changed')
    if row['policy'] == 'ack_promise2':
        offers = np.asarray(detail['offered_deadlines'])
        if (offers.shape != sent.shape or offers.dtype.kind not in 'iu'
                or np.any(offers < 0) or np.any(offers >= 2**32) or np.any(offers[~delivered])):
            raise ValueError('rendezvous ACK promise trace invalid')
        maximum, extensions = 0, 0
        for hour in range(hours):
            if detail['binding_sink_until'][hour] != (maximum if hour < maximum else 0):
                raise ValueError('rendezvous receiver promise was revoked')
            current = max(maximum, int(offers[hour].max()))
            extensions += current > maximum
            maximum = current
        tail = max(0, maximum - hours)
        if (detail['boundary'] != {'phase_hours': hours, 'outstanding_promise_until': maximum if tail else 0,
                                  'unpaid_tail_hours': tail, 'costs_horizon_censored': bool(tail)}
                or detail['cost']['promise_offers'] != int(delivered.sum())
                or detail['cost']['promise_decodes'] != row['cost']['ack_rx_successes']
                or detail['cost']['receiver_plan_updates'] != hours
                or detail['cost']['promise_extensions'] != extensions):
            raise ValueError('rendezvous promise cost or horizon boundary changed')


def _compact(result, policies=POLICIES, rendezvous=False):
    """Lossless mask/state encoding; sequence/age traces derive from delivered/send masks."""
    expected = {(seed, probability, policy) for seed in SEEDS for probability in PROBABILITIES
                for policy in policies}
    for phase in result['phases'].values():
        hours, nodes = phase['hours'], len(phase['node_ids'])
        if (hours != 1458 or nodes != 8 or len(phase['rows']) != len(expected)
                or {(r['seed'], r['erasure_probability'], r['policy']) for r in phase['rows']} != expected
                or phase['truth_valid'][:24] != [False] * 24):
            raise ValueError('incomplete task-reporting matrix or cold boundary')
        for row in phase['rows']:
            masks = {}
            for name in ('send', 'delivered', 'ack'):
                matrix = np.asarray(row.pop(name + '_masks'), dtype=bool)
                if matrix.shape != (hours, nodes):
                    raise ValueError('task-reporting mask clock changed')
                masks[name] = matrix
                row[name + '_node_bitmasks'] = (matrix @ (1 << np.arange(nodes))).tolist()
            sent, delivered, ack = (masks[name] for name in ('send', 'delivered', 'ack'))
            sequences = np.asarray(row.pop('sequence_numbers'))
            expected_sequence = np.where(sent, (np.cumsum(sent, axis=0) - 1) % 65536, -1)
            cache = np.asarray(row.pop('cache_states'))
            ages = np.asarray(row.pop('receiver_ages'))
            cost = row['cost']
            if (np.any(delivered & ~sent) or np.any(ack & ~delivered)
                    or not np.array_equal(sequences, expected_sequence)
                    or cache.shape != (hours, nodes) or ages.shape != (hours, nodes)
                    or not np.array_equal(np.asarray(row['alarm']), (cache == 2).sum(axis=1) >= 2)
                    or cost['local_sensing_attempts'] != hours * nodes
                    or (not rendezvous and cost['sink_data_listen_slots'] != 4 * hours)
                    or cost['data_tx_attempts'] != int(sent.sum())
                    or cost['ack_tx_attempts'] != int(delivered.sum())
                    or cost['ack_rx_successes'] != int(ack.sum())
                    or cost['relay_transmissions'] != 0):
                raise ValueError('task-reporting accounting or wire identity changed')
            if rendezvous:
                _rendezvous_accounting(row, sent, delivered)
            _packet_accounting(row)
            row['cache_state_codes'] = (cache @ (1 << (2 * np.arange(nodes)))).tolist()
    result['encoding'] = {
        'node_bitmasks': 'node j is bit j; all hourly masks retained',
        'cache_state_codes': 'node j is bits 2j..2j+1; 0unknown 1negative 2positive',
        'sequence': 'per-node cumulative send count minus1 modulo65536 at send; -1 otherwise',
        'receiver_age': 'hour minus most recent delivered hour, or -1 if absent/expired at6h',
        'tapes': 'regenerate from saved seeds and SeedSequence rule; numpy version recorded',
    }
    if set(result['phases']) != {'calibration', 'probe'}:
        raise ValueError('task-reporting phases changed')
    return result


def _refresh_parity(result, reference=None):
    """Check duplicate zero-loss controls and, after computation only, frozen heartbeat rows."""
    zero, retained = 0, 0
    for phase, group in result['phases'].items():
        rows = {(r['seed'], r['erasure_probability'], r['policy']): r for r in group['rows']}
        for seed in SEEDS:
            age = rows[seed, 0., 'age_refresh']
            public = rows[seed, 0., 'public_refresh']
            if {k: v for k, v in age.items() if k != 'policy'} != {k: v for k, v in public.items() if k != 'policy'}:
                raise ValueError('zero-loss refresh control trajectories differ')
            zero += 1
        if reference is not None:
            old = {(r['seed'], r['erasure_probability'], r['policy']): r
                   for r in reference['phases'][phase]['rows']}
            for seed in SEEDS:
                for probability in PROBABILITIES:
                    key = seed, probability, 'transition_heartbeat'
                    if rows[key] != old[key]:
                        raise ValueError('frozen heartbeat reference row changed')
                    retained += 1
    return {'zero_loss_age_public_exact_pairs': zero, 'retained_heartbeat_exact_rows': retained}


def _positive_parity(result, reference=None):
    """Task-path equality and physical mask inclusion, not full cache/age equality."""
    pairs = retained = strict = 0
    for phase, group in result['phases'].items():
        rows = {(r['seed'], r['erasure_probability'], r['policy']): r for r in group['rows']}
        old = ({(r['seed'], r['erasure_probability'], r['policy']): r
                for r in reference['phases'][phase]['rows']} if reference is not None else {})
        for seed in SEEDS:
            for probability in PROBABILITIES:
                candidate = rows[seed, probability, 'positive_heartbeat']
                control = rows[seed, probability, 'transition_heartbeat']
                a, b = candidate['cache_state_codes'], control['cache_state_codes']
                if (len(a) != len(b) or candidate['alarm'] != control['alarm']
                        or any(((x >> (2*j)) & 3 == 2) != ((y >> (2*j)) & 3 == 2)
                               for x, y in zip(a, b) for j in range(8))):
                    raise ValueError('positive-cache or alarm trajectory changed')
                for name in ('send_node_bitmasks', 'delivered_node_bitmasks', 'ack_node_bitmasks'):
                    if len(candidate[name]) != len(control[name]) or any(x & ~y for x, y in zip(candidate[name], control[name])):
                        raise ValueError('positive refresh physical mask is not a subset')
                for name in ('fn', 'fp', 'episodes', 'evaluable_detected_within6h'):
                    if candidate[name] != control[name]:
                        raise ValueError('positive refresh task metric changed')
                for name in ('data_tx_bytes', 'ack_tx_bytes', 'source_ack_listen_slots', 'ack_timeouts'):
                    if candidate['cost'][name] > control['cost'][name]:
                        raise ValueError('positive refresh cost increased')
                for name in ('local_sensing_attempts', 'local_state_updates', 'sink_data_listen_slots'):
                    if candidate['cost'][name] != control['cost'][name]:
                        raise ValueError('positive refresh unpaid resource change')
                strict += sum(candidate['cost'][k] for k in ('data_tx_bytes', 'ack_tx_bytes')) < sum(control['cost'][k] for k in ('data_tx_bytes', 'ack_tx_bytes'))
                pairs += 1
                if reference is not None:
                    for policy in ('transition', 'transition_heartbeat'):
                        key = seed, probability, policy
                        if rows[key] != old[key]:
                            raise ValueError('retained positive-control reference row changed')
                        retained += 1
    return {'positive_path_exact_pairs': pairs, 'retained_control_exact_rows': retained,
            'strict_tx_savings_pairs': strict}


def _lease_parity(result, design, policies=RENDEZVOUS_POLICIES):
    """Read old outcomes only after computation; exact full rows, not selected metrics."""
    paired = design['paired_reference']
    raw = (ROOT / paired['artifact']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != paired['sha256']:
        raise ValueError('retained rendezvous reference identity changed')
    old, count = json.loads(raw)['result'], 0
    for name, group in old['phases'].items():
        key = lambda r: (r['seed'], r['erasure_probability'], r['policy'])
        current = {key(row): row for row in result['phases'][name]['rows']
                   if row['policy'] in policies}
        expected = len(SEEDS) * len(PROBABILITIES) * len(policies)
        if len(current) != expected or len(group['rows']) != expected or any(current.get(key(r)) != r for r in group['rows']):
            raise ValueError('retained rendezvous full row changed')
        count += len(group['rows'])
    return {'retained_rendezvous_exact_rows': count}


def _saved_flags(design):
    parent = design['parent']
    raw = (ROOT / parent['artifact']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != parent['sha256']:
        raise ValueError('saved reporting parent identity changed')
    record = json.loads(raw)
    if (record['schema'] != 'autorole.epa_task_reporting_result.v1' or record['error'] is not None
            or record['config_sha256'] != parent['config_sha256']):
        raise ValueError('saved reporting parent is not the completed frozen experiment')
    phases = {}
    for name, phase in record['result']['phases'].items():
        phases[name] = {key: phase[key] for key in ('hours', 'node_ids', 'timestamps_gmt',
                                                  'local_flags', 'truth_valid', 'truth_event')}
        successes = {r['cost']['local_sensing_successes'] for r in phase['rows']}
        if len(successes) != 1:
            raise ValueError('saved sensing success count is inconsistent')
        phases[name]['local_sensing_successes'] = successes.pop()
    return phases, record['result']


def _stage(stage, directory, data_root, reference_sha='', refresh_control=False, positive_control=False,
           rendezvous_control=False, lease_control=False, promise_control=False):
    design = (_config(promise_control=True) if promise_control else
              _config(lease_control=True) if lease_control else
              _config(rendezvous_control=True) if rendezvous_control else
              _config(positive_control=True) if positive_control else _config(refresh_control))
    policies = REFRESH_POLICIES if refresh_control else POLICIES
    if positive_control:
        policies = POSITIVE_POLICIES
    options = {'policies': policies, 'control_policy': 'age_refresh'} if refresh_control else {}
    if positive_control:
        options = {'policies': policies, 'control_policy': 'transition_heartbeat'}
    if rendezvous_control or lease_control or promise_control:
        policies = PROMISE_POLICIES if promise_control else LEASE_POLICIES if lease_control else RENDEZVOUS_POLICIES
        options = {'policies': policies, 'control_policy': 'fixed_dense', 'rendezvous': True}
    radio = rendezvous_control or lease_control or promise_control
    if stage == 'gate':
        if reference_sha:
            raise ValueError('source-free gate cannot receive native identity')
        from run_epa_aqs_pm25_continuous_control import _synthetic_blocks
        (_, calibration, probe), _ = _synthetic_blocks()
        value = _compact(evaluate_reporting(calibration, probe, **options), policies, radio)
        if refresh_control:
            _refresh_parity(value)
        if positive_control:
            _positive_parity(value)
        size = len(json.dumps(value, allow_nan=False))
        return {'source_free': True, 'rows': 72 if promise_control else 60 if lease_control else 48 if radio else 36, 'phases': 2, 'phase_hours': 1458,
                'serialized_bytes': size, 'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'}
    if stage == 'extract':
        if positive_control or radio:
            raise ValueError('saved flags replay never uses native extraction')
        if reference_sha:
            raise ValueError('extraction cannot receive identity outcomes')
        return frontier.stage_work('extract', '2022', directory, data_root)
    if stage != 'evaluate':
        raise ValueError('task-reporting stage outside frozen scope')
    if positive_control or radio:
        if reference_sha:
            raise ValueError('saved-flags replay cannot receive native identity transport')
        phases, _ = _saved_flags(design)
        return _compact(evaluate_flag_reporting(phases, **options), policies, radio)
    calibration, probe, identity = _native_blocks(directory, reference_sha)
    value = _compact(evaluate_reporting(calibration, probe, **options), policies)
    if refresh_control:
        _refresh_parity(value)
    value['identity'] = identity
    return value


def _run_stage(args, directory, started, costs, stage, reference_sha=''):
    _desktop_ready()
    remaining = TOTAL_SECONDS - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError('task-reporting campaign budget exhausted')
    target = directory / (stage + '.json')
    command = ['nice', '-n', '19', 'ionice', '-c', '3', sys.executable,
        str(Path(__file__).resolve()), '--worker-stage', stage, '--temporary', str(directory),
        '--data-root', args.data_root, '--worker-result', str(target), '--reference-sha', reference_sha]
    if args.refresh_control:
        command.append('--refresh-control')
    if getattr(args, 'positive_control', False):
        command.append('--positive-control')
    if getattr(args, 'rendezvous_control', False):
        command.append('--rendezvous-control')
    if getattr(args, 'lease_control', False):
        command.append('--lease-control')
    if getattr(args, 'promise_control', False):
        command.append('--promise-control')
    elapsed, peak = guard._run(command, min(STAGE_SECONDS, remaining), BYTES)
    value = json.loads(target.read_text())
    peak = max(peak, int(value.pop('worker_peak_rss_bytes')))
    costs.append({'stage': stage, 'wall_time_seconds': elapsed, 'peak_rss_bytes': peak})
    print(json.dumps(costs[-1]), flush=True)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--refresh-control', action='store_true', help='Compare same-six-hour age and calendar controls')
    mode.add_argument('--positive-control', action='store_true', help='Replay task-sufficient refresh from hash-bound saved flags')
    mode.add_argument('--rendezvous-control', action='store_true', help='Compare paid beacon schedule with strong public calendars')
    mode.add_argument('--lease-control', action='store_true', help='Replay ACK-leased clearing against retained rendezvous controls')
    mode.add_argument('--promise-control', action='store_true', help='Replay binding ACK awake promises with paid payload and RX holds')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-stage', choices=('gate', 'extract', 'evaluate'), help=argparse.SUPPRESS)
    parser.add_argument('--temporary', help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    parser.add_argument('--reference-sha', default='', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    design = (_config(promise_control=True) if args.promise_control else
              _config(lease_control=True) if args.lease_control else
              _config(rendezvous_control=True) if args.rendezvous_control else
              _config(positive_control=True) if args.positive_control else
              _config(True) if args.refresh_control else _config())
    if args.worker_stage:
        if not args.temporary or not args.worker_result:
            parser.error('worker requires private temporary and result paths')
        frontier.worker_limits()
        if any(os.environ.get(name) != '1' for name in guard.THREADS):
            raise RuntimeError('task reporting requires one numerical thread')
        _desktop_ready()
        stage_arguments = (args.worker_stage, Path(args.temporary), args.data_root, args.reference_sha)
        value = (_stage(*stage_arguments, promise_control=True) if args.promise_control else
                 _stage(*stage_arguments, lease_control=True) if args.lease_control else
                 _stage(*stage_arguments, rendezvous_control=True) if args.rendezvous_control else
                 _stage(*stage_arguments, positive_control=True) if args.positive_control else
                 _stage(*stage_arguments, refresh_control=True) if args.refresh_control else _stage(*stage_arguments))
        value['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        guard._exclusive(Path(args.worker_result), value)
        return 0
    if not args.actual:
        print(json.dumps({'opens_source': False, 'opens_parent': False, 'writes_output': False,
                          'phases': 2, 'policy_seed_erasure_rows': 72 if args.promise_control else 60 if args.lease_control else 48 if args.rendezvous_control else 36, 'stage_seconds': STAGE_SECONDS,
                          'total_seconds': TOTAL_SECONDS, 'memory_bytes': BYTES}))
        return 0
    if estimator._numerical_dirty():
        raise RuntimeError('commit numerical implementation and design before task-reporting pilot')
    if any(os.environ.get(name) != '1' for name in guard.THREADS):
        raise RuntimeError('task-reporting controller requires one numerical thread')
    _desktop_ready()
    launch, output = guard._state(), guard._output_path(design)
    started, costs, gate, result, active = time.monotonic(), [], None, None, 'gate'
    try:
        with tempfile.TemporaryDirectory(prefix='autorole-task-reporting-') as temporary:
            directory = Path(temporary)
            gate = _run_stage(args, directory, started, costs, 'gate')
            if (gate.get('decision') != 'SOURCE_FREE_RESOURCE_GATE_ONLY'
                    or gate.get('rows') != (72 if args.promise_control else 60 if args.lease_control else 48 if args.rendezvous_control else 36)):
                raise ValueError('task-reporting full-matrix source-free gate failed')
            if time.monotonic() - started + costs[0]['wall_time_seconds'] + 30 > TOTAL_SECONDS:
                raise TimeoutError('task-reporting projected cost exceeds frozen cap')
            if args.positive_control or args.rendezvous_control or args.lease_control or args.promise_control:
                active = 'evaluate'
                result = _run_stage(args, directory, started, costs, 'evaluate')
                if args.positive_control:
                    active = 'paired-parity'
                    _, reference = _saved_flags(design)
                    result['parity'] = _positive_parity(result, reference)
                if args.lease_control:
                    active = 'paired-parity'
                    result['parity'] = _lease_parity(result, design)
                if args.promise_control:
                    active = 'paired-parity'
                    result['parity'] = _lease_parity(result, design, LEASE_POLICIES)
                result['source_reuse'] = {'artifact': design['parent']['artifact'],
                    'sha256': design['parent']['sha256'], 'native_source_reread': False}
            else:
                active = 'identity'
                guard._exclusive(directory / 'reference.json', _reference(design))
                reference_sha = hashlib.sha256((directory / 'reference.json').read_bytes()).hexdigest()
                active = 'extract'
                extraction = _run_stage(args, directory, started, costs, 'extract')
                active = 'evaluate'
                result = _run_stage(args, directory, started, costs, 'evaluate', reference_sha)
                result['source_extraction'] = extraction
            if args.refresh_control:
                active = 'paired-parity'
                paired = design['paired_reference']
                raw = (ROOT / paired['artifact']).read_bytes()
                if hashlib.sha256(raw).hexdigest() != paired['sha256']:
                    raise ValueError('frozen reporting reference identity changed')
                result['parity'] = _refresh_parity(result, json.loads(raw)['result'])
        if time.monotonic() - started > TOTAL_SECONDS:
            raise TimeoutError('task-reporting total cost exceeded')
        if guard._state() != launch:
            raise RuntimeError('repository changed during task-reporting pilot')
        decision = 'PAID_TASK_STATE_REPORTING_ANALYTIC_FRONTIER_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
        if args.refresh_control:
            decision = 'REPORTING_REFRESH_ATTRIBUTION_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
        if args.positive_control:
            decision = 'POSITIVE_REFRESH_TASK_SUFFICIENCY_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
        if args.rendezvous_control:
            decision = 'PAID_RENDEZVOUS_FRONTIER_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
        if args.lease_control:
            decision = 'ACK_LEASED_CLEARING_CONTROL_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
        if args.promise_control:
            decision = 'ACK_SHARED_AWAKE_PROMISE_COMPLETE_NOT_ROLE_OR_ENERGY_EVIDENCE'
        error = None
    except Exception as exc:
        decision, error = 'TASK_REPORTING_INCOMPLETE_NOT_SCIENTIFIC_NEGATIVE', {
            'type': type(exc).__name__, 'message': str(exc), 'stage': active}
    record = {'schema': ('autorole.epa_ack_shared_promise_result.v1' if args.promise_control else
                        'autorole.epa_ack_leased_clearing_result.v1' if args.lease_control else
                        'autorole.epa_rendezvous_result.v1' if args.rendezvous_control else
                        'autorole.epa_positive_refresh_control_result.v1' if args.positive_control else
                        'autorole.epa_reporting_refresh_control_result.v1' if args.refresh_control
                         else 'autorole.epa_task_reporting_result.v1'),
        'config_sha256': (PROMISE_CONFIG_SHA if args.promise_control else LEASE_CONFIG_SHA if args.lease_control else RENDEZVOUS_CONFIG_SHA if args.rendezvous_control else POSITIVE_CONFIG_SHA if args.positive_control
                         else REFRESH_CONFIG_SHA if args.refresh_control else CONFIG_SHA),
        'decision': decision, 'result': result, 'source_free_gate': gate, 'error': error,
        'cost': {'wall_time_seconds': time.monotonic() - started, 'stages': costs,
                 'workers': 1, 'numerical_threads': 1, 'stage_seconds_cap': STAGE_SECONDS,
                 'total_seconds_cap': TOTAL_SECONDS, 'address_space_bytes': BYTES},
        'provenance': {'launch': launch, 'created_at': datetime.now(timezone.utc).isoformat(),
            'command': list(argv if argv is not None else sys.argv[1:]), 'numpy_version': np.__version__,
            'parent': design['parent'], 'source_years': [2022], 'held_2024_Detroit_opened': False},
        'boundaries': design['design']}
    guard._exclusive(output, record)
    print(json.dumps({'decision': decision, 'output': str(output), 'error': error}), flush=True)
    return int(error is not None)


if __name__ == '__main__':
    raise SystemExit(main())
