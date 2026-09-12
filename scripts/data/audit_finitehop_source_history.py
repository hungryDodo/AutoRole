#!/usr/bin/env python3
"""Outcome-free receipt-history audit of the frozen finite-hop v2 schedule."""
import argparse
import json
import sys

from run_indoor_spatial_received_covariance import ROOT, _sha, _exclusive_json


def summarize_history(actions, received, node_count):
    """Age immediately BEFORE current receipts; bootstrap at sample zero for all."""
    import numpy as np
    actions, received = np.asarray(actions), np.asarray(received)
    if actions.ndim != 2 or received.shape != actions.shape or received.dtype != bool:
        raise ValueError('expected aligned actions and boolean receipt mask')
    if not np.issubdtype(actions.dtype, np.integer) or np.any(actions < 0) or np.any(actions >= node_count):
        raise ValueError('invalid origins')
    last = np.zeros(node_count, dtype=int)
    counts = np.zeros(node_count, dtype=int)
    ages, receipt_ages, churn = [], [], []
    previous = set()
    for step, (row, mask) in enumerate(zip(actions, received), 1):
        if len(set(row.tolist())) != len(row):
            raise ValueError('duplicate scheduled origins')
        age = step - last
        ages.extend(age.tolist())
        origins = row[mask]
        receipt_ages.extend(age[origins].tolist())
        current = set(origins.tolist())
        if step > 1:
            churn.append(len(current.symmetric_difference(previous)))
        previous = current
        last[origins] = step
        counts[origins] += 1
    def stats(values):
        return None if not values else dict(mean=float(np.mean(values)),
            median=float(np.median(values)), p95=float(np.quantile(values, .95)), maximum=int(max(values)))
    return {'per_origin_counts': counts.tolist(), 'distinct_origins': int(np.count_nonzero(counts)),
            'all_origin_pre_receipt_age_steps': stats(ages),
            'delivered_origin_pre_receipt_age_steps': stats(receipt_ages),
            'mean_adjacent_receipt_set_symmetric_difference': float(np.mean(churn)) if churn else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({'ready': True, 'opens_native_source': False, 'writes_output': False}))
        return 0
    import numpy as np
    sys.path.insert(0, str(ROOT / 'src'))
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    from autorole.sim.received_reports import report_receive_mask, count_matched_receive_mask
    parent = ROOT / 'outputs/p1r_indoor/indoor_spatial_finitehop_pilot_v2.json'
    expected = 'b5e59d929d9f0ee8efc0d6e31390d53563d4745cbf13e4408404ac1660ca46c7'
    if _sha(parent) != expected:
        raise ValueError('historical v2 identity mismatch')
    payload = json.loads(parent.read_text())
    config, result = payload['config'], payload['result']
    mesh, geometry = geometry_connected_radius(np.asarray(result['geometry']['physical_positions']))
    if geometry != result['geometry']:
        raise ValueError('geometry mismatch')
    panels = {}
    for seed in config['roster_seeds']:
        trace, cut = _trimmed_pair_schedule(config['requested_steps'], 'pair_balanced_13',
            roster=np.random.default_rng(seed).permutation(mesh.node_count))
        actions = np.asarray([np.flatnonzero(row) for row in trace.actions[1:]])
        for horizon in (1, 2):
            rows = []
            for observer in range(mesh.node_count):
                local = report_receive_mask(mesh, actions, observer=observer, horizon=horizon)
                remote = count_matched_receive_mask(mesh, actions, observer=observer,
                    horizon=horizon, seed=config['origin_control_seed'])
                np.testing.assert_array_equal(local.sum(axis=1), remote.sum(axis=1))
                np.testing.assert_array_equal(local[actions == observer], remote[actions == observer])
                rows.append({'observer': observer, 'local': summarize_history(actions, local, mesh.node_count),
                             'random_origin': summarize_history(actions, remote, mesh.node_count)})
            panels[f'{seed}/h{horizon}'] = rows
    output = ROOT / 'outputs/p1r_indoor/indoor_spatial_finitehop_source_history_v1.json'
    _exclusive_json(output, {'parent': str(parent.relative_to(ROOT)), 'parent_sha256': expected,
        'scope': 'posthoc outcome-free frozen-prefix schedule; identical in both phases',
        'age_unit': 'binned schedule steps, not raw 10-second native samples',
        'bootstrap': 'all sources last received at sample 0; age measured before current receipt',
        'limitation': 'origin frequency, support, age and spatial distance change jointly; no pure distance effect',
        'panels': panels})
    print(json.dumps({'output': str(output), 'panels': len(panels)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
