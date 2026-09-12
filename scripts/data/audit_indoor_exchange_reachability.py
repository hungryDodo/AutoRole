#!/usr/bin/env python3
"""Topology restriction of retained illegal exchange opportunities."""
from run_indoor_spatial_received_covariance import ROOT
from audit_indoor_exchange_static import main as run

CONFIG = ROOT / 'configs/tasks/indoor_exchange_reachability.yaml'


def distances(nodes, edges):
    import numpy as np
    d = np.full((nodes, nodes), np.inf)
    np.fill_diagonal(d, 0)
    for a, b in edges:
        if a == b or not 0 <= a < nodes or not 0 <= b < nodes:
            raise ValueError('invalid undirected edge')
        d[a, b] = d[b, a] = 1
    for k in range(nodes): d = np.minimum(d, d[:, k, None] + d[None, k, :])
    return d


def restrict(panel, distance):
    import numpy as np
    rows = []
    for sample in panel['samples']:
        masks = np.asarray(sample['masks'], bool)
        hops = [0.]
        pairs = [None]
        for mask in masks[1:]:
            donor = np.flatnonzero(masks[0] & ~mask)
            recipient = np.flatnonzero(~masks[0] & mask)
            if len(donor) != 1 or len(recipient) != 1: raise ValueError('not one swap')
            a, b = int(donor[0]), int(recipient[0])
            pairs.append([a, b]); hops.append(float(distance[a, b]))
        choices = {}
        for name, bound in [('onehop', 1), ('twohop', 2), ('unrestricted', float('inf'))]:
            ids = [i for i, h in enumerate(hops) if sample['feasible'][i]
                   and (name == 'unrestricted' or h <= bound)]
            if 0 not in ids: raise ValueError('missing baseline')
            best = min(ids, key=lambda i: sample['cumulative_mse'][i])
            choices[name] = dict(eligible_count=len(ids), best_candidate=best, pair=pairs[best],
                distance=hops[best] if np.isfinite(hops[best]) else None,
                cumulative_mse=sample['cumulative_mse'][best])
        rows.append(dict(step=sample['step'], baseline=sample['cumulative_mse'][0], choices=choices))
    baseline = float(np.mean([r['baseline'] for r in rows]))
    if baseline <= 0: raise ValueError('nonpositive baseline')
    gains = {name: float(np.mean([r['baseline']-r['choices'][name]['cumulative_mse'] for r in rows]))
             for name in ('onehop', 'twohop', 'unrestricted')}
    return dict(samples=rows, baseline_mean=baseline, mean_gains=gains,
        relative_gain_percent={name:100*g/baseline for name,g in gains.items()},
        retained_fraction={name:g/gains['unrestricted'] if gains['unrestricted']>0 else None
                           for name,g in gains.items()})


def analyze(parent):
    geometry = parent['result']['geometry']
    d = distances(len(geometry['physical_positions']), geometry['undirected_edges'])
    return {name:restrict(panel, d) for name,panel in parent['result']['panels'].items()}


def main(argv=None): return run(argv, config=CONFIG, evaluator=analyze)


if __name__ == '__main__': raise SystemExit(main())
