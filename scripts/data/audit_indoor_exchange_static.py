#!/usr/bin/env python3
"""Posthoc fixed-pair confound audit, not a closed-loop policy evaluation."""
import argparse
import json
import subprocess
import time
from run_indoor_spatial_received_covariance import ROOT, _sha, _inside_output, _exclusive_json

CONFIG = ROOT / 'configs/tasks/indoor_exchange_static_audit.yaml'


def analyze(panel):
    import numpy as np
    rows = sorted(panel['samples'], key=lambda r: r['step'])
    if len(rows) != 4 or len({r['step'] for r in rows}) != 4:
        raise ValueError('four distinct time samples required')
    mappings = []
    winners = []
    for row in rows:
        masks = np.asarray(row['masks'], dtype=bool)
        mapping = {None: float(row['cumulative_mse'][0])}
        if not row['feasible'][0]: raise ValueError('infeasible baseline')
        for mask, valid, loss in zip(masks[1:], row['feasible'][1:], row['cumulative_mse'][1:]):
            donor = np.flatnonzero(masks[0] & ~mask)
            recipient = np.flatnonzero(~masks[0] & mask)
            if len(donor) != 1 or len(recipient) != 1: raise ValueError('not one swap')
            if valid:
                pair = (int(donor[0]), int(recipient[0]))
                if pair in mapping: raise ValueError('duplicate pair')
                mapping[pair] = float(loss)
        if not np.isfinite(list(mapping.values())).all(): raise ValueError('invalid losses')
        # Baseline wins exact ties; then deterministic lexicographic pair order.
        ordered = [None] + sorted(k for k in mapping if k is not None)
        winners.append(min(ordered, key=mapping.get))
        mappings.append(mapping)
    pairs = [None] + sorted({p for m in mappings for p in m if p is not None})
    table = np.array([[m.get(pair, m[None]) for m in mappings] for pair in pairs])
    best_fixed = int(table.mean(1).argmin())
    fit_pair = int(table[:, :2].mean(1).argmin())
    oracle = table.min(0)
    baseline = table[0]
    oracle_gain = float(np.mean(baseline - oracle))
    fixed_gain = float(np.mean(baseline - table[best_fixed]))
    def mean_gain(reference, candidate): return float(np.mean(reference - candidate))
    return dict(steps=[r['step'] for r in rows], rules=[dict(pair=p, losses=t.tolist(),
                    applicable=[p is None or p in m for m in mappings]) for p, t in zip(pairs, table)],
        window_winners=winners, best_fixed_pair=pairs[best_fixed], first_two_selected_pair=pairs[fit_pair],
        oracle_mean_gain=oracle_gain, fixed_hindsight_mean_gain=fixed_gain,
        fixed_hindsight_capture_fraction=fixed_gain/oracle_gain if oracle_gain > 0 else None,
        first_two_gain=mean_gain(baseline[:2], table[fit_pair, :2]),
        last_two_gain=mean_gain(baseline[2:], table[fit_pair, 2:]),
        last_two_oracle_gain=mean_gain(baseline[2:], oracle[2:]),
        baseline_mean=float(baseline.mean()))


def main(argv=None, *, config=CONFIG, evaluator=None):
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args(argv)
    content = config.read_bytes(); cfg = yaml.safe_load(content)
    if not args.run: print(json.dumps(dict(ready=True, opens_native=False))); return 0
    output = _inside_output(ROOT / cfg['output_json'])
    if _sha(ROOT / cfg['parent']) != cfg['parent_sha256']: raise ValueError('parent changed')
    started = time.perf_counter()
    parent = json.loads((ROOT / cfg['parent']).read_text())
    result = (evaluator(parent) if evaluator is not None else
              {name: analyze(panel) for name, panel in parent['result']['panels'].items()})
    if config.read_bytes() != content: raise ValueError('design changed')
    _exclusive_json(output, dict(schema=cfg['schema'], config=cfg, result=result,
        elapsed_seconds=time.perf_counter()-started, provenance=dict(config_sha256=_sha(config),
            commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            command=__import__('sys').argv)))
    print(json.dumps(dict(output=str(output), panels=len(result)))); return 0


if __name__ == '__main__': raise SystemExit(main())
