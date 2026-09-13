#!/usr/bin/env python3
"""Post-hoc score diagnostics, not calibration fitting or a new policy evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def contrasts(scores, actual):
    scores = np.asarray(scores, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if (scores.ndim != 2 or scores.shape[0] < 2 or actual.ndim != 1
            or scores.shape[1] != actual.size or actual.size < 2
            or not np.isfinite(scores).all() or not np.isfinite(actual).all()):
        raise ValueError('finite sample-by-action scores and matching actual losses required')
    means = scores.mean(axis=0)
    gains = scores[:, :1] - scores
    return [dict(candidate=i, predicted_loss=float(means[i]), actual_loss=float(actual[i]),
                 predicted_gain=float(gains[:, i].mean()),
                 actual_gain=float(actual[0]-actual[i]),
                 paired_sample_se=float(gains[:, i].std(ddof=1)/np.sqrt(len(scores))),
                 predicted_rank=1+int(np.sum(means < means[i])),
                 actual_rank=1+int(np.sum(actual < actual[i])),
                 sign_disagrees=bool(np.sign(gains[:, i].mean()) != np.sign(actual[0]-actual[i])))
            for i in range(actual.size)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.expected_sha256:
        raise ValueError('source identity mismatch')
    source = json.loads(raw)
    rows = []
    for panel, windows in source['result']['panels']['windows'].items():
        for window in windows:
            # Exclude deterministic mean path from Monte Carlo dispersion.
            scores = np.asarray(window['scores'])[1:]
            assert scores.shape == (16, 17)
            candidates = contrasts(scores, window['actual_losses'])
            chosen = int(scores.mean(0).argmin())
            assert chosen == window['prefix_choices']['16']
            for item, pair in zip(candidates, window['pairs']):
                rows.append(dict(panel=panel, step=window['step'], pair=pair,
                                 selected=item['candidate'] == chosen, **item))
    result = dict(schema='autorole.predictive_score_audit.v1',
                  source=str(args.source), source_sha256=args.expected_sha256,
                  boundary='All stored454 windows/actions; no new source, fit, prediction or selection. '
                           'Posthoc sign/rank diagnostics, not probabilistic calibration proof. '
                           'Paired sample SE is descriptive, not confidence after action selection. '
                           'Shared paths/decoders/windows are not independent replicates.',
                  rows=rows)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(rows=len(rows), output=str(args.output))))


if __name__ == '__main__':
    main()
