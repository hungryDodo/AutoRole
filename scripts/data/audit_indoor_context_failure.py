#!/usr/bin/env python3
"""Decompose retained context-comparator failures without selecting a policy."""
from collections import defaultdict
from math import isclose, isfinite
from statistics import mean

from audit_indoor_exchange_static import main as run
from run_indoor_local_pair_prediction import ROOT

CONFIG = ROOT / 'configs/tasks/indoor_context_failure_audit.yaml'


def analyze(parent):
    result = {}
    for name, panel in parent['result']['calibration'].items():
        windows = []
        for row in panel['decisions']:
            losses = row['losses']
            if not all(isfinite(x) for x in losses.values()):
                raise ValueError('nonfinite loss')
            windows.append(dict(step=row['step'],
                context_minus_pair=losses['context']-losses['pair'],
                context_minus_retain=losses['context']-losses['retain']))
        if not windows or len({r['step'] for r in windows}) != len(windows):
            raise ValueError('distinct nonempty windows required')
        delta = [r['context_minus_pair'] for r in windows]
        if not isclose(mean(delta), panel['means']['context']-panel['means']['pair'], abs_tol=1e-14):
            raise ValueError('retained mean mismatch')
        grouped = defaultdict(list)
        for row in panel['errors']:
            if not all(isfinite(row[k]) for k in ('prediction', 'target')):
                raise ValueError('nonfinite gain')
            grouped[row['donor'], row['recipient']].append(row)
        pairs = []
        for (a, b), rows in sorted(grouped.items()):
            pairs.append(dict(donor=a, recipient=b, count=len(rows),
                mean_predicted_gain=mean(r['prediction'] for r in rows),
                mean_realized_gain=mean(r['target'] for r in rows),
                predicted_positive=sum(r['prediction'] > 0 for r in rows),
                positive_prediction_negative_target=sum(r['prediction'] > 0 and r['target'] < 0 for r in rows)))
        harm = sum(max(x, 0) for x in delta)
        help_ = sum(max(-x, 0) for x in delta)
        assert isclose(harm-help_, sum(delta), abs_tol=1e-14)
        result[name] = dict(windows=windows, pairs=pairs, mean_excess_loss=mean(delta),
            harmed=sum(x > 0 for x in delta), helped=sum(x < 0 for x in delta), tied=sum(x == 0 for x in delta),
            gross_harm=harm, gross_help=help_, largest_harm_fraction=max(max(delta), 0)/harm if harm else None,
            candidates=sum(r['count'] for r in pairs),
            predicted_positive=sum(r['predicted_positive'] for r in pairs),
            positive_prediction_negative_target=sum(r['positive_prediction_negative_target'] for r in pairs))
    return result


def main(argv=None):
    return run(argv, config=CONFIG, evaluator=analyze)


if __name__ == '__main__':
    raise SystemExit(main())
