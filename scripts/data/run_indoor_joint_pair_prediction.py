#!/usr/bin/env python3
"""Retained-label joint endpoint utility pilot, no native replay."""
import yaml
from audit_indoor_exchange_static import main as run
from run_indoor_local_pair_prediction import ROOT, score
from autorole.data.local_joint_pair_prediction import fit_joint_pair

CONFIG = ROOT / 'configs/tasks/indoor_joint_pair_prediction.yaml'


def analyze(parent):
    cfg=yaml.safe_load(CONFIG.read_bytes())
    result=score(parent['result']['panels'],cfg,pair_fitter=fit_joint_pair)
    original=parent['result']['prediction']['variants']['linear11']['calibration']
    for variant in result['variants'].values():
        for name,panel in variant['calibration'].items():
            for baseline in ('retain','static_pair_rule','age','always_transfer','oracle'):
                if panel['means'][baseline]!=original[name]['means'][baseline]:
                    raise ValueError('baseline changed')
    return result


def main(argv=None):
    return run(argv,config=CONFIG,evaluator=analyze)


if __name__=='__main__':
    raise SystemExit(main())
