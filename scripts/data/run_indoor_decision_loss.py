#!/usr/bin/env python3
"""Matched-model MSE versus finite-action SPO+ on retained training windows."""
from collections import defaultdict
import numpy as np
import yaml
from audit_indoor_exchange_static import main as run
from run_indoor_local_pair_prediction import ROOT, score, candidates
from autorole.data.local_joint_pair_prediction import JointPairScore, wire, features
from autorole.data.local_decision_loss import fit_finite_action

CONFIG=ROOT/'configs/tasks/indoor_decision_loss.yaml'


def analyze(parent):
    import scipy
    cfg=yaml.safe_load(CONFIG.read_bytes()); panels=parent['result']['panels']
    units={};bywindow=defaultdict(list)
    for name,panel in panels.items():
        for row in panel['samples']:
            if row['step']+cfg['horizon']>cfg['fit_cut']:continue
            bywindow[(name.split('_direct_')[0],row['step'])]
            for i,a,b in candidates(row):
                key=(name.split('_direct_')[0],row['step'],a,b)
                units.setdefault(key,len(units))
    for key,i in units.items():bywindow[key[:2]].append(i)
    fitted={}
    def fitter(donor,recipient,target,*,representation,alpha):
        a,b=wire(donor),wire(recipient);y=np.asarray(target)
        if len(y)!=len(units):raise ValueError('training unit mismatch')
        endpoints=np.concatenate((a,b));mu=endpoints.mean(0);sd=endpoints.std(0);sd[sd<1e-12]=1.
        x=features((a-mu)/sd,(b-mu)/sd,'linear22')
        windows=[(np.vstack((np.zeros((1,23)),x[ids])),np.r_[0.,y[ids]]) for ids in bywindow.values()]
        w,stats=fit_finite_action(windows,objective=representation,bound=cfg['coefficient_bound'])
        fitted[representation]=stats
        return JointPairScore(mu,sd,w,'linear22')
    result=score(panels,cfg,pair_fitter=fitter)
    reference=parent['result']['prediction']['variants']['linear11']['calibration']
    for variant in result['variants'].values():
        for name,panel in variant['calibration'].items():
            for baseline in ('retain','static_pair_rule','age','always_transfer','oracle'):
                if panel['means'][baseline]!=reference[name]['means'][baseline]:
                    raise ValueError('baseline changed')
    result.update(training_windows=len(bywindow),solver=fitted,scipy_version=scipy.__version__)
    return result


def main(argv=None):return run(argv,config=CONFIG,evaluator=analyze)


if __name__=='__main__':raise SystemExit(main())
