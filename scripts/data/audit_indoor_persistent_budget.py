#!/usr/bin/env python3
"""Audit persistent responsibility under original and pooled reporting budgets."""
import hashlib
import numpy as np
import yaml
from audit_indoor_exchange_static import main as run
from run_indoor_local_timing import ROOT,schedules
from autorole.data.persistent_reporting import transfer_reporting,reporting_budget_audit

CONFIG=ROOT/'configs/tasks/indoor_persistent_budget_audit.yaml'


def analyze(parent):
    cfg=yaml.safe_load(CONFIG.read_bytes())
    def checked(path):
        raw=(ROOT/path).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=parent['provenance']['configs'][path]:raise ValueError('schedule config changed')
        return yaml.safe_load(raw)
    tc=checked('configs/tasks/indoor_local_timing_pilot.yaml')
    pc=checked('configs/tasks/indoor_local_student_peer_control.yaml')
    graph=np.zeros((13,13),bool)
    for a,b in parent['result']['geometry']['undirected_edges']:graph[a,b]=graph[b,a]=True
    pairs=[(a,b) for a in range(13) for b in range(13) if graph[a,b] and graph[:,a].sum()==graph[:,b].sum()]
    budgets={k:cfg[k] for k in ('credit_period','credit_refill','credit_capacity')};result={}
    for seed in pc['roster_seeds']:
        tapes=schedules(859,seed,pc,tc)
        for arm in ('static_pair','periodic_staggered'):
            base=tapes[arm];checks=0
            for name,panel in parent['result']['panels'].items():
                if not name.startswith(f'{seed}_{arm}_'):continue
                for row in panel['samples']:
                    if not np.array_equal(base[row['step']],row['masks'][0]):raise ValueError('retained schedule mismatch')
                    checks+=1
            if checks!=236:raise ValueError('missing retained schedule checks')
            original=reporting_budget_audit(base,**budgets)
            if not original['per_node_feasible']:raise ValueError('original schedule infeasible')
            rows=[]
            for duration in cfg['durations']:
                for start in cfg['starts']:
                    for a,b in pairs:
                        changed=transfer_reporting(base,graph,a,b,start,start+duration)
                        if not np.array_equal(changed.astype(int)@graph.sum(0),base.astype(int)@graph.sum(0)):
                            raise ValueError('receipt count changed')
                        audit=reporting_budget_audit(changed,**budgets)
                        rows.append(dict(start=start,duration=duration,donor=a,recipient=b,
                            moved_reports=int(np.count_nonzero(base[:,a]&~changed[:,a])),
                            switching_delta=int(2*(np.count_nonzero(changed[1:]!=changed[:-1])-np.count_nonzero(base[1:]!=base[:-1]))),
                            **audit))
            result[f'{seed}_{arm}']=dict(baseline=original,mask_checks=checks,rows=rows)
    return result


def main(argv=None):return run(argv,config=CONFIG,evaluator=analyze)


if __name__=='__main__':raise SystemExit(main())
