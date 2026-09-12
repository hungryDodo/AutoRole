#!/usr/bin/env python3
"""Sequential credit composition only; never reuse independent quality labels."""
import hashlib
import numpy as np
import yaml
from audit_indoor_exchange_static import main as run
from run_indoor_local_timing import ROOT,schedules
from autorole.data.persistent_reporting import guarded_transfer,transfer_reporting,reporting_budget_audit

CONFIG=ROOT/'configs/tasks/indoor_persistent_sequence_audit.yaml'


def analyze(parent):
    def checked(path):
        b=(ROOT/path).read_bytes()
        if hashlib.sha256(b).hexdigest()!=parent['provenance']['configs'][path]:raise ValueError('schedule config changed')
        return yaml.safe_load(b)
    tc=checked('configs/tasks/indoor_local_timing_pilot.yaml');pc=checked('configs/tasks/indoor_local_student_peer_control.yaml')
    graph=np.zeros((13,13),bool)
    for a,b in parent['result']['geometry']['undirected_edges']:graph[a,b]=graph[b,a]=True
    budget=dict(credit_period=13,credit_refill=3,credit_capacity=tc['credit_capacity']);result={}
    for name,panel in parent['result']['panels'].items():
        prefix=name.split('_direct_')[0];seed,arm=prefix.split('_',1)
        base=schedules(859,int(seed),pc,tc)[arm];rows={r['step']:r for r in panel['samples']}
        for mode in ('fixed','illegal_oracle'):
            work=base.copy();unguarded=base.copy();trace=[]
            for cal in sorted(panel['calibration'],key=lambda r:r['step']):
                row=rows[cal['step']]
                chosen=panel['static_choice'] if mode=='fixed' else min(
                    (i for i,ok in enumerate(row['feasible']) if ok),key=lambda i:row['means'][i])
                pair=row['pairs'][chosen];accepted=True
                if pair is not None:
                    a,b=pair;start=row['step'];stop=start+26
                    unguarded=transfer_reporting(unguarded,graph,a,b,start,stop)
                    before=work.copy();work,accepted=guarded_transfer(work,graph,a,b,start,stop,**budget)
                    np.testing.assert_array_equal(work[:start],before[:start])
                trace.append(dict(step=row['step'],requested_pair=pair,accepted=accepted))
            np.testing.assert_array_equal(base.sum(1),work.sum(1))
            audit=reporting_budget_audit(work,**budget)
            if not audit['per_node_feasible']:raise ValueError('guard failed')
            result[f'{name}_{mode}']=dict(trace=trace,guarded=audit,
                unguarded=reporting_budget_audit(unguarded,**budget))
    return result


def main(argv=None):return run(argv,config=CONFIG,evaluator=analyze)


if __name__=='__main__':raise SystemExit(main())
