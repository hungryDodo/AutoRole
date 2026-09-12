"""Outcome-free persistent reporting assignments and explicit budget accounting."""
from numbers import Integral
import numpy as np
from .local_control_loop import _checked_credits


def transfer_reporting(actions, adjacency, donor, recipient, start, stop):
    a,g=np.asarray(actions),np.asarray(adjacency)
    if a.ndim!=2 or not a.size or a.dtype!=bool:
        raise ValueError('boolean time-node schedule required')
    n=a.shape[1]
    if (g.shape!=(n,n) or g.dtype!=bool or np.diag(g).any() or
            not all(isinstance(x,Integral) and not isinstance(x,(bool,np.bool_)) for x in (donor,recipient,start,stop)) or
            not (0<=donor<n and 0<=recipient<n and donor!=recipient and 1<=start<stop<=len(a))):
        raise ValueError('invalid pair, graph or nonbootstrap interval')
    if not (g[donor,recipient] and g[recipient,donor]) or g[:,donor].sum()!=g[:,recipient].sum():
        raise ValueError('mutual equal-fanout neighbors required')
    out=a.copy()
    times=np.flatnonzero(a[start:stop,donor]&~a[start:stop,recipient])+start
    out[times,donor]=False;out[times,recipient]=True
    # If both already report, retain both: never silently drop a report.
    if not np.array_equal(a.sum(1),out.sum(1)):raise AssertionError('report count changed')
    return out


def reporting_budget_audit(actions, *, credit_period, credit_refill, credit_capacity):
    a=np.asarray(actions)
    if a.ndim!=2 or not a.size or a.dtype!=bool:raise ValueError('boolean schedule required')
    period,refill,capacity=_checked_credits(credit_period,credit_refill,credit_capacity)
    n=a.shape[1];balance=[int(capacity)]*n;pool=n*int(capacity)
    minimum=balance.copy();pool_min=pool;first_node_failure=None;first_pool_failure=None
    for step,mask in enumerate(a):
        if step:
            balance=[min(int(capacity),x+int(refill)) for x in balance]
            pool=min(n*int(capacity),pool+n*int(refill))
        balance=[x-int(flag)*int(period) for x,flag in zip(balance,mask)]
        pool-=int(mask.sum())*int(period)
        minimum=[min(x,y) for x,y in zip(minimum,balance)];pool_min=min(pool_min,pool)
        if min(balance)<0 and first_node_failure is None:first_node_failure=step
        if pool<0 and first_pool_failure is None:first_pool_failure=step
    return dict(per_node_feasible=first_node_failure is None,pooled_feasible=first_pool_failure is None,
        first_node_failure=first_node_failure,first_pool_failure=first_pool_failure,
        minimum_per_node_credits=minimum,minimum_pool_credits=pool_min,
        reports_per_node=a.sum(0).tolist())
