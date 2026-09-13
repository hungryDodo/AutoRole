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


def persistent_losses(histories, step, values, full_actions, adjacency, predict,
                      *, assignment_steps=None, **budget):
    """Offline labels: assign for a prefix, evaluate through the entire horizon.

    None preserves the original full-horizon assignment. A shorter assignment
    restores the supplied schedule, not the old history, for its evaluation tail.
    Future values are labels only; this helper is not a causal selector.
    """
    from .local_action_utility import _schedule_losses, report_schedule_feasible
    v,a,g=map(np.asarray,(values,full_actions,adjacency))
    if v.ndim!=3 or not v.size or not np.isfinite(v).all() or a.shape[1:]!=v.shape[1:2]:
        raise ValueError('finite time/node/channel labels and matching schedule required')
    if not isinstance(step,Integral) or isinstance(step,(bool,np.bool_)) or not 1<=step<step+len(v)<=len(a):
        raise ValueError('invalid block interval')
    duration = len(v) if assignment_steps is None else assignment_steps
    if (not isinstance(duration, Integral) or isinstance(duration, (bool, np.bool_))
            or not 1 <= duration <= len(v)):
        raise ValueError('assignment duration must fit evaluation horizon')
    if len(histories)!=v.shape[1] or not callable(predict):raise ValueError('invalid decoder history')
    for h in histories:h.decision_view(step)
    # Validate the graph even when it has no eligible pair.
    n=v.shape[1]
    if g.shape!=(n,n) or g.dtype!=bool or np.diag(g).any():raise ValueError('invalid graph')
    pairs=[None]+[(i,j) for i in range(n) for j in range(n) if i!=j and g[i,j] and g[j,i] and g[:,i].sum()==g[:,j].sum()]
    branches=[a.copy()]+[transfer_reporting(a,g,i,j,step,step+duration) for i,j in pairs[1:]]
    feasible=[report_schedule_feasible(b,**budget) for b in branches]
    if not feasible[0]:raise ValueError('baseline full schedule infeasible')
    losses=[_schedule_losses(histories,step,v,b[step:step+len(v)],g,predict) if ok else None
            for b,ok in zip(branches,feasible)]
    return pairs,feasible,losses


def guarded_transfer(working_actions, adjacency, donor, recipient, start, stop, **budget):
    """Commit one block against the actual prefix and reserved future plan.

    The caller carries the returned schedule into the next decision. Recreating
    the original baseline would discard spent credits. This is a centralized
    feasibility primitive, not a free distributed negotiation protocol.
    """
    from .local_action_utility import report_schedule_feasible
    candidate=transfer_reporting(working_actions,adjacency,donor,recipient,start,stop)
    if not report_schedule_feasible(working_actions,**budget):
        raise ValueError('working prefix/reserved plan is already infeasible')
    accepted=report_schedule_feasible(candidate,**budget)
    return (candidate if accepted else np.asarray(working_actions).copy()),accepted


def persistent_draw_losses(histories, step, values, full_actions, adjacency, predict,
                           *, assignment_steps, **budget):
    """Batch common future draws, preserving scalar feasibility and candidate order."""
    from .indoor_spatial_residual_belief import _real_array
    from .local_action_utility import batched_schedule_losses, report_schedule_feasible
    v=_real_array(values,'draw labels',4);a=np.asarray(full_actions);g=np.asarray(adjacency)
    if not all(v.shape):raise ValueError('empty forecast draw axis')
    draws,horizon,nodes,_=v.shape
    if (a.ndim!=2 or a.shape[1]!=nodes or a.dtype!=bool or g.shape!=(nodes,nodes)
            or g.dtype!=bool or np.diag(g).any() or not isinstance(step,Integral)
            or isinstance(step,(bool,np.bool_)) or not 1<=step<step+horizon<=len(a)
            or not isinstance(assignment_steps,Integral) or isinstance(assignment_steps,(bool,np.bool_))
            or not 1<=assignment_steps<=horizon):
        raise ValueError('invalid assignment horizon, actions or graph')
    pairs=[None]+[(i,j) for i in range(nodes) for j in range(nodes)
        if i!=j and g[i,j] and g[j,i] and g[:,i].sum()==g[:,j].sum()]
    branches=[a.copy()]+[transfer_reporting(a,g,i,j,step,step+assignment_steps) for i,j in pairs[1:]]
    valid=[report_schedule_feasible(b,**budget) for b in branches]
    if not valid[0]:raise ValueError('baseline full schedule infeasible')
    selected=[i for i,ok in enumerate(valid) if ok]
    losses=batched_schedule_losses(histories,step,v,
        np.array([branches[i][step:step+horizon] for i in selected]),g,predict)
    positions={i:j for j,i in enumerate(selected)}
    return pairs,valid,[[losses[d,positions[i]] if ok else None for i,ok in enumerate(valid)]
                       for d in range(draws)]


def select_predictive_transfer(histories, step, forecast_paths, full_actions, adjacency,
                               predict, *, assignment_steps, **budget):
    """Choose feasible mean sample loss, excluding the deterministic first path.

    Caller supplies model forecasts, never hidden outcomes. Full schedule includes
    actual past actions and reserved future actions; no credit reset is permitted.
    This centralized primitive does not implement or price negotiation.
    """
    paths=np.asarray(forecast_paths)
    if paths.ndim!=4 or len(paths)<2:raise ValueError('mean plus stochastic paths required')
    pairs,valid,losses=persistent_draw_losses(histories,step,paths,full_actions,adjacency,
        predict,assignment_steps=assignment_steps,**budget)
    scores=[[float(loss.mean()) if loss is not None else None for loss in draw] for draw in losses]
    means=[float(np.mean([r[i] for r in scores[1:]])) if ok else None for i,ok in enumerate(valid)]
    selected=min((i for i,ok in enumerate(valid) if ok),key=lambda i:means[i])
    plan=np.asarray(full_actions).copy()
    if selected:
        plan,accepted=guarded_transfer(plan,adjacency,*pairs[selected],step,step+assignment_steps,**budget)
        if not accepted:raise AssertionError('selected feasible action was rejected')
    np.testing.assert_array_equal(plan[:step],np.asarray(full_actions)[:step])
    return plan,dict(step=step,pairs=pairs,feasible=valid,scores=scores,
                    mean_sample_losses=means,selected=selected)
