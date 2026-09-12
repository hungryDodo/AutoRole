"""Finite-action SPO+ and matched-box least squares, training windows only."""
import numpy as np


def losses(predicted_gain, actual_gain):
    p,y=map(lambda x:np.asarray(x,float),(predicted_gain,actual_gain))
    if p.ndim!=1 or not len(p) or p.shape!=y.shape or not np.isfinite([p,y]).all():
        raise ValueError('finite equally sized action vectors required')
    best=int(y.argmax()); chosen=int(p.argmax())
    # Cost c=-gain. SPO+ = max_j(2p_j-y_j)-2p_best+y_best.
    return dict(regret=float(y[best]-y[chosen]),
                spo_plus=float(np.max(2*p-y)-2*p[best]+y[best]))


def fit_finite_action(windows, *, objective, bound=1.):
    from scipy.optimize import linprog, lsq_linear
    if not windows or not np.isfinite(bound) or bound<=0:
        raise ValueError('nonempty training windows and positive bound required')
    data=[];width=None
    for x,y in windows:
        x,y=np.asarray(x,float),np.asarray(y,float)
        if (x.ndim!=2 or not len(x) or y.shape!=(len(x),) or
                not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError('invalid training window')
        width=x.shape[1] if width is None else width
        if not width or x.shape[1]!=width:raise ValueError('feature widths differ')
        data.append((x,y))
    if objective=='mse':
        # Equal weight per window, not per available action. Retain included.
        x=np.concatenate([x/np.sqrt(len(x)) for x,y in data])
        y=np.concatenate([y/np.sqrt(len(y)) for x,y in data])
        solved=lsq_linear(x,y,bounds=(-bound,bound),tol=1e-10,max_iter=1000)
        w=solved.x
    elif objective=='spo_plus':
        rows=[];rhs=[];n=len(data)
        for t,(x,y) in enumerate(data):
            best=int(y.argmax())
            for j in range(len(x)):
                row=np.zeros(width+n);row[:width]=2*(x[j]-x[best]);row[width+t]=-1
                rows.append(row);rhs.append(y[j]-y[best])
        solved=linprog(np.r_[np.zeros(width),np.ones(n)/n],A_ub=rows,b_ub=rhs,
                       bounds=[(-bound,bound)]*width+[(0,None)]*n,method='highs',
                       options={'time_limit':10.})
        if not solved.success:raise RuntimeError(f'SPO solver failed: {solved.message}')
        w=solved.x[:width]
        recomputed=np.mean([losses(x@w,y)['spo_plus'] for x,y in data])
        if not np.isclose(recomputed,solved.fun,atol=1e-8,rtol=1e-8):
            raise ValueError('SPO epigraph mismatch')
    else:raise ValueError('unknown training objective')
    if not solved.success or not np.isfinite(w).all() or (np.abs(w)>bound+1e-8).any():
        raise RuntimeError('invalid solver solution')
    stats=[losses(x@w,y) for x,y in data]
    return w,dict(status=int(solved.status),message=str(solved.message),
        train_regret=float(np.mean([r['regret'] for r in stats])),
        train_spo_plus=float(np.mean([r['spo_plus'] for r in stats])),
        train_mse=float(np.mean([np.mean((x@w-y)**2) for x,y in data])))
