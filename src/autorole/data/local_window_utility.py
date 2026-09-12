"""Local window-start timing regression from training-only cumulative labels.

An offline fixed-context predictability diagnostic, not closed-loop policy value.
Training-only team labels may use privileged outcomes; inputs may not.
"""
import numpy as np

from .local_risk import fit_signed_utility


def recover_window_receipts(values, actions, graph, requests, *, bootstrap_receipts=False):
    """Replay paid baseline observations only; recover predecision token pairs.

    Requests identify saved windows, not model inputs. Original summary features,
    when supplied, must match exactly before their richer representation is used.
    No decoder, labels or fitting is invoked; returned rows follow request order.
    Default bootstrap senses without receiving, matching the control runner.
    ``bootstrap_receipts=True`` reproduces the historical offline label collector,
    including source-slot insertion order; it is not a deployment permission.
    """
    from numbers import Integral
    from .local_receipt_history import LocalReceiptHistory
    from .local_risk import risk_features
    values, actions, graph = map(np.asarray, (values, actions, graph))
    if values.ndim != 3 or not values.size or values.dtype.kind not in 'fiu' or not np.isfinite(values).all():
        raise ValueError('finite time-node-channel replay required')
    steps,nodes,channels=values.shape
    if (actions.shape!=(steps,nodes) or actions.dtype!=bool or graph.shape!=(nodes,nodes)
            or graph.dtype!=bool or np.diag(graph).any() or not actions[0].all()):
        raise ValueError('invalid baseline actions, graph or bootstrap')
    if not isinstance(bootstrap_receipts,bool): raise ValueError('explicit bootstrap mode required')
    keys=[]; bystep={}
    for row in requests:
        t,actor=row['step'],row['actor']
        if (any(isinstance(x,(bool,np.bool_)) or not isinstance(x,Integral) for x in (t,actor))
                or not 1<=t<steps or not 0<=actor<nodes):
            raise ValueError('invalid window coordinates')
        key=(int(t),int(actor))
        if key in keys: raise ValueError('duplicate window request')
        keys.append(key);bystep.setdefault(int(t),[]).append(row)
    histories=[LocalReceiptHistory(channels,nodes-1) for _ in range(nodes)]
    recovered={}
    for t in range(max(bystep,default=0)+1):
        for row in bystep.get(t,[]):
            actor=int(row['actor']);view=histories[actor].decision_view(t)
            features=risk_features(view)
            if 'features' in row and not np.array_equal(features,np.asarray(row['features'])):
                raise ValueError(f'saved summary mismatch at {(t,actor)}')
            recovered[(t,actor)]=dict(step=t,actor=actor,features=features.tolist(),
                peer_tokens=view.peer_tokens.tolist(),peer_count=view.peer_count,
                own_value=view.own_value.tolist(),own_age=view.own_age,own_known=view.own_known)
        for receiver,history in enumerate(histories):
            senders=np.flatnonzero(graph[receiver]&actions[t]) if t or bootstrap_receipts else []
            history.advance(t,values[t,receiver] if actions[t,receiver] else None,
                            [(int(s),values[t,s]) for s in senders])
    return [recovered[k] for k in keys]


def temporal_partition(rows, *, cut, horizon):
    """Prevent any fit label horizon from reaching calibration time.

    Calibration may retain causal training-period history. Node/roster copies at
    the same time stay in the same partition. Boundary-straddling labels are
    excluded, never assigned by random per-window splitting.
    """
    if not isinstance(cut, int) or not isinstance(horizon, int) or cut < 1 or horizon < 1:
        raise ValueError('positive integer temporal boundary required')
    fit, cal, excluded = [], [], []
    for row in rows:
        step = row['step']
        if not isinstance(step, int) or isinstance(step, bool) or step < 1:
            raise ValueError('invalid window step')
        if step + horizon <= cut: fit.append(row)
        elif step >= cut: cal.append(row)
        else: excluded.append(row)
    return fit, cal, excluded


def _features(row):
    x = np.asarray(row['features'], dtype=float)
    width = row['width']
    if x.shape != (11,) or not np.isfinite(x).all() or width not in (1, 2, 3):
        raise ValueError('eleven local features and legal window width required')
    # Width is a known reservation constraint, not node ID or future information.
    return np.r_[x, width / 3.]


def _losses(row):
    c = np.asarray(row['cumulative_mse'], dtype=float)
    if c.shape != (row['width'],) or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError('finite per-offset cumulative losses required')
    return c


def age_pair_features(row, *, paired=True):
    """Fixed age-payload moments; not a fitted dynamics or Gaussian model.

    The marginal-product control has identical size, payload/age marginals and
    cost order, but removes the pairing in each moment. Half-lives are fixed
    feature scales in replay steps, not native process parameters.
    """
    x=_features(row)
    tokens=np.asarray(row['peer_tokens'],dtype=float)
    if tokens.size==0: tokens=np.empty((0,3))
    if tokens.ndim!=2 or tokens.shape[1]!=3 or not np.isfinite(tokens).all() or (tokens[:,-1]<0).any():
        raise ValueError('finite two-channel receipt-age tokens required')
    # Canonical ordering makes origin-order changes numerically reproducible.
    if len(tokens): tokens=tokens[np.lexsort((tokens[:,2],tokens[:,1],tokens[:,0]))]
    moments=[]
    for half_life in (1.,4.,16.):
        weight=np.exp2(-tokens[:,-1]/half_life)
        moment=(tokens[:,:2]*weight[:,None]).mean(0) if paired and len(tokens) else (
            tokens[:,:2].mean(0)*weight.mean() if len(tokens) else np.zeros(2))
        moments.extend(moment)
    return np.r_[x,moments]


def fit_window_policy(rows, *, alpha, feature_fn=_features):
    """Fit two shared signed advantage regressors and a width-matched constant.

    Call only with temporally isolated training rows. Pool all nodes/rosters;
    average decoder labels upstream so duplicated feature rows are not weighted
    as independent samples. No calibration outcomes accepted by this API.
    """
    models = {}
    for offset in (1, 2):
        eligible = [r for r in rows if r['width'] > offset]
        x = np.array([feature_fn(r) for r in eligible])
        y = np.array([_losses(r)[0] - _losses(r)[offset] for r in eligible])
        models[offset] = fit_signed_utility(x, y, alpha=alpha)
    constants = {1: 0}
    for width in (2, 3):
        eligible = [r for r in rows if r['width'] == width]
        if not eligible: raise ValueError('missing width-matched training baseline')
        constants[width] = int(np.mean([_losses(r) for r in eligible], axis=0).argmin())
    return models, constants


def choose_offset(row, models, *, feature_fn=_features):
    """Decision reads only local features and reservation width, never labels."""
    x = feature_fn(row)
    scores = [0.] + [float(models[i].predict(x)) for i in range(1, row['width'])]
    if not np.isfinite(scores).all(): raise ValueError('nonfinite timing score')
    return int(np.argmax(scores))


def evaluate_window_policy(rows, models, constants, *, feature_fn=_features):
    """Report each fixed-context decision; no summed joint schedule claim."""
    decisions = []
    for row in rows:
        selected = choose_offset(row, models,feature_fn=feature_fn)
        loss = _losses(row)
        decisions.append(dict(step=row['step'], actor=row['actor'], width=row['width'],
            selected_offset=selected, constant_offset=constants[row['width']],
            early=float(loss[0]), late=float(loss[-1]),
            constant=float(loss[constants[row['width']]]), learned=float(loss[selected]),
            oracle=float(loss.min())))
    if not decisions: raise ValueError('empty calibration set')
    means = {k: float(np.mean([r[k] for r in decisions]))
             for k in ('early', 'late', 'constant', 'learned', 'oracle')}
    return dict(decisions=decisions, means=means,
        beats_static_controls=means['learned'] < min(means[k] for k in ('early','late','constant')))
