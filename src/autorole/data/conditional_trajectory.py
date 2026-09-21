"""Causal trajectory references from a supplied predecision information set.

No data loading, fitting, bootstrap or policy decision occurs here. Callers must
construct the prior using only authorized past receipts and train-fit parameters.
"""
from numbers import Integral

import numpy as np
from .indoor_spatial_residual_belief import _real_array, _symmetric_psd
from .indoor_spatial_rank_belief import rank_belief_step


class ReceivedGaussianPrior:
    """Clocked, dense reference belief; accept only explicitly supplied receipts.

    At step zero the caller supplies a train-defined prior, NOT a complete
    observed frame. Read decision_view(t), choose actions, then supply receipts
    at t. Correction and one prediction produce the prior at t+1. This does not
    establish which network participant is authorized to possess each receipt.
    Observation indices select state coordinates; measurement variances must
    be strictly positive (the reused information update requires this).
    """
    def __init__(self, mean, covariance, transition, process_covariance, measurement_variance):
        self._mean = _real_array(mean,'mean',1).copy()
        d = len(self._mean)
        self._transition = _real_array(transition,'transition',2).copy()
        self._variance = _real_array(measurement_variance,'measurement_variance',1).copy()
        if (not d or self._transition.shape != (d,d) or self._variance.shape != (d,)
                or np.any(self._variance <= 0)):
            raise ValueError('invalid belief dimensions or measurement variance')
        root = _root(covariance,'covariance',d)
        self._covariance = root@root.T
        root = _root(process_covariance,'process_covariance',d)
        self._process = root@root.T
        self._step = 0

    def _check_step(self, step):
        if (isinstance(step,(bool,np.bool_)) or not isinstance(step,(int,np.integer))
                or step != self._step):
            raise ValueError('receipt/decision step must match current prior')

    def decision_view(self, step):
        self._check_step(step)
        return self._mean.copy(), self._covariance.copy()

    def advance_receipts(self, step, indices, values):
        self._check_step(step)
        d = len(self._mean)
        # Reuse existing checked coordinate observation update; identity/zero
        # means correction at the current cut, not another pre-correction step.
        from .indoor_spatial_rank_belief import _indices
        selected = _indices(indices,d)
        corrected = rank_belief_step(self._mean,_root(self._covariance,'covariance',d),
            np.eye(d),np.zeros((d,d)),selected,values,self._variance[selected],d)
        mean = self._transition@corrected.mean
        factor = self._transition@corrected.factor
        covariance = factor@factor.T+self._process
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError('nonfinite next prior')
        # Commit only after all input and numerical checks succeed.
        self._mean,self._covariance = mean,(covariance+covariance.T)*.5
        self._step += 1


def fit_training_dynamics(train):
    """Fit a bounded AR2 increment reference from an explicitly sliced train matrix.

    No normalization or calibration data is accepted here. R is an assumed
    small diagonal observation-noise floor, not measured sensor noise. Q is
    residual second moment and P0 empirical augmented-state covariance; their
    adequacy must be tested, not inferred from Gaussian construction.
    """
    from .indoor_spatial_shared_temporal import fit_increment_ar_models
    x = _real_array(train,'train',2)
    if len(x)<12 or not x.shape[1]:raise ValueError('insufficient training matrix')
    fits = fit_increment_ar_models(x)
    coefficients = np.asarray(fits['shared_ar2']['coefficients'])
    n = x.shape[1]; eye = np.eye(n); zero = np.zeros((n,n))
    f = np.block([[eye,coefficients[0]*eye,coefficients[1]*eye],
                  [zero,coefficients[0]*eye,coefficients[1]*eye],[zero,eye,zero]])
    delta = np.diff(x,axis=0)
    residual = delta[2:]-coefficients[0]*delta[1:-1]-coefficients[1]*delta[:-2]
    q = residual.T@residual/len(residual)
    driving = np.vstack((eye,eye,zero))
    states = np.c_[x[2:],delta[1:],delta[:-1]]
    centered = states-states.mean(0)
    p = centered.T@centered/len(states)
    variance = np.maximum(x.var(0)*1e-4,1e-8)
    return dict(mean=np.r_[x.mean(0),np.zeros(2*n)].tolist(),covariance=p.tolist(),
        transition=f.tolist(),process_covariance=(driving@q@driving.T).tolist(),
        observation=np.c_[eye,zero,zero].tolist(),measurement_variance=np.tile(variance,3).tolist(),
        observation_covariance=np.diag(variance).tolist(),coefficients=coefficients.tolist(),
        roots=fits['shared_ar2']['root_diagnostics'],train_rows=len(x),
        noise_assumption='R=max(train_level_variance*1e-4,1e-8);not_measured_or_calibrated')


def fit_level_dynamics(train):
    """Pooled AR2 of train-centered levels, with deterministic affine coordinates.

    State [x, previous_x, ones] has the same 3N dimension as the increment
    reference, but different semantics. Node means, coefficients, P0 and full Q
    use train only. Constants have exactly zero process/prior uncertainty;
    they are not observed outcomes. No root clipping or test-fit correction.
    """
    from .indoor_spatial_shared_temporal import _roots
    x=_real_array(train,'train',2)
    if len(x)<12 or not x.shape[1]:raise ValueError('insufficient training matrix')
    n=x.shape[1];mean=x.mean(0);center=x-mean
    features=np.column_stack((center[1:-1].ravel(),center[:-2].ravel()))
    coefficients=np.linalg.lstsq(features,center[2:].ravel(),rcond=None)[0]
    a,b=coefficients;eye=np.eye(n);zero=np.zeros((n,n))
    f=np.block([[a*eye,b*eye,np.diag((1-a-b)*mean)],
                [eye,zero,zero],[zero,zero,eye]])
    residual=center[2:]-a*center[1:-1]-b*center[:-2]
    q=residual.T@residual/len(residual)
    states=np.c_[x[1:],x[:-1],np.ones_like(x[1:])]
    centered=states-states.mean(0);p=centered.T@centered/len(states)
    driving=np.vstack((eye,zero,zero));variance=np.maximum(x.var(0)*1e-4,1e-8)
    return dict(mean=np.r_[mean,mean,np.ones(n)].tolist(),covariance=p.tolist(),
        transition=f.tolist(),process_covariance=(driving@q@driving.T).tolist(),
        observation=np.c_[eye,zero,zero].tolist(),measurement_variance=np.tile(variance,3).tolist(),
        observation_covariance=np.diag(variance).tolist(),coefficients=coefficients.tolist(),
        roots=_roots(coefficients),train_rows=len(x),
        noise_assumption='R=max(train_level_variance*1e-4,1e-8);not_measured_or_calibrated')


def residual_block_indices(count, width, draws, seed):
    """Non-wrapping train blocks and a paired whole-row order-destruction control."""
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer))
           or v<1 for v in (count,width,draws)) or width>count:
        raise ValueError('positive integer sizes and width <= training count required')
    rng=np.random.default_rng(seed)
    starts=rng.integers(0,count-width+1,size=draws)
    ordered=starts[:,None]+np.arange(width)
    shuffled=np.stack([row[rng.permutation(width)] for row in ordered])
    return ordered,shuffled


def residual_block_paths(mean, covariance, transition, observation, initial_normals,
                         residuals, indices, driving):
    """Propagate explicit train-residual row selections from a supplied prior.

    Caller owns train cut, contiguous-block selection and paired shuffle controls.
    A row contains the whole node vector: no independent node resampling occurs.
    This is causal scenario generation, not an exact posterior under colored noise:
    the supplied initial prior and future residual block need not be conditionally
    independent in the real process. No bootstrap confidence theorem is implied.
    """
    mu=_real_array(mean,'mean',1);d=len(mu)
    f=_real_array(transition,'transition',2);h=_real_array(observation,'observation',2)
    z=_real_array(initial_normals,'initial_normals',2)
    e=_real_array(residuals,'residuals',2);b=_real_array(driving,'driving',2)
    ix=np.asarray(indices)
    if (not d or f.shape!=(d,d) or h.shape[1:]!=(d,) or not len(h)
            or z.shape[1:]!=(d,) or not len(z) or b.shape!=(d,e.shape[1])
            or ix.ndim!=2 or ix.shape[0]!=len(z) or not ix.shape[1]
            or ix.dtype.kind not in 'iu' or not len(e) or not e.shape[1]
            or np.any(ix<0) or np.any(ix>=len(e))):
        raise ValueError('incompatible block path dimensions or row indices')
    state=mu+z@_root(covariance,'covariance',d).T
    paths=[state@h.T]
    for t in range(ix.shape[1]):
        state=state@f.T+e[ix[:,t]]@b.T
        paths.append(state@h.T)
    result=np.stack(paths,axis=1)
    if not np.isfinite(result).all():raise ValueError('nonfinite block trajectory')
    return result


def masked_analog_paths(train, query_past, query_mask, *, horizon, count):
    """Return fixed-budget train-only futures nearest to a masked causal history.

    ``query_past`` contains only times before the decision. ``query_mask`` marks
    node reports that were actually available; values behind false mask entries
    are ignored, including nonfinite placeholders. Candidate history and future
    windows both remain entirely inside ``train``. The returned kernel weights use
    the farthest selected neighbor as a fixed local bandwidth; selecting an action
    from the paths is deliberately left to the caller.
    """
    x = _real_array(train, 'analog training values', 3)
    if np.iscomplexobj(query_past):
        raise ValueError('query history must be real')
    try:
        q = np.asarray(query_past, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError('query history must be numeric') from error
    mask = np.asarray(query_mask)
    if (q.ndim != 3 or q.shape[1:] != x.shape[1:]
            or not len(q) or mask.shape != q.shape[:2] or mask.dtype != bool):
        raise ValueError('query history and boolean report mask must match training nodes')
    if not np.isfinite(q[mask]).all() or not mask.any():
        raise ValueError('reported query values must be finite and nonempty')
    if any(not isinstance(v, Integral) or isinstance(v, (bool, np.bool_)) or v < 1
           for v in (horizon, count)):
        raise ValueError('horizon and analog count must be positive integers')
    horizon, count = int(horizon), int(count)
    anchors = np.arange(len(q), len(x) - horizon + 1, dtype=np.int64)
    if len(anchors) < count:
        raise ValueError('training cut has too few complete analog futures')

    mean = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    observed = np.broadcast_to(mask[..., None], q.shape)
    safe_query = np.where(observed, q, mean)
    distances = np.empty(len(anchors), dtype=np.float64)
    for row, anchor in enumerate(anchors):
        delta = (x[anchor-len(q):anchor] - safe_query) / scale
        distances[row] = float(np.mean(np.square(delta[observed])))
    order = np.lexsort((anchors, distances))[:count]
    chosen = anchors[order]
    chosen_distance = np.sqrt(distances[order])
    bandwidth = float(chosen_distance[-1])
    if bandwidth <= np.finfo(np.float64).eps:
        weights = np.full(count, 1.0 / count)
    else:
        weights = np.exp(-0.5 * np.square(chosen_distance / bandwidth))
        weights /= weights.sum()
    paths = np.stack([x[a:a+horizon] for a in chosen])
    ordered_anchors = np.sort(chosen)
    interval_width = len(q) + horizon
    nonoverlap = 0
    last_stop = -1
    for anchor in ordered_anchors:
        start = int(anchor) - len(q)
        if start >= last_stop:
            nonoverlap += 1
            last_stop = int(anchor) + horizon
    return paths, dict(
        anchors=chosen,
        distances=chosen_distance,
        weights=weights,
        bandwidth=bandwidth,
        effective_sample_size=float(1.0 / np.square(weights).sum()),
        minimum_anchor_gap=(int(np.diff(ordered_anchors).min())
                            if len(ordered_anchors) > 1 else None),
        nonoverlapping_interval_count=nonoverlap,
        history_future_interval_width=interval_width,
        observed_node_steps=int(mask.sum()),
        observed_cells=int(mask.sum() * x.shape[2]),
    )


def _root(value, name, dimension):
    covariance, _ = _symmetric_psd(value, name)
    if covariance.shape != (dimension, dimension):
        raise ValueError(f'{name} dimension mismatch')
    values, vectors = np.linalg.eigh(covariance)
    return vectors * np.sqrt(np.maximum(values, 0.))


def sample_prior_trajectories(mean, covariance, transition, process_covariance,
                              observation, initial_normals, process_normals, *,
                              observation_covariance=None, observation_normals=None):
    """Return [draw, horizon, observation] paths with shared explicit noise.

    ``mean,covariance`` already describe the CURRENT predecision state. Path
    index zero observes this prior directly, without another transition. Later
    states follow s[t+1]=F@s[t]+epsilon[t]. Pass independent standard normals
    of shapes [draw,state] and [draw,horizon-1,state]; reuse the resulting paths
    across action candidates (common random numbers). Statistical correctness
    of the caller's normal generator and native model calibration is separate.
    Optional observation noise is independent of state/process noise and must
    have an explicit [draw,horizon,observation] tape; omit both noise arguments
    for latent noiseless field output. Reuse each full field across candidates.
    """
    mu = _real_array(mean, 'mean', 1)
    f = _real_array(transition, 'transition', 2)
    h = _real_array(observation, 'observation', 2)
    z = _real_array(initial_normals, 'initial_normals', 2)
    noise = _real_array(process_normals, 'process_normals', 3)
    d = len(mu)
    if (not d or f.shape != (d,d) or h.shape[1:] != (d,) or not len(h)
            or z.shape[1:] != (d,) or not len(z)
            or noise.shape[0] != len(z) or noise.shape[2] != d):
        raise ValueError('incompatible state, observation or noise dimensions')
    p_root = _root(covariance, 'covariance', d)
    q_root = _root(process_covariance, 'process_covariance', d)
    state = mu + z @ p_root.T
    paths = [state @ h.T]
    for t in range(noise.shape[1]):
        state = state @ f.T + noise[:,t] @ q_root.T
        paths.append(state @ h.T)
    result = np.stack(paths, axis=1)
    if (observation_covariance is None) != (observation_normals is None):
        raise ValueError('observation covariance and noise tape must be supplied together')
    if observation_covariance is not None:
        measurement = _real_array(observation_normals,'observation_normals',3)
        if measurement.shape != result.shape:raise ValueError('observation noise shape mismatch')
        result = result + measurement@_root(observation_covariance,'observation_covariance',len(h)).T
    if not np.isfinite(result).all():raise ValueError('nonfinite sampled trajectory')
    return result
