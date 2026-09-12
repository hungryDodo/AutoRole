"""Conditional linear-Gaussian paths from a supplied predecision prior.

No data loading, fitting, bootstrap or policy decision occurs here. Callers must
construct the prior using only authorized past receipts and train-fit parameters.
"""
import numpy as np
from .indoor_spatial_residual_belief import _real_array, _symmetric_psd


def _root(value, name, dimension):
    covariance, _ = _symmetric_psd(value, name)
    if covariance.shape != (dimension, dimension):
        raise ValueError(f'{name} dimension mismatch')
    values, vectors = np.linalg.eigh(covariance)
    return vectors * np.sqrt(np.maximum(values, 0.))


def sample_prior_trajectories(mean, covariance, transition, process_covariance,
                              observation, initial_normals, process_normals):
    """Return [draw, horizon, observation] paths with shared explicit noise.

    ``mean,covariance`` already describe the CURRENT predecision state. Path
    index zero observes this prior directly, without another transition. Later
    states follow s[t+1]=F@s[t]+epsilon[t]. Pass independent standard normals
    of shapes [draw,state] and [draw,horizon-1,state]; reuse the resulting paths
    across action candidates (common random numbers). Statistical correctness
    of the caller's normal generator and native model calibration is separate.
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
    if not np.isfinite(result).all():raise ValueError('nonfinite sampled trajectory')
    return result
