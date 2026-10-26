"""Post-Adam L-BFGS-B polish for compact activity classifiers.

This utility optimizes the same nonconvex ReLU objective from saved Adam weights.
It reports optimizer status and does not claim a global optimum.
"""
from __future__ import annotations

import numpy as np

from autorole.models.compact_activity import loss_gradient


def _training_arrays(model, X, y):
    if not isinstance(model, dict) or not {"params", "mean", "std", "class_weights"} <= model.keys():
        raise ValueError("model must contain params, mean, std, and class_weights")
    x = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    weights = np.asarray(model["class_weights"], dtype=np.float64)
    if (x.ndim != 2 or not len(x) or x.shape[1:] != mean.shape or std.shape != mean.shape
            or not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std < 1e-6)
            or y.shape != (len(x),) or y.dtype.kind not in "iu" or np.any((y < 0) | (y > 2))
            or weights.shape != (3,) or np.any(weights <= 0) or not np.isfinite(weights).all()):
        raise ValueError("invalid frozen model or training arrays")
    return np.clip((x - mean) / std, -6.0, 6.0) / 6.0, y.astype(np.int64, copy=False), weights


def _shape_params(model, dimension):
    params = tuple(np.asarray(p, dtype=np.float64) for p in model["params"])
    valid = (len(params) == 2 and params[0].shape == (dimension, 3) and params[1].shape == (3,)) or (
        len(params) == 4 and params[0].shape[0] == dimension and params[1].shape == (params[0].shape[1],)
        and params[2].shape == (params[0].shape[1], 3) and params[3].shape == (3,))
    if not valid or any(not np.isfinite(p).all() for p in params):
        raise ValueError("model parameter shapes are invalid")
    shapes = tuple(p.shape for p in params)
    offsets = np.cumsum((0,) + tuple(p.size for p in params))

    def unpack(flat):
        flat = np.asarray(flat, dtype=np.float64)
        if flat.shape != (offsets[-1],):
            raise ValueError("invalid flattened parameter vector")
        return tuple(flat[offsets[i]:offsets[i + 1]].reshape(shape) for i, shape in enumerate(shapes))

    return params, np.concatenate([p.ravel() for p in params]), unpack


def polish_model(model, X, y, *, maxiter=200, maxfun=1000, maxcor=10, maxls=20, gtol=1e-7, ftol=1e-12):
    """Polish saved weights with L-BFGS-B while retaining any nonconvergence result."""
    from scipy.optimize import minimize

    prepared, y, class_weights = _training_arrays(model, X, y)
    params, initial, unpack = _shape_params(model, prepared.shape[1])
    if (not all(isinstance(v, int) and v > 0 for v in (maxiter, maxfun, maxcor, maxls))
            or gtol <= 0 or ftol <= 0):
        raise ValueError("invalid L-BFGS-B options")
    trace = []

    def objective(flat):
        loss, gradients = loss_gradient(unpack(flat), prepared, y, class_weights, 1e-4)
        gradient = np.concatenate([g.ravel() for g in gradients])
        trace.append({"loss": loss, "gradient_norm": float(np.linalg.norm(gradient))})
        return loss, gradient

    result = minimize(
        objective, initial, jac=True, method="L-BFGS-B",
        options={"maxiter": maxiter, "maxfun": maxfun, "maxcor": maxcor, "maxls": maxls,
                 "gtol": gtol, "ftol": ftol},
    )
    final_loss, final_gradient = objective(result.x)
    output = dict(model)
    output["params"] = tuple(p.copy() for p in unpack(result.x))
    output["all_params"] = output["params"]
    output["polish"] = {
        "start_objective": trace[0]["loss"], "final_objective": final_loss,
        "gradient_norm": float(np.linalg.norm(final_gradient)), "success": bool(result.success),
        "failed": not bool(result.success), "status": int(result.status), "message": str(result.message),
        "nit": int(result.nit), "nfev": int(result.nfev), "njev": int(result.njev),
        "trace": trace, "total_calls_including_final": len(trace),
        "nonconvex_note": "ReLU is nonsmooth; this status does not establish a global optimum.",
    }
    return output


__all__ = ["polish_model"]
