"""Dense diagnostic covariance projection with partitioned residual blocks.

This is a finite reference implementation, not a low-memory filter: both
prediction and correction intentionally materialize dense state covariance.
"""

from __future__ import annotations

import numpy as np


def _real_array(value: object, name: str, ndim: int) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{name} must be a real numeric array")
    try:
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
    if array.ndim != ndim or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite {ndim}-dimensional array")
    return array


def _tolerance(matrix: np.ndarray) -> float:
    return 128.0 * matrix.shape[0] * np.finfo(float).eps * float(np.max(np.abs(matrix)))


def _symmetric(value: object, name: str) -> tuple[np.ndarray, float]:
    matrix = _real_array(value, name, 2)
    if matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError(f"{name} must be a nonempty square matrix")
    tolerance = _tolerance(matrix)
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=tolerance):
        raise ValueError(f"{name} must be symmetric to floating-point precision")
    matrix = matrix * 0.5 + matrix.T * 0.5
    return matrix, tolerance


def _symmetric_psd(value: object, name: str) -> tuple[np.ndarray, float]:
    matrix, tolerance = _symmetric(value, name)
    try:
        values = np.linalg.eigvalsh(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{name} eigendecomposition failed") from exc
    if not np.isfinite(values).all() or float(values[0]) < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite")
    return matrix, tolerance


def _rank(value: object, dimension: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("rank must be an integer")
    value = int(value)
    if not 0 <= value <= dimension:
        raise ValueError("rank must satisfy 0 <= rank <= d")
    return value


def _groups(value: object, dimension: int) -> tuple[np.ndarray, ...]:
    try:
        raw_groups = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("groups must be a complete partition") from exc
    if not raw_groups:
        raise ValueError("groups must be a complete partition")
    groups: list[np.ndarray] = []
    claimed = np.zeros(dimension, dtype=bool)
    for group in raw_groups:
        raw = np.asarray(group)
        if raw.ndim != 1 or raw.size == 0 or raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("each group must be a nonempty one-dimensional integer array")
        indices = np.asarray(raw, dtype=np.intp)
        if np.any(indices < 0) or np.any(indices >= dimension):
            raise ValueError("group contains an out-of-range state")
        # The common singleton case needs no within-group duplicate scan.
        if (indices.size > 1 and np.unique(indices).size != indices.size) or np.any(claimed[indices]):
            raise ValueError("groups must not contain duplicates")
        claimed[indices] = True
        groups.append(indices)
    if not np.all(claimed):
        raise ValueError("groups must be a complete disjoint partition")
    return tuple(groups)


def project_residual_covariance(P: object, rank: object, groups: object) -> tuple[np.ndarray, dict]:
    """Return ``L L.T + blockdiag(E[group, group])`` and its diagnostics.

    ``E = P - L L.T`` for the leading rank eigenspace.  Since principal
    submatrices of PSD ``E`` are PSD, the returned projection is PSD while
    retaining every requested within-group covariance block (up to roundoff).
    A tied eigenvalue across the rank cutoff makes the retained subspace
    non-unique; universal permutation equivariance is not claimed there.
    """
    covariance, tolerance = _symmetric(P, "P")
    dimension = covariance.shape[0]
    retained_rank = _rank(rank, dimension)
    partition = _groups(groups, dimension)
    try:
        values, vectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("P eigendecomposition failed") from exc
    if not np.isfinite(values).all() or float(values[0]) < -tolerance:
        raise ValueError("P must be positive semidefinite")
    values = np.maximum(values, 0.0)
    if retained_rank:
        selected = values[-retained_rank:][::-1]
        L = vectors[:, -retained_rank:][:, ::-1] * np.sqrt(selected)
    else:
        L = np.empty((dimension, 0), dtype=float)
    low_rank = L @ L.T
    omitted = dimension - retained_rank
    residual_root = vectors[:, :omitted] * np.sqrt(values[:omitted])
    # Construct from nonnegative omitted eigenvalues, rather than repairing
    # each principal block.  Its masked blocks remain PSD by construction.
    residual = residual_root @ residual_root.T
    E = covariance - low_rank
    if all(group.size == 1 for group in partition):
        projected = low_rank + np.diag(np.sum(residual_root * residual_root, axis=1))
    else:
        labels = np.empty(dimension, dtype=np.intp)
        for label, group in enumerate(partition):
            labels[group] = label
        projected = low_rank + residual * (labels[:, None] == labels[None, :])
    projected = projected * 0.5 + projected.T * 0.5
    if not np.isfinite(projected).all():
        raise ValueError("projection is not finite")
    return projected, {"L": L, "E": E, "groups": partition, "tolerance": tolerance,
                       "residual_trace": float(np.sum(values[:omitted]))}


def _indices(value: object, dimension: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1 or (raw.size and (raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer))):
        raise ValueError("indices must be a one-dimensional integer array")
    indices = np.asarray(raw, dtype=np.intp)
    if np.any(indices < 0) or np.any(indices >= dimension) or np.unique(indices).size != indices.size:
        raise ValueError("indices must be unique in-range states")
    return indices


def _variance(value: object, count: int) -> np.ndarray:
    raw = _real_array(value, "R", 0) if np.asarray(value).ndim == 0 else _real_array(value, "R", 1)
    if raw.ndim == 0 and raw <= 0:
        raise ValueError("R must be strictly positive")
    result = np.full(count, float(raw)) if raw.ndim == 0 else raw
    if result.shape != (count,) or np.any(result <= 0.0):
        raise ValueError("R must be strictly positive and match observations")
    return result


def residual_belief_step(mean: object, covariance: object, F: object, Qroot: object,
                         indices: object, observations: object, R: object,
                         rank: object, groups: object) -> dict:
    """Predict, project, then exactly Joseph-correct selected observations.

    The returned covariance is dense and is intended for diagnostic/reference
    use, rather than as a claim of bounded persistent-memory inference.
    """
    state_mean = _real_array(mean, "mean", 1)
    dimension = state_mean.size
    prior, _ = _symmetric_psd(covariance, "covariance")
    dynamics = _real_array(F, "F", 2)
    root = _real_array(Qroot, "Qroot", 2)
    if dimension == 0 or prior.shape != (dimension, dimension) or dynamics.shape != (dimension, dimension) or root.shape[0] != dimension:
        raise ValueError("mean, covariance, F, and Qroot have incompatible shapes")
    observed = _indices(indices, dimension)
    values = _real_array(observations, "observations", 1)
    if values.shape != observed.shape:
        raise ValueError("observations must match indices")
    noise = _variance(R, observed.size)
    try:
        with np.errstate(over="raise", invalid="raise"):
            predicted_mean = dynamics @ state_mean
            dense_prediction = dynamics @ prior @ dynamics.T + root @ root.T
    except FloatingPointError as exc:
        raise ValueError("prediction produced non-finite values") from exc
    if not np.isfinite(predicted_mean).all() or not np.isfinite(dense_prediction).all():
        raise ValueError("prediction produced non-finite values")
    projection, diagnostics = project_residual_covariance(dense_prediction, rank, groups)
    step_diagnostics = {
        "rank": int(diagnostics["L"].shape[1]),
        "residual_block_count": len(diagnostics["groups"]),
        "residual_trace": float(diagnostics["residual_trace"]),
        "tolerance": float(diagnostics["tolerance"]),
    }
    if not observed.size:
        return {"mean": predicted_mean, "covariance": projection, "prediction_projection": projection,
                "diagnostics": step_diagnostics}
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            innovation = projection[np.ix_(observed, observed)] + np.diag(noise)
            gain = np.linalg.solve(innovation, projection[:, observed].T).T
            corrected_mean = predicted_mean + gain @ (values - predicted_mean[observed])
            residual = np.eye(dimension) - gain @ np.eye(dimension)[observed]
            corrected = residual @ projection @ residual.T + (gain * noise) @ gain.T
    except (np.linalg.LinAlgError, FloatingPointError) as exc:
        raise ValueError("measurement update failed") from exc
    if not np.isfinite(corrected_mean).all() or not np.isfinite(corrected).all():
        raise ValueError("measurement update produced non-finite values")
    return {"mean": corrected_mean, "covariance": corrected * 0.5 + corrected.T * 0.5,
            "prediction_projection": projection, "diagnostics": step_diagnostics}
