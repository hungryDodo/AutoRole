"""Bounded low-rank plus diagonal compression for finite PSD process noise.

Eigenvectors at a rank-cutoff eigenvalue tie are non-unique, so the selected
factor is not guaranteed to be permutation equivariant in that case.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CompactQ:
    """A ``Q ~= L L.T + diag(D)`` representation of a finite covariance."""

    L: np.ndarray
    D: np.ndarray

    @property
    def reconstruction(self) -> np.ndarray:
        """Return the dense covariance represented by this compact form."""
        reconstruction = self.L @ self.L.T + np.diag(self.D)
        if not np.isfinite(reconstruction).all():
            raise ValueError("compact Q reconstruction is not finite")
        return reconstruction

    @property
    def storage_count(self) -> int:
        """Number of scalar values in ``L`` and the residual diagonal."""
        return int(self.L.size + self.D.size)


def compact_q(Q: np.ndarray, rank: int) -> CompactQ:
    """Compress a finite symmetric PSD square ``Q`` to rank ``rank`` plus diagonal.

    The retained component is the leading eigenspace.  ``D`` is computed from
    the original diagonal, preserving every marginal variance (up to floating
    point addition in reconstruction).  Input defects are rejected rather
    than corrected; only roundoff-scale asymmetry and negative eigenvalues are
    tolerated.
    """
    raw = np.asarray(Q)
    if np.iscomplexobj(raw):
        raise ValueError("Q must be real")
    try:
        matrix = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Q must be a finite numeric square matrix") from exc
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Q must be square")
    if not np.isfinite(matrix).all():
        raise ValueError("Q must contain only finite values")
    if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)):
        raise ValueError("rank must be an integer")

    nodes = matrix.shape[0]
    if nodes == 0:
        raise ValueError("Q must not be empty")
    rank = int(rank)
    if not 0 <= rank <= nodes:
        raise ValueError("rank must satisfy 0 <= rank <= Q.shape[0]")

    # This is a roundoff allowance, not a regularization floor.  The factor of
    # nodes bounds the infinity-norm scale used by dense eigensolvers.
    scale = float(np.max(np.abs(matrix)))
    # Zero has an exact PSD/symmetry contract.  For nonzero matrices, this is
    # a relative roundoff allowance, never an absolute covariance floor.
    tolerance = 128.0 * nodes * np.finfo(float).eps * scale
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=tolerance):
        raise ValueError("Q must be symmetric to floating-point precision")

    symmetric = matrix / 2.0 + matrix.T / 2.0
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Q eigendecomposition failed") from exc
    if eigenvalues.size and float(eigenvalues[0]) < -tolerance:
        raise ValueError("Q must be positive semidefinite")
    eigenvalues = np.maximum(eigenvalues, 0.0)

    if rank == 0:
        factor = np.empty((nodes, 0), dtype=float)
    else:
        selected_values = eigenvalues[-rank:][::-1]
        selected_vectors = eigenvectors[:, -rank:][:, ::-1]
        factor = selected_vectors * np.sqrt(selected_values)
    if not np.isfinite(factor).all():
        raise ValueError("compact Q factor is not finite")
    residual_diagonal = np.diag(matrix).copy() - np.sum(factor * factor, axis=1)
    if np.any(residual_diagonal < -tolerance):
        raise ValueError("compact Q residual diagonal is not positive semidefinite")
    # This clips only roundoff-negative residuals.  It can perturb a marginal
    # by at most ``tolerance`` and keeps the represented covariance PSD.
    residual_diagonal = np.maximum(residual_diagonal, 0.0)
    if not np.isfinite(residual_diagonal).all():
        raise ValueError("compact Q residual diagonal is not finite")
    compact = CompactQ(L=factor, D=residual_diagonal)
    _ = compact.reconstruction
    return compact
