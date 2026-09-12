"""Tests for source-free finite-Q compression only."""

import numpy as np
import pytest

from autorole.data.indoor_spatial_compact_q import compact_q


def _full_rank_psd() -> np.ndarray:
    basis = np.asarray(
        [[1.0, 2.0, -1.0, 0.5], [0.0, 1.0, 3.0, -2.0],
         [2.0, -1.0, 0.5, 1.0], [1.0, 0.0, 2.0, 1.0]]
    )
    return basis @ basis.T + np.diag([0.3, 0.6, 0.9, 1.2])


@pytest.mark.parametrize("rank", (0, 1, 2, 4))
def test_compact_q_is_psd_and_preserves_marginals(rank: int) -> None:
    Q = _full_rank_psd()
    compact = compact_q(Q, rank)

    assert compact.L.shape == (4, rank)
    assert compact.D.shape == (4,)
    assert np.linalg.eigvalsh(compact.reconstruction).min() >= -1e-12
    np.testing.assert_allclose(np.diag(compact.reconstruction), np.diag(Q), atol=1e-12)
    assert np.all(compact.D >= -1e-12)


def test_rank_zero_is_diagonal_and_full_rank_is_exact() -> None:
    Q = _full_rank_psd()
    diagonal = compact_q(Q, 0)
    full = compact_q(Q, len(Q))

    np.testing.assert_array_equal(diagonal.D, np.diag(Q))
    np.testing.assert_array_equal(diagonal.reconstruction, np.diag(np.diag(Q)))
    np.testing.assert_allclose(full.reconstruction, Q, rtol=1e-12, atol=1e-12)


def test_non_degenerate_spectrum_is_permutation_equivariant() -> None:
    Q = _full_rank_psd()
    permutation = np.asarray([2, 0, 3, 1])
    inverse = np.argsort(permutation)
    compact = compact_q(Q, 2)
    permuted = compact_q(Q[np.ix_(permutation, permutation)], 2)

    np.testing.assert_allclose(
        permuted.reconstruction[np.ix_(inverse, inverse)], compact.reconstruction,
        rtol=1e-12, atol=1e-12,
    )


def test_storage_count_is_factor_plus_diagonal() -> None:
    compact = compact_q(_full_rank_psd(), 2)
    assert compact.storage_count == 4 * 2 + 4


@pytest.mark.parametrize("scale", (1e-20, 1.0, 1e20))
def test_validation_and_marginals_scale_with_covariance(scale: float) -> None:
    Q = scale * _full_rank_psd()
    compact = compact_q(Q, 2)

    np.testing.assert_allclose(
        np.diag(compact.reconstruction), np.diag(Q), rtol=1e-12, atol=scale * 1e-12,
    )
    with pytest.raises(ValueError, match="positive semidefinite"):
        compact_q(np.diag([scale, -scale]), 1)
    with pytest.raises(ValueError, match="symmetric"):
        compact_q(np.asarray([[scale, 0.0], [scale * 1e-6, scale]]), 1)


@pytest.mark.parametrize(
    ("Q", "rank"),
    [
        (np.eye(2)[:, :1], 1),
        (np.asarray([[1.0, 0.1], [0.2, 1.0]]), 1),
        (np.asarray([[1.0, 2.0], [2.0, 1.0]]), 1),
        (np.asarray([[1.0, np.nan], [np.nan, 1.0]]), 1),
        (np.asarray([[1.0 + 1.0j]]), 1),
        (np.empty((0, 0)), 0),
        (np.eye(2), -1),
        (np.eye(2), 3),
        (np.eye(2), 1.5),
        (np.eye(2), True),
    ],
)
def test_invalid_inputs_are_rejected(Q: np.ndarray, rank: object) -> None:
    with pytest.raises(ValueError):
        compact_q(Q, rank)  # type: ignore[arg-type]


def test_roundoff_scale_asymmetry_and_psd_noise_are_accepted() -> None:
    Q = np.asarray([[1.0, 0.25], [0.25 + 1e-15, 1.0]])
    # The first matrix is only asymmetric at roundoff scale, and a separate
    # singular covariance checks clipping only roundoff-negative eigenvalues.
    compact = compact_q(Q, 1)
    assert compact.L.shape == (2, 1)
    singular = np.asarray([[1.0, 1.0], [1.0, 1.0 - 1e-15]])
    assert compact_q(singular, 1).D.min() >= -1e-12
