"""Convergence Analysis for CW-Gossip Protocol.

Theoretical bounds on convergence rate based on spectral properties
of the mixing matrix and quantization effects.
"""

import numpy as np


def spectral_gap(adjacency: np.ndarray) -> float:
    """Compute the spectral gap of a row-stochastic mixing matrix.

    The spectral gap is defined as 1 - lambda_2, where lambda_2 is the
    second largest eigenvalue (in magnitude) of the mixing matrix.
    A larger spectral gap implies faster convergence.

    For a graph with adjacency matrix A, we construct a simple
    row-stochastic mixing matrix W where W[i,j] = 1/deg(i) if edge exists.

    Args:
        adjacency: (n, n) adjacency matrix.

    Returns:
        Spectral gap (1 - lambda_2). Returns 0 if computation fails.
    """
    A = np.asarray(adjacency, dtype=np.float64)
    n = A.shape[0]

    if A.ndim != 2 or n != A.shape[1]:
        raise ValueError("adjacency must be a square matrix")

    row_sum = A.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    W = A / row_sum

    eigenvalues = np.linalg.eigvals(W)
    eigenvalues = np.abs(eigenvalues)
    eigenvalues = np.sort(eigenvalues)[::-1]

    lambda_1 = 1.0
    lambda_2 = eigenvalues[1] if len(eigenvalues) > 1 else 0.0

    spectral_gap = lambda_1 - lambda_2
    return float(spectral_gap)


def theoretical_convergence_bound(
    spectral_gap_val: float,
    n_rounds: int,
    initial_diversity: float = 1.0,
) -> float:
    """Compute theoretical convergence bound based on spectral gap.

    For a gossip protocol with spectral gap gamma, the diversity
    (measured as L2 distance from consensus) decays as:
        diversity(t) <= (1 - gamma)^t * diversity(0)

    Args:
        spectral_gap_val: Spectral gap of the mixing matrix.
        n_rounds: Number of gossip rounds.
        initial_diversity: Initial diversity measure (default 1.0).

    Returns:
        Upper bound on diversity after n_rounds.
    """
    if spectral_gap_val <= 0:
        return initial_diversity

    decay_rate = 1.0 - spectral_gap_val
    decay_rate = np.clip(decay_rate, 0.0, 1.0)

    bound = initial_diversity * (decay_rate ** n_rounds)
    return float(bound)


def quantization_error_bound(
    n_classes: int,
    fp16: bool = True,
    packet_loss_rate: float = 0.0,
    n_nodes: int = 10,
) -> float:
    """Compute theoretical error bound due to quantization and packet loss.

    Float16 quantization introduces quantization error of at most 2^-10
    relative error for values in normal range. Packet loss introduces
    zero-filled values which increase effective error.

    Combined bound:
        total_error <= quant_error + packet_loss_error

    Args:
        n_classes: Number of classes in the distribution.
        fp16: If True, account for float16 quantization error.
        packet_loss_rate: Packet loss probability [0, 1).
        n_nodes: Number of nodes in the network.

    Returns:
        Theoretical error bound on consensus distribution.
    """
    quant_error = 0.0
    if fp16:
        quant_error = 2.0 ** (-10)

    packet_loss_error = packet_loss_rate * n_classes * (1.0 / n_nodes)

    total_error = quant_error + packet_loss_error

    return float(total_error)


def compute_optimal_mixing_bound(
    n_nodes: int,
    degree: int,
) -> float:
    """Compute optimal spectral gap bound for a regular graph.

    For a d-regular graph with n nodes, the spectral gap is bounded by:
        gamma >= 2d / (2d + 1)  (for path graphs this is a lower bound)

    Args:
        n_nodes: Number of nodes.
        degree: Average degree of the graph.

    Returns:
        Theoretical lower bound on spectral gap.
    """
    if degree <= 0:
        return 0.0

    max_degree = n_nodes - 1
    optimal_gamma = 1.0 - (2.0 * degree) / (2.0 * degree + 1.0)

    optimal_gamma = np.clip(optimal_gamma, 0.0, 1.0)
    return float(optimal_gamma)


def mixing_matrix_eigenvalues(
    adjacency: np.ndarray,
) -> np.ndarray:
    """Compute eigenvalues of the row-stochastic mixing matrix.

    Args:
        adjacency: (n, n) adjacency matrix.

    Returns:
        Sorted eigenvalues (absolute values) in descending order.
    """
    A = np.asarray(adjacency, dtype=np.float64)
    n = A.shape[0]

    row_sum = A.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    W = A / row_sum

    eigenvalues = np.linalg.eigvals(W)
    eigenvalues = np.abs(eigenvalues)
    eigenvalues = np.sort(eigenvalues)[::-1]

    return eigenvalues


def convergence_time_estimate(
    spectral_gap_val: float,
    tolerance: float = 1e-4,
    initial_diversity: float = 1.0,
) -> float:
    """Estimate number of rounds to reach convergence.

    Uses the bound: diversity(t) <= (1-gamma)^t * diversity(0)
    Solves for t when bound < tolerance.

    Args:
        spectral_gap_val: Spectral gap of the mixing matrix.
        tolerance: Target diversity threshold.
        initial_diversity: Starting diversity.

    Returns:
        Estimated number of rounds to converge.
    """
    if spectral_gap_val <= 0:
        return float('inf')

    decay_rate = 1.0 - spectral_gap_val
    if decay_rate <= 0:
        return 1.0

    t = np.log(tolerance / initial_diversity) / np.log(decay_rate)
    return float(np.ceil(t))
