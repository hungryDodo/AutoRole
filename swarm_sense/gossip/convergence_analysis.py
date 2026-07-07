import numpy as np

def compute_spectral_gap(mixing_matrix: np.ndarray) -> float:
    """ρ = 1 - λ₂(W)"""
    eigenvalues = np.sort(np.linalg.eigvals(mixing_matrix).astype(float))[::-1]
    return 1.0 - eigenvalues[1]

def theoretical_convergence_bound(spectral_gap: float, n_nodes: int, epsilon: float = 0.01) -> int:
    """K ≤ ceil(log(N/ε) / log(1/(1-ρ))) from Olfati-Saber & Murray 2007"""
    import math
    return math.ceil(math.log(n_nodes / epsilon) / math.log(1 / (1 - spectral_gap)))

def quantization_error_bound(bits: int = 16, spectral_gap: float = 0.1) -> float:
    """ε_q = 2^{-bits} / (2 * spectral_gap)"""
    return 2**(-bits) / (2 * spectral_gap)

def analyze_topology(n_nodes: int, topology: str = 'ring') -> dict:
    """Compute theoretical spectral gap for common topologies"""
    if topology == 'ring':
        # λ₂ ≈ cos(2π/N) for ring
        spectral_gap = 1 - np.cos(2 * np.pi / n_nodes)
    elif topology == 'full':
        spectral_gap = 1.0  # instant convergence
    else:
        spectral_gap = 0.5  # default estimate

    bound_n5 = theoretical_convergence_bound(spectral_gap, 5)
    bound_n10 = theoretical_convergence_bound(spectral_gap, 10)

    return {
        'topology': topology,
        'spectral_gap': spectral_gap,
        'convergence_bound_n5': bound_n5,
        'convergence_bound_n10': bound_n10
    }