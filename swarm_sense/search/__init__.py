"""Memory-Aware NAS / Structured Search Framework for SwarmSense."""

from .search_space import (
    CNN1D_SPACE,
    DSCNN_SPACE,
    MLP_SPACE,
    CNN1DCandidate,
    DSCNNCandidate,
    MLPCandidate,
    total_candidates,
)

from .generate_candidates import (
    generate_cnn1d_grid,
    generate_dscnn_grid,
    generate_mlp_grid,
    generate_all,
    filter_by_params,
    filter_by_dtype,
)

from .score_model_profile import (
    score_profile,
    default_weights,
    pareto_front,
)

__all__ = [
    # Search space
    "CNN1D_SPACE",
    "DSCNN_SPACE",
    "MLP_SPACE",
    "CNN1DCandidate",
    "DSCNNCandidate",
    "MLPCandidate",
    "total_candidates",
    # Generator
    "generate_cnn1d_grid",
    "generate_dscnn_grid",
    "generate_mlp_grid",
    "generate_all",
    "filter_by_params",
    "filter_by_dtype",
    # Scorer
    "score_profile",
    "default_weights",
    "pareto_front",
]