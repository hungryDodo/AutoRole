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

# Phase 4.4-v3 Memory-Aware NAS
from .role_head_search import (
    RoleHeadSearchSpace,
    RoleHeadConfig,
    HEAD_TYPE,
    HEAD_CHANNELS,
    BACKBONE_CHANNELS,
    BACKBONE_DEPTH,
    estimate_role_head_params,
    estimate_flash_size,
)

from .memory_budget import (
    MemoryBudget,
    ESP32S3_DRAM,
    ESP32S3_FLASH_MODEL_MAX,
    check_model_fit,
)

from .pareto_selector import (
    ParetoSelector,
    Candidate,
    ObjectiveSpec,
    ObjectiveDirection,
    ModelState,
    candidates_from_dicts,
    candidates_from_profiles,
)

from .staged_search import (
    StagedSearch,
    StageResult,
    SearchStage,
    run_staged_search,
)

__all__ = [
    # Phase 4.3 Search space
    "CNN1D_SPACE",
    "DSCNN_SPACE",
    "MLP_SPACE",
    "CNN1DCandidate",
    "DSCNNCandidate",
    "MLPCandidate",
    "total_candidates",
    # Phase 4.3 Generator
    "generate_cnn1d_grid",
    "generate_dscnn_grid",
    "generate_mlp_grid",
    "generate_all",
    "filter_by_params",
    "filter_by_dtype",
    # Phase 4.3 Scorer
    "score_profile",
    "default_weights",
    "pareto_front",
    # Phase 4.4-v3 Role Head Search
    "RoleHeadSearchSpace",
    "RoleHeadConfig",
    "HEAD_TYPE",
    "HEAD_CHANNELS",
    "BACKBONE_CHANNELS",
    "BACKBONE_DEPTH",
    "estimate_role_head_params",
    "estimate_flash_size",
    # Phase 4.4-v3 Memory Budget
    "MemoryBudget",
    "ESP32S3_DRAM",
    "ESP32S3_FLASH_MODEL_MAX",
    "check_model_fit",
    # Phase 4.4-v3 Pareto Selector
    "ParetoSelector",
    "Candidate",
    "ObjectiveSpec",
    "ObjectiveDirection",
    "ModelState",
    "candidates_from_dicts",
    "candidates_from_profiles",
    # Phase 4.4-v3 Staged Search
    "StagedSearch",
    "StageResult",
    "SearchStage",
    "run_staged_search",
]
