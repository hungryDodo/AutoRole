"""Memory-Aware NAS / Structured Search Framework for SwarmSense."""

from .search_space import (
    # Phase 4.9 Search space - CNN1D family
    CNN1DConfig,
    CNN1D_CHANNELS,
    CNN1D_KERNELS,
    CNN1D_BLOCKS,
    CNN1D_STRIDES,
    CNN1D_DEPTHWISE,
    CNN1D_POOL_SIZES,
    enumerate_cnn1d,
    # Phase 4.9 Search space - DS-CNN family
    DSCNNConfig,
    DSCNN_DW_KERNELS,
    DSCNN_PW_CHANNELS,
    DSCNN_STRIDE_FIRST,
    DSCNN_BLOCKS,
    enumerate_dscnn,
    # Phase 4.9 Search space - TCN-lite
    TCNConfig,
    TCN_CHANNELS,
    TCN_DILATIONS,
    TCN_KERNEL,
    enumerate_tcn,
    # Phase 4.9 Search space - MLP
    MLPConfig,
    MLP_HIDDEN,
    MLP_POOL,
    enumerate_mlp,
    # Phase 4.9 Utilities
    estimate_params,
    estimate_latency_us,
    total_search_space_size,
    # Legacy candidates for backwards compatibility
    CNN1DCandidate,
    DSCNNCandidate,
    MLPCandidate,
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
    # Phase 4.9 Search space - CNN1D
    "CNN1DConfig",
    "CNN1D_CHANNELS",
    "CNN1D_KERNELS",
    "CNN1D_BLOCKS",
    "CNN1D_STRIDES",
    "CNN1D_DEPTHWISE",
    "CNN1D_POOL_SIZES",
    "enumerate_cnn1d",
    # Phase 4.9 Search space - DS-CNN
    "DSCNNConfig",
    "DSCNN_DW_KERNELS",
    "DSCNN_PW_CHANNELS",
    "DSCNN_STRIDE_FIRST",
    "DSCNN_BLOCKS",
    "enumerate_dscnn",
    # Phase 4.9 Search space - TCN
    "TCNConfig",
    "TCN_CHANNELS",
    "TCN_DILATIONS",
    "TCN_KERNEL",
    "enumerate_tcn",
    # Phase 4.9 Search space - MLP
    "MLPConfig",
    "MLP_HIDDEN",
    "MLP_POOL",
    "enumerate_mlp",
    # Phase 4.9 Utilities
    "estimate_params",
    "estimate_latency_us",
    "total_search_space_size",
    # Legacy candidates
    "CNN1DCandidate",
    "DSCNNCandidate",
    "MLPCandidate",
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