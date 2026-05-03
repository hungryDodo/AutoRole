"""Memory-Aware NAS / Structured Search Framework for SwarmSense."""

from .search_space import (
    # Phase 4.9 Search space - Unified ArchitectureConfig (11 dimensions)
    ArchitectureConfig,
    SEARCH_SPACE,
    ARCHITECTURE_FAMILIES,
    NUM_BLOCKS_OPTIONS,
    CHANNELS_BLOCK0_OPTIONS,
    CHANNELS_BLOCK1_OPTIONS,
    KERNEL_SIZE_OPTIONS,
    STRIDE_BLOCK0_OPTIONS,
    POOL_AFTER_BLOCK0_OPTIONS,
    DEPTHWISE_SEPARABLE_OPTIONS,
    TCN_DILATION_PATTERNS,
    DROPOUT_RATE_OPTIONS,
    NORMALIZATION_OPTIONS,
    count_possible_candidates,
    is_valid_config,
    random_sample_config,
    sample_random_candidates,
    # Legacy candidates for backwards compatibility (Phase 4.4-v3)
    CNN1DCandidate,
    DSCNNCandidate,
    MLPCandidate,
    CNN1DConfig,  # alias for ArchitectureConfig
    DSCNNConfig,  # alias for ArchitectureConfig
    MLPConfig,  # alias for ArchitectureConfig
    TCNConfig,  # alias for ArchitectureConfig
    CNN1D_SPACE,
    DSCNN_SPACE,
    MLP_SPACE,
    CNN1D_CHANNELS,
    CNN1D_KERNELS,
    CNN1D_BLOCKS,
    CNN1D_STRIDES,
    CNN1D_DEPTHWISE,
    CNN1D_POOL_SIZES,
    DSCNN_DW_KERNELS,
    DSCNN_PW_CHANNELS,
    DSCNN_STRIDE_FIRST,
    DSCNN_BLOCKS,
    TCN_CHANNELS,
    TCN_DILATIONS,
    TCN_KERNEL,
    MLP_HIDDEN,
    MLP_POOL,
    enumerate_cnn1d,
    enumerate_dscnn,
    enumerate_tcn,
    enumerate_mlp,
    estimate_params,
    estimate_latency_us,
    total_search_space_size,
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
    "CNN1D_SPACE",
    "enumerate_cnn1d",
    # Phase 4.9 Search space - DS-CNN
    "DSCNNConfig",
    "DSCNN_DW_KERNELS",
    "DSCNN_PW_CHANNELS",
    "DSCNN_STRIDE_FIRST",
    "DSCNN_BLOCKS",
    "DSCNN_SPACE",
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
    "MLP_SPACE",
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