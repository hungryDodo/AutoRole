"""Generate architecture candidates from search spaces."""

from itertools import product
from typing import List, Optional

from .search_space import (
    CNN1D_SPACE,
    DSCNN_SPACE,
    MLP_SPACE,
    CNN1DCandidate,
    DSCNNCandidate,
    MLPCandidate,
    TCNConfig,
)


def generate_cnn1d_grid() -> List[CNN1DCandidate]:
    """Enumerate all CNN1D candidates from the search space."""
    candidates = []
    for channels_block0, kernel_size, num_blocks, stride_block0, depthwise_separable, pool_after_block0, normalization in product(
        CNN1D_SPACE["channels_block0"],
        CNN1D_SPACE["kernel_size"],
        CNN1D_SPACE["num_blocks"],
        CNN1D_SPACE["stride_block0"],
        CNN1D_SPACE["depthwise_separable"],
        CNN1D_SPACE["pool_after_block0"],
        CNN1D_SPACE["normalization"],
    ):
        candidates.append(
            CNN1DCandidate(
                architecture_family="CNN1D",
                channels_block0=channels_block0,
                kernel_size=kernel_size,
                num_blocks=num_blocks,
                stride_block0=stride_block0,
                depthwise_separable=depthwise_separable,
                pool_after_block0=pool_after_block0,
                normalization=normalization,
            )
        )
    return candidates


def generate_dscnn_grid() -> List[DSCNNCandidate]:
    """Enumerate all DS-CNN candidates from the search space."""
    candidates = []
    for pointwise_channels, depthwise_kernel, blocks, early_pooling, dtype in product(
        DSCNN_SPACE["pointwise_channels"],
        DSCNN_SPACE["depthwise_kernel"],
        DSCNN_SPACE["blocks"],
        DSCNN_SPACE["early_pooling"],
        DSCNN_SPACE["dtype"],
    ):
        candidates.append(
            DSCNNCandidate(
                pointwise_channels=pointwise_channels,
                depthwise_kernel=depthwise_kernel,
                blocks=blocks,
                early_pooling=early_pooling,
                dtype=dtype,
            )
        )
    return candidates


def generate_mlp_grid() -> List[MLPCandidate]:
    """Enumerate all MLP candidates from the search space."""
    candidates = []
    for hidden_size, layers, pool_size, dtype in product(
        MLP_SPACE["hidden_size"],
        MLP_SPACE["layers"],
        MLP_SPACE["pool"],
        MLP_SPACE["dtype"],
    ):
        candidates.append(
            MLPCandidate(
                hidden_size=hidden_size,
                layers=layers,
                pool_size=pool_size,
                dtype=dtype,
            )
        )
    return candidates


def generate_tcn_grid() -> List[TCNConfig]:
    """Enumerate all TCN-lite candidates from the search space."""
    from .search_space import TCN_CHANNELS, TCN_KERNEL, TCN_DILATIONS, TCN_DTYPES
    candidates = []
    for channels, kernel_size, dilations, dtype in product(
        TCN_CHANNELS,
        TCN_KERNEL,
        TCN_DILATIONS,
        TCN_DTYPES,
    ):
        candidates.append(
            TCNConfig(
                channels=channels,
                kernel_size=kernel_size,
                dilations=dilations,
                dtype=dtype,
            )
        )
    return candidates


def generate_all() -> List:
    """Combine all architecture families into a single list."""
    return generate_cnn1d_grid() + generate_dscnn_grid() + generate_mlp_grid() + generate_tcn_grid()


def filter_by_params(candidates: List, max_params: Optional[int] = None) -> List:
    """
    Exclude candidates exceeding parameter budget.

    Args:
        candidates: List of architecture candidates
        max_params: Maximum number of parameters (bytes). If None, no filtering.

    Returns:
        Filtered list of candidates.
    """
    if max_params is None:
        return candidates

    filtered = []
    for c in candidates:
        params = estimate_params(c)
        if params is not None and params <= max_params:
            filtered.append(c)
    return filtered


def filter_by_dtype(candidates: List, dtype: str) -> List:
    """
    Include only candidates with the specified dtype.

    Args:
        candidates: List of architecture candidates
        dtype: Data type to filter by (e.g., "int8", "fp32")

    Returns:
        Filtered list of candidates.
    """
    return [c for c in candidates if c.dtype == dtype]


def estimate_params(candidate, input_timesteps=100, input_channels=27) -> Optional[int]:
    """
    Rough parameter count estimate for a candidate (bytes).

    Uses architectural formulas:
    - CNN1D: channels * kernel_size * input_channels + channels (bias) per block
    - DS-CNN: depthwise (in_channels * kernel) + pointwise (in_channels * out_channels)
    - MLP: input_size * hidden_size + hidden_size (bias) per layer

    For server-side exploration, uses PAMAP2 input sizes by default (W=100, C=27).
    Returns None if candidate type is unrecognized.
    """
    W, C = input_timesteps, input_channels

    if isinstance(candidate, CNN1DCandidate):
        # Conv1D params per block: out_ch * (in_ch * kernel + 1)
        # Simple estimation: first layer uses C input channels
        in_ch = C
        params = 0
        out_ch = candidate.channels
        for _ in range(candidate.blocks):
            params += out_ch * (in_ch * candidate.kernel_size + 1)
            in_ch = out_ch
        # Classification head
        params += out_ch * 6 + 6  # linear
        return params

    elif isinstance(candidate, DSCNNCandidate):
        # DWConv: in_ch * kernel + in_ch (bias)
        # PWConv: in_ch * out_ch + out_ch (bias)
        in_ch = C
        params = 0
        out_ch = candidate.pointwise_channels
        for _ in range(candidate.blocks):
            params += in_ch * candidate.depthwise_kernel + in_ch  # depthwise
            params += in_ch * out_ch + out_ch  # pointwise
            in_ch = out_ch
        params += out_ch * 6 + 6
        return params

    elif isinstance(candidate, MLPCandidate):
        # MLP: flatten input, linear layers
        if candidate.pooled_input:
            flat_input = C  # pooled to single value per channel
        else:
            flat_input = W * C
        params = flat_input * candidate.hidden_size + candidate.hidden_size  # fc1
        for _ in range(candidate.layers - 1):
            params += candidate.hidden_size * candidate.hidden_size + candidate.hidden_size
        params += candidate.hidden_size * 6 + 6  # fc_out
        return params

    return None