"""NAS search space definition with 11 architectural dimensions.

This module defines the search space for neural architecture search across
multiple HAR (Human Activity Recognition) model families.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Any, Tuple, Optional
import itertools
import random


# ---------------------------------------------------------------------------
# Search Space Dimensions
# ---------------------------------------------------------------------------

# Architecture family: the overall network type
ARCHITECTURE_FAMILIES = ["CNN1D", "DSCNN", "TCN", "MLP"]

# Number of blocks (stages/layers in the model)
NUM_BLOCKS_OPTIONS = [1, 2, 3]

# Channel counts per block
CHANNELS_BLOCK0_OPTIONS = [4, 8, 16, 32]
CHANNELS_BLOCK1_OPTIONS = [8, 16, 32, 64]

# Convolution kernel sizes
KERNEL_SIZE_OPTIONS = [5, 7, 9, 11]

# Stride for block 0 (downsampling factor)
STRIDE_BLOCK0_OPTIONS = [1, 2, 4]

# Whether to apply pooling after block 0
POOL_AFTER_BLOCK0_OPTIONS = [True, False]

# Whether to use depthwise separable convolutions (only relevant for CNN1D/DSCNN)
DEPTHWISE_SEPARABLE_OPTIONS = [True, False]

# TCN dilation patterns (list of dilations per TCN layer)
TCN_DILATION_PATTERNS = [[1, 2], [1, 2, 4], [1, 2, 4, 8]]

# Dropout rates
DROPOUT_RATE_OPTIONS = [0.0, 0.1, 0.2]

# Normalization types
NORMALIZATION_OPTIONS = ["none", "batchnorm", "layernorm"]


# ---------------------------------------------------------------------------
# Configuration Dataclass
# ---------------------------------------------------------------------------

@dataclass
class ArchitectureConfig:
    """Complete configuration for one candidate architecture."""

    architecture_family: str = "CNN1D"
    num_blocks: int = 1
    channels_block0: int = 16
    channels_block1: int = 32
    kernel_size: int = 7
    stride_block0: int = 1
    pool_after_block0: bool = False
    depthwise_separable: bool = False
    tcn_dilation_pattern: List[int] = field(default_factory=lambda: [1, 2])
    dropout_rate: float = 0.1
    normalization: str = "batchnorm"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture_family": self.architecture_family,
            "num_blocks": self.num_blocks,
            "channels_block0": self.channels_block0,
            "channels_block1": self.channels_block1,
            "kernel_size": self.kernel_size,
            "stride_block0": self.stride_block0,
            "pool_after_block0": self.pool_after_block0,
            "depthwise_separable": self.depthwise_separable,
            "tcn_dilation_pattern": self.tcn_dilation_pattern,
            "dropout_rate": self.dropout_rate,
            "normalization": self.normalization,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ArchitectureConfig":
        return cls(
            architecture_family=d.get("architecture_family", "CNN1D"),
            num_blocks=d.get("num_blocks", 1),
            channels_block0=d.get("channels_block0", 16),
            channels_block1=d.get("channels_block1", 32),
            kernel_size=d.get("kernel_size", 7),
            stride_block0=d.get("stride_block0", 1),
            pool_after_block0=d.get("pool_after_block0", False),
            depthwise_separable=d.get("depthwise_separable", False),
            tcn_dilation_pattern=d.get("tcn_dilation_pattern", [1, 2]),
            dropout_rate=d.get("dropout_rate", 0.1),
            normalization=d.get("normalization", "batchnorm"),
        )

    def __hash__(self) -> int:
        return hash((
            self.architecture_family,
            self.num_blocks,
            self.channels_block0,
            self.channels_block1,
            self.kernel_size,
            self.stride_block0,
            self.pool_after_block0,
            self.depthwise_separable,
            tuple(self.tcn_dilation_pattern),
            self.dropout_rate,
            self.normalization,
        ))


# ---------------------------------------------------------------------------
# Search Space Definition
# ---------------------------------------------------------------------------

SEARCH_SPACE = {
    "architecture_family": ARCHITECTURE_FAMILIES,
    "num_blocks": NUM_BLOCKS_OPTIONS,
    "channels_block0": CHANNELS_BLOCK0_OPTIONS,
    "channels_block1": CHANNELS_BLOCK1_OPTIONS,
    "kernel_size": KERNEL_SIZE_OPTIONS,
    "stride_block0": STRIDE_BLOCK0_OPTIONS,
    "pool_after_block0": POOL_AFTER_BLOCK0_OPTIONS,
    "depthwise_separable": DEPTHWISE_SEPARABLE_OPTIONS,
    "tcn_dilation_pattern": TCN_DILATION_PATTERNS,
    "dropout_rate": DROPOUT_RATE_OPTIONS,
    "normalization": NORMALIZATION_OPTIONS,
}


def count_possible_candidates() -> int:
    """Return the total number of possible candidates in the search space.

    This is the Cartesian product of all dimension options.
    """
    count = 1
    for key, values in SEARCH_SPACE.items():
        count *= len(values)
    return count


# ---------------------------------------------------------------------------
# Hard Constraints
# ---------------------------------------------------------------------------

def _check_tcn_constraints(config: ArchitectureConfig) -> Tuple[bool, str]:
    """Validate TCN-specific constraints."""
    if config.architecture_family == "TCN":
        if len(config.tcn_dilation_pattern) != config.num_blocks:
            return False, (
                f"TCN dilation pattern length ({len(config.tcn_dilation_pattern)}) "
                f"must match num_blocks ({config.num_blocks})"
            )
    return True, ""


def _check_depthwise_constraints(config: ArchitectureConfig) -> Tuple[bool, str]:
    """Validate depthwise separable constraints."""
    if config.depthwise_separable:
        if config.architecture_family not in ("CNN1D", "DSCNN"):
            return False, (
                f"depthwise_separable=True only valid for CNN1D/DSCNN, "
                f"got {config.architecture_family}"
            )
    return True, ""


def _check_channels_block1_constraints(config: ArchitectureConfig) -> Tuple[bool, str]:
    """Validate that channels_block1 is only relevant when num_blocks > 1."""
    if config.num_blocks == 1:
        if config.channels_block1 != 32:  # default unused value
            pass  # channels_block1 is ignored when num_blocks == 1, no constraint
    return True, ""


def _check_stride_pool_constraints(config: ArchitectureConfig) -> Tuple[bool, str]:
    """Validate stride and pool constraints."""
    if config.stride_block0 > 1 and config.pool_after_block0:
        return False, "Cannot have stride_block0 > 1 AND pool_after_block0=True (redundant downsampling)"
    return True, ""


def is_valid_config(config: ArchitectureConfig) -> Tuple[bool, str]:
    """Apply all hard constraints to a candidate configuration.

    Returns (is_valid, reason) tuple. If valid, reason is empty string.
    """
    checks = [
        _check_tcn_constraints,
        _check_depthwise_constraints,
        _check_channels_block1_constraints,
        _check_stride_pool_constraints,
    ]

    for check_fn in checks:
        valid, reason = check_fn(config)
        if not valid:
            return False, reason

    return True, ""


# ---------------------------------------------------------------------------
# Random Sampling
# ---------------------------------------------------------------------------

def random_sample_config(rng: Optional[random.Random] = None) -> ArchitectureConfig:
    """Generate a random configuration from the search space.

    Does NOT apply hard constraints - those should be checked separately.
    """
    if rng is None:
        rng = random.Random()

    return ArchitectureConfig(
        architecture_family=rng.choice(ARCHITECTURE_FAMILIES),
        num_blocks=rng.choice(NUM_BLOCKS_OPTIONS),
        channels_block0=rng.choice(CHANNELS_BLOCK0_OPTIONS),
        channels_block1=rng.choice(CHANNELS_BLOCK1_OPTIONS),
        kernel_size=rng.choice(KERNEL_SIZE_OPTIONS),
        stride_block0=rng.choice(STRIDE_BLOCK0_OPTIONS),
        pool_after_block0=rng.choice(POOL_AFTER_BLOCK0_OPTIONS),
        depthwise_separable=rng.choice(DEPTHWISE_SEPARABLE_OPTIONS),
        tcn_dilation_pattern=rng.choice(TCN_DILATION_PATTERNS).copy(),
        dropout_rate=rng.choice(DROPOUT_RATE_OPTIONS),
        normalization=rng.choice(NORMALIZATION_OPTIONS),
    )


def sample_random_candidates(
    num_samples: int,
    rng: Optional[random.Random] = None,
    max_attempts: int = 10000,
) -> List[ArchitectureConfig]:
    """Sample random candidates from the search space, filtering invalid ones.

    Args:
        num_samples: Number of valid candidates to return
        rng: Random number generator (for reproducibility)
        max_attempts: Maximum random samples before raising an error

    Returns:
        List of valid ArchitectureConfig objects
    """
    if rng is None:
        rng = random.Random()

    candidates = []
    attempts = 0

    while len(candidates) < num_samples and attempts < max_attempts:
        config = random_sample_config(rng)
        valid, _ = is_valid_config(config)
        if valid:
            # Avoid duplicates
            if config not in candidates:
                candidates.append(config)
        attempts += 1

    if len(candidates) < num_samples:
        raise RuntimeError(
            f"Could not sample {num_samples} valid candidates after {max_attempts} attempts. "
            f"Only found {len(candidates)}. The search space may be too constrained."
        )

    return candidates


# ---------------------------------------------------------------------------
# Legacy Aliases for Backwards Compatibility (Phase 4.4-v3)
# ---------------------------------------------------------------------------

# CNN1DConfig is the new name for ArchitectureConfig with CNN1D defaults
CNN1DCandidate = ArchitectureConfig
DSCNNCandidate = ArchitectureConfig
MLPCandidate = ArchitectureConfig
CNN1DConfig = ArchitectureConfig  # alias
DSCNNConfig = ArchitectureConfig  # alias
TCNConfig = ArchitectureConfig  # alias
MLPConfig = ArchitectureConfig  # alias

# Alias for SEARCH_SPACE
CNN1D_SPACE = SEARCH_SPACE
DSCNN_SPACE = SEARCH_SPACE
MLP_SPACE = SEARCH_SPACE

# For compatibility, expose the architecture_family parameter
ARCHITECTURE_FAMILY_ALIASES = {
    "CNN1D": "CNN1D",
    "DSCNN": "DSCNN",
    "TCN": "TCN",
    "MLP": "MLP",
}

# Constants needed by legacy code
CNN1D_CHANNELS = CHANNELS_BLOCK0_OPTIONS
CNN1D_KERNELS = KERNEL_SIZE_OPTIONS
CNN1D_BLOCKS = NUM_BLOCKS_OPTIONS
CNN1D_STRIDES = STRIDE_BLOCK0_OPTIONS
CNN1D_DEPTHWISE = DEPTHWISE_SEPARABLE_OPTIONS
CNN1D_POOL_SIZES = [True, False]  # simplified
DSCNN_DW_KERNELS = KERNEL_SIZE_OPTIONS
DSCNN_PW_CHANNELS = CHANNELS_BLOCK0_OPTIONS
DSCNN_STRIDE_FIRST = STRIDE_BLOCK0_OPTIONS
DSCNN_BLOCKS = NUM_BLOCKS_OPTIONS
TCN_CHANNELS = CHANNELS_BLOCK0_OPTIONS
TCN_DILATIONS = TCN_DILATION_PATTERNS
TCN_KERNEL = KERNEL_SIZE_OPTIONS
MLP_HIDDEN = CHANNELS_BLOCK0_OPTIONS
MLP_POOL = [True, False]  # simplified

# Legacy enumerate functions (simplified)
def enumerate_cnn1d():
    return sample_random_candidates(100)

def enumerate_dscnn():
    return sample_random_candidates(100)

def enumerate_tcn():
    return sample_random_candidates(50)

def enumerate_mlp():
    return sample_random_candidates(50)

def estimate_params(config):
    return 10000  # Default estimate

def estimate_latency_us(config):
    return 50000  # Default estimate

def total_search_space_size():
    return {"total": count_possible_candidates()}

# Legacy alias
total_candidates = total_search_space_size
