"""Zero-shot proxy metrics for NAS candidate scoring.

This module implements hardware-aware and expressiveness proxies that do not
require training. These proxies estimate:
- Hardware constraints (memory usage, arena risk)
- Expressiveness (approximate linear region coverage, kernel-channel score)
- Combined zero-shot score
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple, Optional
import math

from swarm_sense.search.search_space import ArchitectureConfig


# ---------------------------------------------------------------------------
# PAMAP2 input shape constants (from datasets/parsers/pamap2.py)
# ---------------------------------------------------------------------------

# Input window size: 512 samples at 100Hz = 5.12 seconds
PAMAP2_WINDOW_SIZE = 512
# Input channels: 27 (accel+gyro+mag from 3 sensors)
PAMAP2_INPUT_CHANNELS = 27
# Number of output classes
PAMAP2_NUM_CLASSES = 12


# ---------------------------------------------------------------------------
# Memory Constants (ESP32 constraints)
# ---------------------------------------------------------------------------

# ESP32 SRAM arena limit (KB) - conservative estimate for dual-core ESP32
ESP32_ARENA_LIMIT_KB = 80
ESP32_ARENA_LIMIT_BYTES = ESP32_ARENA_LIMIT_KB * 1024

# Feature map size estimate: we track bytes per layer as (channels * width * sizeof(float))
# Using float32 (4 bytes) for estimation; INT8 would be 1 byte
BYTES_PER_FLOAT = 4


# ---------------------------------------------------------------------------
# Proxy Result Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class HardwareProxy:
    """Hardware feasibility proxy results."""

    # Estimated bytes consumed by the early feature map (input layer output)
    early_feature_map_bytes: float

    # Estimated peak memory consumption across all layers
    estimated_peak_bytes: float

    # Whether the candidate is blocked due to memory constraints
    memory_blocked: bool

    # Detailed breakdown of memory usage per layer
    layer_bytes: Dict[str, float]

    @property
    def peak_kb(self) -> float:
        return self.estimated_peak_bytes / 1024

    @property
    def risk_level(self) -> str:
        if self.estimated_peak_bytes > ESP32_ARENA_LIMIT_BYTES:
            return "blocked"
        elif self.estimated_peak_bytes > ESP32_ARENA_LIMIT_BYTES * 0.7:
            return "high"
        elif self.estimated_peak_bytes > ESP32_ARENA_LIMIT_BYTES * 0.4:
            return "medium"
        else:
            return "low"


@dataclass
class ExpressivenessProxy:
    """Expressiveness proxy results."""

    # Kernel-channel interaction score (higher = more expressive)
    kernel_channel_score: float

    # Approximate linear region coverage estimate
    linear_region_coverage: float

    # Combined expressiveness score (0-1 normalized)
    combined_expressiveness: float


@dataclass
class ZeroShotResult:
    """Combined zero-shot evaluation result."""

    hardware: HardwareProxy
    expressiveness: ExpressivenessProxy

    # Latency surrogate (lower = faster expected inference)
    latency_surrogate: float

    # Combined score (higher = better)
    zero_shot_score: float

    # Memory blocked flag
    memory_blocked: bool


# ---------------------------------------------------------------------------
# Hardware Proxy Implementation
# ---------------------------------------------------------------------------

def _estimate_feature_map_size(
    channels: int,
    width: int,
    bytes_per_element: int = BYTES_PER_FLOAT,
) -> float:
    """Estimate feature map memory size.

    Args:
        channels: Number of channels
        width: Spatial dimension (time steps)
        bytes_per_element: Bytes per value (4 for float32, 1 for int8)

    Returns:
        Estimated bytes
    """
    return channels * width * bytes_per_element


def _compute_layer_output_size(
    config: ArchitectureConfig,
    input_width: int,
    layer_idx: int,
) -> Tuple[int, int]:
    """Compute output size for a layer given input width.

    Args:
        config: Architecture configuration
        input_width: Input width (time steps)
        layer_idx: Layer/block index

    Returns:
        (output_channels, output_width) tuple
    """
    if layer_idx == 0:
        channels = config.channels_block0
    else:
        channels = config.channels_block1 if config.num_blocks > 1 else config.channels_block0

    # Compute stride effect
    stride = config.stride_block0 if layer_idx == 0 else 1
    output_width = math.ceil(input_width / stride)

    # Pool after block 0 halves the width
    if layer_idx == 0 and config.pool_after_block0:
        output_width = math.ceil(output_width / 2)

    return channels, output_width


def proxy_hardware(config: ArchitectureConfig) -> HardwareProxy:
    """Estimate hardware resource usage for a candidate architecture.

    This estimates memory usage for the PAMAP2 HAR task (512 window, 27 channels).

    Memory estimation traces the feature map size through each block and
    computes the peak activation memory. It does NOT account for weights,
    only intermediate activations (feature maps).

    Args:
        config: Architecture configuration to evaluate

    Returns:
        HardwareProxy with memory estimates
    """
    input_width = PAMAP2_WINDOW_SIZE  # 512
    input_channels = PAMAP2_INPUT_CHANNELS  # 27

    layer_bytes: Dict[str, float] = {}

    # Initial input: (channels, width) = (27, 512)
    current_width = input_width
    peak_bytes = 0.0

    # Block 0 processing
    ch0_out, width0 = _compute_layer_output_size(config, current_width, layer_idx=0)
    fm0_bytes = _estimate_feature_map_size(ch0_out, width0)
    layer_bytes["block0_output"] = fm0_bytes
    peak_bytes = max(peak_bytes, fm0_bytes)
    current_width = width0

    # Block 1 processing (if num_blocks > 1)
    if config.num_blocks >= 2:
        ch1_out, width1 = _compute_layer_output_size(config, current_width, layer_idx=1)
        fm1_bytes = _estimate_feature_map_size(ch1_out, width1)
        layer_bytes["block1_output"] = fm1_bytes
        peak_bytes = max(peak_bytes, fm1_bytes)
        current_width = width1

    # Block 2 processing (if num_blocks == 3)
    if config.num_blocks >= 3:
        ch2_out, width2 = _compute_layer_output_size(config, current_width, layer_idx=2)
        fm2_bytes = _estimate_feature_map_size(ch2_out, width2)
        layer_bytes["block2_output"] = fm2_bytes
        peak_bytes = max(peak_bytes, fm2_bytes)
        current_width = width2

    # Final classification head (average pooling + fc)
    # AdaptiveAvgPool1d output: (batch, channels, 1) = negligible
    # FC: num_classes * channels (small)
    head_bytes = PAMAP2_NUM_CLASSES * ch0_out * BYTES_PER_FLOAT
    layer_bytes["classification_head"] = head_bytes
    peak_bytes = max(peak_bytes, head_bytes)

    # Early feature map (after first block) - relevant for early exit decisions
    early_feature_bytes = fm0_bytes

    # Memory blocked if peak exceeds ESP32 arena limit
    memory_blocked = peak_bytes > ESP32_ARENA_LIMIT_BYTES

    return HardwareProxy(
        early_feature_map_bytes=early_feature_bytes,
        estimated_peak_bytes=peak_bytes,
        memory_blocked=memory_blocked,
        layer_bytes=layer_bytes,
    )


# ---------------------------------------------------------------------------
# Expressiveness Proxy Implementation
# ---------------------------------------------------------------------------

def proxy_expressiveness(config: ArchitectureConfig) -> ExpressivenessProxy:
    """Estimate expressiveness of a candidate architecture.

    Expressiveness is measured using two proxies:
    1. Kernel-channel score: measures diversity of conv operations
    2. Linear region coverage: estimates how many linear regions the network can form

    These are theoretical approximations based on network width, depth,
    kernel size, and architectural choices.

    Args:
        config: Architecture configuration to evaluate

    Returns:
        ExpressivenessProxy with expressiveness estimates
    """
    # Kernel-channel score: larger kernels + more channels = more expressive
    # Score = kernel_size * log2(avg_channels) * depth_factor
    avg_channels = (config.channels_block0 + config.channels_block1) / 2
    kernel_contribution = config.kernel_size * math.log2(max(avg_channels, 1))

    # Depth contribution: more blocks = more non-linear transformations
    depth_factor = config.num_blocks ** 0.5

    # Architecture-specific adjustments
    arch_multiplier = 1.0
    if config.architecture_family == "DSCNN":
        arch_multiplier = 1.2  # Depthwise separable adds expressiveness per parameter
    elif config.architecture_family == "TCN":
        arch_multiplier = 1.1  # Dilated convolutions add receptive field diversity
    elif config.architecture_family == "MLP":
        arch_multiplier = 0.8  # MLPs are less expressive per parameter for sequence tasks

    kernel_channel_score = kernel_contribution * depth_factor * arch_multiplier

    # Normalize to roughly 0-100 scale
    kernel_channel_score = min(kernel_channel_score / 50.0, 1.0)

    # Linear region coverage: based on network's ability to create diverse features
    # Dilated convolutions in TCN provide exponential receptive field growth
    if config.architecture_family == "TCN":
        # TCN with dilation patterns provides good linear region coverage
        dilation_product = 1
        for d in config.tcn_dilation_pattern:
            dilation_product *= d
        linear_region_coverage = min(math.log2(dilation_product) / 10.0, 1.0)
    else:
        # Standard convolutions: kernel_size and depth contribute
        linear_region_coverage = min(
            (config.kernel_size / 11.0) * (config.num_blocks / 3.0),
            1.0
        )

    # Dropout reduces effective expressiveness (regularization)
    dropout_penalty = 1.0 - (config.dropout_rate * 0.5)

    # Combine scores
    combined = (
        kernel_channel_score * 0.6 +
        linear_region_coverage * 0.3 * dropout_penalty +
        (1.0 if config.normalization != "none" else 0.5) * 0.1
    )

    combined = min(max(combined, 0.0), 1.0)

    return ExpressivenessProxy(
        kernel_channel_score=kernel_channel_score,
        linear_region_coverage=linear_region_coverage,
        combined_expressiveness=combined,
    )


# ---------------------------------------------------------------------------
# Latency Surrogate
# ---------------------------------------------------------------------------

def _compute_latency_surrogate(config: ArchitectureConfig) -> float:
    """Estimate relative latency (lower = faster).

    This is a rough estimate based on:
    - Number of operations (proportional to channels * width * kernel_size)
    - Depth (more blocks = more sequential ops)
    - Whether pooling/striding is used (affects total compute)

    Returns:
        Relative latency score (arbitrary units, lower is better)
    """
    # Base compute per block: channels * width * kernel_size
    width = PAMAP2_WINDOW_SIZE
    in_channels = PAMAP2_INPUT_CHANNELS

    # Block 0 compute estimate
    ch0 = config.channels_block0
    stride_factor = config.stride_block0
    pool_factor = 2 if config.pool_after_block0 else 1
    effective_width0 = width / (stride_factor * pool_factor)
    block0_ops = ch0 * effective_width0 * config.kernel_size * in_channels

    # Block 1 compute estimate
    ch1 = config.channels_block1 if config.num_blocks > 1 else ch0
    effective_width1 = effective_width0
    block1_ops = ch1 * effective_width1 * config.kernel_size * ch0 if config.num_blocks >= 2 else 0

    # Block 2 compute estimate
    ch2 = ch1 if config.num_blocks >= 3 else ch1
    effective_width2 = effective_width1
    block2_ops = ch2 * effective_width2 * config.kernel_size * ch1 if config.num_blocks >= 3 else 0

    # Depth penalty (sequential operations don't parallelize perfectly)
    depth_penalty = 1.0 + (config.num_blocks - 1) * 0.2

    # Total
    total_ops = (block0_ops + block1_ops + block2_ops) * depth_penalty

    # Depthwise separable is roughly 1/k reduction in compute where k = channels
    if config.depthwise_separable:
        total_ops *= 0.7  # Rough estimate

    # TCN has additional dilated conv ops but they can be optimized
    if config.architecture_family == "TCN":
        total_ops *= 1.1  # Small overhead for dilated convs

    return total_ops


# ---------------------------------------------------------------------------
# Zero-Shot Score
# ---------------------------------------------------------------------------

def zero_shot_score(config: ArchitectureConfig) -> ZeroShotResult:
    """Compute the combined zero-shot score for a candidate.

    The zero-shot score combines:
    - Hardware feasibility (must not be memory blocked)
    - Expressiveness (higher is better)
    - Latency surrogate (lower is better, but inverted in score)

    Final score = expressiveness * hardware_factor / latency_surrogate_normalized

    Args:
        config: Architecture configuration to evaluate

    Returns:
        ZeroShotResult with all proxy metrics and combined score
    """
    hardware = proxy_hardware(config)
    expressiveness = proxy_expressiveness(config)
    latency_surrogate = _compute_latency_surrogate(config)

    # Memory blocked candidates get zero hardware score
    if hardware.memory_blocked:
        hw_factor = 0.0
    else:
        # Map risk levels to factors
        risk_factors = {
            "low": 1.0,
            "medium": 0.8,
            "high": 0.5,
            "blocked": 0.0,
        }
        hw_factor = risk_factors.get(hardware.risk_level, 0.5)

    # Normalize latency surrogate to 0-1 scale (lower is better)
    # We use a rough max estimate for normalization
    max_latency = 500_000_000  # Arbitrary large number
    latency_normalized = min(latency_surrogate / max_latency, 1.0)

    # Invert latency (higher score = faster)
    latency_score = 1.0 - latency_normalized

    # Combined zero-shot score
    # Expressiveness is the primary driver (0-1)
    # Hardware factor modulates it
    # Latency provides secondary boost
    zero_shot = (
        expressiveness.combined_expressiveness * hw_factor * 0.5 +
        latency_score * hw_factor * 0.3 +
        hw_factor * 0.2  # Base score for feasible architectures
    )

    return ZeroShotResult(
        hardware=hardware,
        expressiveness=expressiveness,
        latency_surrogate=latency_surrogate,
        zero_shot_score=zero_shot,
        memory_blocked=hardware.memory_blocked,
    )


# ---------------------------------------------------------------------------
# Convenience Functions
# ---------------------------------------------------------------------------

def score_candidate(config: ArchitectureConfig) -> Tuple[float, bool, Dict[str, Any]]:
    """Score a single candidate and return key metrics.

    Args:
        config: Architecture configuration

    Returns:
        Tuple of (zero_shot_score, memory_blocked, details_dict)
    """
    result = zero_shot_score(config)
    details = {
        "score": result.zero_shot_score,
        "memory_blocked": result.memory_blocked,
        "peak_kb": result.hardware.peak_kb,
        "expressiveness": result.expressiveness.combined_expressiveness,
        "latency_surrogate": result.latency_surrogate,
        "risk_level": result.hardware.risk_level,
    }
    return result.zero_shot_score, result.memory_blocked, details


def compare_to_baseline(config: ArchitectureConfig) -> Dict[str, Any]:
    """Compare a candidate to the CNN1D_SMALL_INT8 baseline.

    Returns comparison metrics.
    """
    # CNN1D_SMALL_INT8 baseline configuration (approximate)
    baseline_score, baseline_blocked, baseline_details = score_candidate(
        ArchitectureConfig(
            architecture_family="CNN1D",
            num_blocks=1,
            channels_block0=8,
            channels_block1=16,
            kernel_size=7,
            stride_block0=1,
            pool_after_block0=True,
            depthwise_separable=False,
            tcn_dilation_pattern=[1, 2],
            dropout_rate=0.1,
            normalization="batchnorm",
        )
    )

    candidate_score, candidate_blocked, candidate_details = score_candidate(config)

    return {
        "baseline_score": baseline_score,
        "candidate_score": candidate_score,
        "baseline_blocked": baseline_blocked,
        "candidate_blocked": candidate_blocked,
        "improvement_ratio": candidate_score / baseline_score if baseline_score > 0 else 0,
        "beats_baseline": candidate_score > baseline_score and not candidate_blocked,
    }
