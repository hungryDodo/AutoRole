"""Expanded search space definitions for CNN1D, DS-CNN, TCN-lite, and MLP architectures.

AutoRole Phase 4.9 - Real memory-aware NAS/search implementation.
Board anchor points for surrogate model:
- CNN1D_SMALL_INT8: 38,615μs (baseline)
- CNN1D_TINY_INT8: 38,619μs (same latency, very small model)
- dscnn_memsafe_stride4: 85,904μs
- dscnn_memsafe_micro: 98,919μs
- dscnn_stride2: 170,700μs
- DS-CNN_V2_TINY: 340,380μs
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import itertools
import math

# =============================================================================
# CNN1D family search space
# =============================================================================
CNN1D_CHANNELS = [4, 8, 12, 16, 24, 32]
CNN1D_KERNELS = [3, 5, 7, 9]
CNN1D_BLOCKS = [1, 2, 3]
CNN1D_STRIDES = [1, 2]  # No stride4 in CNN1D, use pooling instead
CNN1D_DEPTHWISE = [False, True]  # Optionally depthwise separable
CNN1D_DTYPES = ["int8"]  # Focus on int8 for memory efficiency

# CNN1D blocks can use pooling instead of stride for temporal reduction
CNN1D_POOL_SIZES = [2, 4]  # MaxPool window size (None means no pool)

# =============================================================================
# DS-CNN memsafe family search space
# =============================================================================
DSCNN_DW_KERNELS = [3, 5, 7]
DSCNN_PW_CHANNELS = [4, 8, 12, 16, 24, 32]
DSCNN_STRIDE_FIRST = [2, 4]  # Stride in first DWConv for temporal reduction
DSCNN_BLOCKS = [1, 2]
DSCNN_DTYPES = ["int8"]

# =============================================================================
# TCN-lite (Temporal Convolutional Network - lightweight)
# =============================================================================
TCN_CHANNELS = [4, 8, 16]
TCN_DILATIONS = [[1, 2], [1, 2, 4]]
TCN_KERNEL = [3, 5]
TCN_DTYPES = ["int8"]

# =============================================================================
# Pooled MLP
# =============================================================================
MLP_HIDDEN = [16, 32, 64]
MLP_POOL = [2, 4, 8]
MLP_DTYPES = ["int8"]


@dataclass
class ArchitectureConfig:
    """Base architecture configuration."""
    architecture: str
    dtype: str = "int8"

    @property
    def model_id(self) -> str:
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ArchitectureConfig":
        raise NotImplementedError


@dataclass
class CNN1DConfig(ArchitectureConfig):
    """CNN1D architecture candidate.

    CNN1D family uses 1D convolutions with optional depthwise separable variant.
    Temporal reduction via stride or max pooling.
    """
    architecture: str = "cnn1d"
    channels: int = 16
    kernel_size: int = 7
    blocks: int = 2
    stride: int = 1
    depthwise: bool = False
    pool_size: Optional[int] = None  # None = no pooling
    dtype: str = "int8"

    @property
    def model_id(self) -> str:
        dw = "_dw" if self.depthwise else ""
        pool = f"_pool{self.pool_size}" if self.pool_size else ""
        return (
            f"cnn1d_ch{self.channels}_k{self.kernel_size}_b{self.blocks}"
            f"_s{self.stride}{dw}{pool}_{self.dtype}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture": self.architecture,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "blocks": self.blocks,
            "stride": self.stride,
            "depthwise": self.depthwise,
            "pool_size": self.pool_size,
            "dtype": self.dtype,
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CNN1DConfig":
        return cls(
            architecture=d.get("architecture", "cnn1d"),
            channels=d["channels"],
            kernel_size=d["kernel_size"],
            blocks=d["blocks"],
            stride=d.get("stride", 1),
            depthwise=d.get("depthwise", False),
            pool_size=d.get("pool_size"),
            dtype=d.get("dtype", "int8"),
        )


@dataclass
class DSCNNConfig(ArchitectureConfig):
    """Depthwise Separable CNN architecture candidate.

    DS-CNN uses depthwise separable convolutions for memory efficiency.
    Stride in first block for temporal reduction.
    """
    architecture: str = "dscnn"
    pw_channels: int = 16  # pointwise channels
    dw_kernel: int = 5  # depthwise kernel size
    blocks: int = 2
    stride_first: int = 2  # stride in first DWConv (2 or 4)
    dtype: str = "int8"

    @property
    def model_id(self) -> str:
        return (
            f"dscnn_pc{self.pw_channels}_dk{self.dw_kernel}"
            f"_b{self.blocks}_s{self.stride_first}_{self.dtype}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture": self.architecture,
            "pw_channels": self.pw_channels,
            "dw_kernel": self.dw_kernel,
            "blocks": self.blocks,
            "stride_first": self.stride_first,
            "dtype": self.dtype,
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DSCNNConfig":
        return cls(
            architecture=d.get("architecture", "dscnn"),
            pw_channels=d["pw_channels"],
            dw_kernel=d["dw_kernel"],
            blocks=d["blocks"],
            stride_first=d.get("stride_first", 2),
            dtype=d.get("dtype", "int8"),
        )


@dataclass
class TCNConfig(ArchitectureConfig):
    """TCN-lite (Temporal Convolutional Network - lightweight).

    Uses dilated convolutions for temporal modeling with bounded memory.
    """
    architecture: str = "tcn"
    channels: int = 8
    kernel_size: int = 3
    dilations: List[int] = field(default_factory=lambda: [1, 2])
    dtype: str = "int8"

    @property
    def model_id(self) -> str:
        dil_str = "_".join(str(d) for d in self.dilations)
        return f"tcn_ch{self.channels}_k{self.kernel_size}_d{dil_str}_{self.dtype}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture": self.architecture,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "dilations": self.dilations,
            "dtype": self.dtype,
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TCNConfig":
        return cls(
            architecture=d.get("architecture", "tcn"),
            channels=d["channels"],
            kernel_size=d["kernel_size"],
            dilations=d.get("dilations", [1, 2]),
            dtype=d.get("dtype", "int8"),
        )


@dataclass
class MLPConfig(ArchitectureConfig):
    """Pooled MLP architecture candidate.

    Simple MLP with max pooling for temporal reduction.
    Memory efficient but limited accuracy potential.
    """
    architecture: str = "mlp"
    hidden_size: int = 32
    layers: int = 2
    pool_size: int = 4  # MaxPool window size
    dtype: str = "int8"

    @property
    def model_id(self) -> str:
        return f"mlp_h{self.hidden_size}_l{self.layers}_p{self.pool_size}_{self.dtype}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "architecture": self.architecture,
            "hidden_size": self.hidden_size,
            "layers": self.layers,
            "pool_size": self.pool_size,
            "dtype": self.dtype,
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MLPConfig":
        return cls(
            architecture=d.get("architecture", "mlp"),
            hidden_size=d["hidden_size"],
            layers=d["layers"],
            pool_size=d.get("pool_size", 4),
            dtype=d.get("dtype", "int8"),
        )


def estimate_params(config: ArchitectureConfig) -> int:
    """Estimate parameter count for an architecture config.

    Returns estimated parameter count in bytes.
    """
    if isinstance(config, CNN1DConfig):
        # CNN1D: Conv1D - out_ch * (in_ch * kernel + 1) per block
        in_ch = 9  # Input channels (sensor features)
        params = 0
        ch = config.channels
        for _ in range(config.blocks):
            if config.depthwise:
                # Depthwise: in_ch * kernel + in_ch (bias)
                params += in_ch * config.kernel_size + in_ch
                # Pointwise: in_ch * out_ch + out_ch
                params += in_ch * ch + ch
            else:
                params += ch * (in_ch * config.kernel_size + 1)
            in_ch = ch
        # Output layer
        params += ch * 8 + 8  # 8 classes
        return params

    elif isinstance(config, DSCNNConfig):
        # DS-CNN: depthwise + pointwise per block
        in_ch = 9
        params = 0
        ch = config.pw_channels
        for i in range(config.blocks):
            stride = config.stride_first if i == 0 else 1
            # Depthwise: in_ch * kernel + in_ch (bias)
            params += in_ch * config.dw_kernel + in_ch
            # Pointwise: in_ch * out_ch + out_ch
            params += in_ch * ch + ch
            in_ch = ch
        # Output layer
        params += ch * 8 + 8
        return params

    elif isinstance(config, TCNConfig):
        # TCN: dilated convs
        in_ch = 9
        params = 0
        ch = config.channels
        for dilation in config.dilations:
            # Causal conv: out_ch * (in_ch * kernel + 1)
            params += ch * (in_ch * config.kernel_size + 1)
            in_ch = ch
        # Output layer
        params += ch * 8 + 8
        return params

    elif isinstance(config, MLPConfig):
        # MLP: FC layers with max pool
        params = 9 * config.hidden_size + config.hidden_size  # Input projection
        for _ in range(config.layers - 1):
            params += config.hidden_size * config.hidden_size + config.hidden_size
        params += config.hidden_size * 8 + 8
        return params

    return 0


def estimate_latency_us(config: ArchitectureConfig) -> float:
    """Estimate inference latency using board anchor points.

    Uses interpolation based on model complexity and architecture family.
    Board anchor points:
    - CNN1D_SMALL_INT8: 38,615μs (baseline)
    - CNN1D_TINY_INT8: 38,619μs (same latency, very small model)
    - dscnn_memsafe_stride4: 85,904μs
    - dscnn_memsafe_micro: 98,919μs
    - dscnn_stride2: 170,700μs
    - DS-CNN_V2_TINY: 340,380μs

    Returns estimated latency in microseconds.
    """
    params = estimate_params(config)

    if isinstance(config, CNN1DConfig):
        # CNN1D family: ~38ms baseline, scales with channels and blocks
        base_latency = 38615
        # Scale by model size relative to CNN1D_SMALL (~64KB params = ~16K bytes)
        size_factor = max(0.5, params / 16000)
        # Depthwise is more efficient
        if config.depthwise:
            size_factor *= 0.7
        return base_latency * size_factor

    elif isinstance(config, DSCNNConfig):
        # DS-CNN family: baseline around 85-170ms depending on stride
        if config.stride_first == 4:
            base = 85904
        elif config.stride_first == 2:
            base = 170700
        else:
            base = 340380  # No stride (DS-CNN_V2_TINY)
        size_factor = max(0.5, params / 20000)
        return base * size_factor

    elif isinstance(config, TCNConfig):
        # TCN: Similar to DS-CNN but with dilations
        base = 100000  # Conservative estimate
        size_factor = max(0.5, params / 15000)
        return base * size_factor

    elif isinstance(config, MLPConfig):
        # MLP: Efficient but limited accuracy
        base = 20000  # Fast baseline
        size_factor = max(0.3, params / 8000)
        return base * size_factor

    return 100000  # Default fallback


def enumerate_cnn1d() -> List[CNN1DConfig]:
    """Enumerate all CNN1D configurations."""
    configs = []
    for channels in CNN1D_CHANNELS:
        for kernel in CNN1D_KERNELS:
            for blocks in CNN1D_BLOCKS:
                for stride in CNN1D_STRIDES:
                    for depthwise in CNN1D_DEPTHWISE:
                        for pool in [None] + CNN1D_POOL_SIZES:
                            configs.append(CNN1DConfig(
                                channels=channels,
                                kernel_size=kernel,
                                blocks=blocks,
                                stride=stride,
                                depthwise=depthwise,
                                pool_size=pool,
                                dtype="int8",
                            ))
    return configs


def enumerate_dscnn() -> List[DSCNNConfig]:
    """Enumerate all DS-CNN configurations."""
    configs = []
    for pw_ch in DSCNN_PW_CHANNELS:
        for dw_kernel in DSCNN_DW_KERNELS:
            for blocks in DSCNN_BLOCKS:
                for stride in DSCNN_STRIDE_FIRST:
                    configs.append(DSCNNConfig(
                        pw_channels=pw_ch,
                        dw_kernel=dw_kernel,
                        blocks=blocks,
                        stride_first=stride,
                        dtype="int8",
                    ))
    return configs


def enumerate_tcn() -> List[TCNConfig]:
    """Enumerate all TCN-lite configurations."""
    configs = []
    for channels in TCN_CHANNELS:
        for kernel in TCN_KERNEL:
            for dilations in TCN_DILATIONS:
                configs.append(TCNConfig(
                    channels=channels,
                    kernel_size=kernel,
                    dilations=dilations,
                    dtype="int8",
                ))
    return configs


def enumerate_mlp() -> List[MLPConfig]:
    """Enumerate all MLP configurations."""
    configs = []
    for hidden in MLP_HIDDEN:
        for layers in [1, 2]:
            for pool in MLP_POOL:
                configs.append(MLPConfig(
                    hidden_size=hidden,
                    layers=layers,
                    pool_size=pool,
                    dtype="int8",
                ))
    return configs


def total_search_space_size() -> Dict[str, int]:
    """Return total number of candidates per architecture family."""
    cnn1d_total = (
        len(CNN1D_CHANNELS) * len(CNN1D_KERNELS) * len(CNN1D_BLOCKS) *
        len(CNN1D_STRIDES) * len(CNN1D_DEPTHWISE) * (1 + len(CNN1D_POOL_SIZES))
    )
    dscnn_total = (
        len(DSCNN_PW_CHANNELS) * len(DSCNN_DW_KERNELS) *
        len(DSCNN_BLOCKS) * len(DSCNN_STRIDE_FIRST)
    )
    tcn_total = len(TCN_CHANNELS) * len(TCN_KERNEL) * len(TCN_DILATIONS)
    mlp_total = len(MLP_HIDDEN) * 2 * len(MLP_POOL)  # layers=[1,2]

    return {
        "cnn1d": cnn1d_total,
        "dscnn": dscnn_total,
        "tcn": tcn_total,
        "mlp": mlp_total,
        "total": cnn1d_total + dscnn_total + tcn_total + mlp_total,
    }


# Legacy compatibility - same as CNN1DConfig
CNN1DCandidate = CNN1DConfig
DSCNNCandidate = DSCNNConfig
MLPCandidate = MLPConfig

CNN1D_SPACE = {
    "channels": CNN1D_CHANNELS,
    "kernel_size": CNN1D_KERNELS,
    "blocks": CNN1D_BLOCKS,
    "pooling_stride": CNN1D_STRIDES,
    "dtype": CNN1D_DTYPES,
}

DSCNN_SPACE = {
    "pointwise_channels": DSCNN_PW_CHANNELS,
    "depthwise_kernel": DSCNN_DW_KERNELS,
    "blocks": DSCNN_BLOCKS,
    "early_pooling": [False, True],
    "dtype": DSCNN_DTYPES,
}

MLP_SPACE = {
    "pooled_input": [True],
    "hidden_size": MLP_HIDDEN,
    "layers": [1, 2],
    "dtype": MLP_DTYPES,
}


def total_candidates() -> dict:
    """Return total number of candidates per architecture family (legacy name)."""
    return total_search_space_size()


if __name__ == "__main__":
    sizes = total_search_space_size()
    print(f"Search space sizes:")
    for k, v in sizes.items():
        print(f"  {k}: {v}")
    print(f"  total: {sizes['total']}")