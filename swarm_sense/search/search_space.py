"""Search space definitions for CNN1D, DS-CNN, and MLP architectures."""

from dataclasses import dataclass
from typing import Optional

# Search space hyperparameter grids
CNN1D_SPACE = {
    "channels": [4, 8, 16, 32],
    "kernel_size": [3, 5, 7, 9],
    "blocks": [1, 2, 3],
    "pooling_stride": [1, 2, 4],
    "dtype": ["fp32", "int8"],
}

DSCNN_SPACE = {
    "pointwise_channels": [4, 8, 16, 32],
    "depthwise_kernel": [3, 5, 7],
    "blocks": [1, 2, 3],
    "early_pooling": [True, False],
    "dtype": ["fp32", "int8"],
}

MLP_SPACE = {
    "pooled_input": [True, False],
    "hidden_size": [8, 16, 32, 64],
    "layers": [1, 2],
    "dtype": ["int8"],  # MLP preferred int8
}


@dataclass
class CNN1DCandidate:
    """CNN1D architecture candidate."""

    architecture: str = "cnn1d"
    channels: int = 16
    kernel_size: int = 7
    blocks: int = 2
    pooling_stride: int = 2
    dtype: str = "fp32"

    @property
    def model_id(self) -> str:
        return (
            f"cnn1d_ch{self.channels}_k{self.kernel_size}_b{self.blocks}"
            f"_p{self.pooling_stride}_{self.dtype}"
        )

    def to_dict(self) -> dict:
        return {
            "architecture": self.architecture,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "blocks": self.blocks,
            "pooling_stride": self.pooling_stride,
            "dtype": self.dtype,
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CNN1DCandidate":
        return cls(
            architecture=d.get("architecture", "cnn1d"),
            channels=d["channels"],
            kernel_size=d["kernel_size"],
            blocks=d["blocks"],
            pooling_stride=d["pooling_stride"],
            dtype=d["dtype"],
        )


@dataclass
class DSCNNCandidate:
    """Depthwise Separable CNN architecture candidate."""

    architecture: str = "dscnn"
    pointwise_channels: int = 16
    depthwise_kernel: int = 5
    blocks: int = 2
    early_pooling: bool = False
    dtype: str = "fp32"

    @property
    def model_id(self) -> str:
        ep = "1" if self.early_pooling else "0"
        return (
            f"dscnn_pc{self.pointwise_channels}_dk{self.depthwise_kernel}"
            f"_b{self.blocks}_ep{ep}_{self.dtype}"
        )

    def to_dict(self) -> dict:
        return {
            "architecture": self.architecture,
            "pointwise_channels": self.pointwise_channels,
            "depthwise_kernel": self.depthwise_kernel,
            "blocks": self.blocks,
            "early_pooling": self.early_pooling,
            "dtype": self.dtype,
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DSCNNCandidate":
        return cls(
            architecture=d.get("architecture", "dscnn"),
            pointwise_channels=d["pointwise_channels"],
            depthwise_kernel=d["depthwise_kernel"],
            blocks=d["blocks"],
            early_pooling=d["early_pooling"],
            dtype=d["dtype"],
        )


@dataclass
class MLPCandidate:
    """MLP architecture candidate."""

    architecture: str = "mlp"
    pooled_input: bool = True
    hidden_size: int = 32
    layers: int = 1
    dtype: str = "int8"

    @property
    def model_id(self) -> str:
        pool = "1" if self.pooled_input else "0"
        return f"mlp_p{pool}_h{self.hidden_size}_l{self.layers}_{self.dtype}"

    def to_dict(self) -> dict:
        return {
            "architecture": self.architecture,
            "pooled_input": self.pooled_input,
            "hidden_size": self.hidden_size,
            "layers": self.layers,
            "dtype": self.dtype,
            "model_id": self.model_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MLPCandidate":
        return cls(
            architecture=d.get("architecture", "mlp"),
            pooled_input=d["pooled_input"],
            hidden_size=d["hidden_size"],
            layers=d["layers"],
            dtype=d["dtype"],
        )


def total_candidates() -> dict:
    """Return total number of candidates per architecture family."""
    cnn1d_total = (
        len(CNN1D_SPACE["channels"])
        * len(CNN1D_SPACE["kernel_size"])
        * len(CNN1D_SPACE["blocks"])
        * len(CNN1D_SPACE["pooling_stride"])
        * len(CNN1D_SPACE["dtype"])
    )
    dscnn_total = (
        len(DSCNN_SPACE["pointwise_channels"])
        * len(DSCNN_SPACE["depthwise_kernel"])
        * len(DSCNN_SPACE["blocks"])
        * len(DSCNN_SPACE["early_pooling"])
        * len(DSCNN_SPACE["dtype"])
    )
    mlp_total = (
        len(MLP_SPACE["pooled_input"])
        * len(MLP_SPACE["hidden_size"])
        * len(MLP_SPACE["layers"])
        * len(MLP_SPACE["dtype"])
    )
    return {
        "cnn1d": cnn1d_total,
        "dscnn": dscnn_total,
        "mlp": mlp_total,
        "total": cnn1d_total + dscnn_total + mlp_total,
    }