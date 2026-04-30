"""SwarmSense model registry and model implementations."""
from __future__ import annotations

from .mlp import MLPBaseline, build_mlp
from .cnn1d import CNN1DBaseline, build_cnn1d
from .dscnn import DSCNNBaseline, build_dscnn
from .registry import get_model_info, list_models, register_model

# Register all models
register_model("mlp", MLPBaseline, num_params=0, macs=128*9*128 + 128*6, input_channels=["accel", "gyro"])
register_model("cnn1d", CNN1DBaseline, num_params=0, macs=0, input_channels=["accel", "gyro"])
register_model("dscnn", DSCNNBaseline, num_params=0, macs=0, input_channels=["accel", "gyro"])

__all__ = [
    "MLPBaseline", "build_mlp",
    "CNN1DBaseline", "build_cnn1d",
    "DSCNNBaseline", "build_dscnn",
    "get_model_info", "list_models", "register_model",
]
